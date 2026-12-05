"""R15 EA1 (paper A): joint end-to-end training of the two learned LSRF terms, additive structure kept.

f = climatology + linear terms (frozen, as LSRF)
    + g_re (ERA5 box of day t0-1, recent anomaly grid, season)                    leads 1..--re_leads
    + h_nwp(cell inputs of the final decoder; base input = the linear terms only)  leads 1..15
Both networks are the LSRF classes and sizes (probe_era5_cnn.Probe, build_gefs_cell_expert.CellNet with terrain
statics and no field context). They are trained together with one MSE loss on the GEFS starts of the fit span, with
early stopping on its last 3 years (as the final ensembles of LSRF), seeds averaged. Only the training procedure differs
from staged fitting; the reanalysis term sees only the starts that joint training can use (the GEFS starts).
Outputs in --cache_dir (later starts only; fit-span rows stay zero, nothing downstream reads them):
  --out_re   ERA5-CNN-format table (row = origin t0, leads 1..re_leads), score it with --era5_table
  --out_dec  decoder-format table (t0, table [N, 15, C, H, W]), score it with --tables

  python -I joint_fusion.py --cache_dir .../regions/huaihe --gefs_dir /root/autodl-tmp/gefs_r2 \
      --out_re r15/ea1_o5g_re.npz --out_dec r15/ea1_o5g_dec.npz
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))  # r15/ beside scripts/ (repository) or scripts/r15/ (project)
sys.path.insert(0, next(p for p in (os.path.join(_HERE, "..", "scripts"), os.path.join(_HERE, ".."))
                        if os.path.exists(os.path.join(p, "build_gefs_cell_expert.py"))))
from build_gefs_cell_expert import CellNet, doy_index, harmonics, smooth3  # noqa: E402
from probe_era5_cnn import Probe  # noqa: E402

D0 = dt.date(1961, 1, 1)
NLEAD = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--box", default="ctx_era5_box.npy")
    ap.add_argument("--mos", default="gefs_mos_full.npz", help="only its start list is used (same starts as the decoder)")
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--static", default="terrain", choices=["none", "terrain"])
    ap.add_argument("--re_leads", type=int, default=7)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--out_re", required=True)
    ap.add_argument("--out_dec", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    nc = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X, dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"], cz["persist_b"]
    tw, tb, tp = cz["tele_w"][:, :, :, mask], cz["tele_b"][:, :, mask], cz["tele_pcs"]

    def base_lin(t):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        return (np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw)
                + tb.transpose(1, 0, 2))

    mos_t0 = set(int(t) for t in np.load(os.path.join(cd, a.mos))["t0"])
    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, fld = [], []
    for f in files:
        zg = np.load(f)
        x = zg["x"].astype(np.float32)
        if not np.isfinite(x).all():
            continue
        t = (dt.date.fromisoformat(str(zg["init"])) - D0).days + 1
        if t not in mos_t0:
            continue
        x[0] = np.sqrt(np.maximum(x[0], 0.0))
        t0g.append(t)
        fld.append(x.transpose(1, 0, 2, 3))
    t0g = np.array(t0g)
    order = np.argsort(t0g)
    t0g, fld = t0g[order], np.stack(fld)[order]
    N, _, CG, hg, wg = fld.shape
    t_fit = int(T * a.fit_ratio)
    fit = (t0g + NLEAD - 1 < t_fit) & (t0g - K0 >= 0)
    tdoy = doy[t0g[:, None] + np.arange(NLEAD)[None]]
    for k in range(NLEAD):
        Hk = harmonics(tdoy[:, k])
        Y = fld[:, k].reshape(N, -1).astype(np.float64)
        beta = np.linalg.lstsq(Hk[fit], Y[fit], rcond=None)[0]
        fld[:, k] = (Y - Hk @ beta).reshape(N, CG, hg, wg).astype(np.float32)
    fld = fld / (fld[fit].std(axis=(0, 1, 3, 4), keepdims=True) + 1e-6)
    zg0 = np.load(files[0])
    glat, glon = zg0["lat"].astype(np.float64), zg0["lon"].astype(np.float64)
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    clat = np.broadcast_to(lat_v[:, None], (H, W))[mask]
    clon = np.broadcast_to(lon_v[None, :], (H, W))[mask]
    ry, rx = (glat[0] - clat) / (glat[0] - glat[1]), (clon - glon[0]) / (glon[1] - glon[0])
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    interp = lambda f: ((1 - wy) * (1 - wx) * f[..., r0, c0] + (1 - wy) * wx * f[..., r0, c0 + 1]
                        + wy * (1 - wx) * f[..., r0 + 1, c0] + wy * wx * f[..., r0 + 1, c0 + 1])
    gcell = np.concatenate([interp(fld), interp(smooth3(fld))], 2).astype(np.float32)
    static = None
    if a.static == "terrain":
        ter = np.load(os.path.join(cd, "terrain_stats.npy")).astype(np.float64)[:, mask].T
        st = np.concatenate([np.nan_to_num(ter), clat[:, None], clon[:, None]], 1)
        st = (st - st.mean(0)) / (st.std(0) + 1e-9)
        static = torch.from_numpy(st.astype(np.float32)).to(dev)
    base = np.stack([base_lin(t)[:NLEAD] for t in t0g])                             # [N, 15, C, nc]
    target = (A[t0g[:, None] + np.arange(NLEAD)[None]] - base).astype(np.float32)
    print(f"[joint] {N} starts ({int(fit.sum())} in the fit span), box {hg}x{wg}", flush=True)

    G = torch.from_numpy(fld.astype(np.float16)).to(dev)
    pad = torch.zeros_like(G[:, :1])
    Gp = torch.cat([pad, G, pad], 1)
    loc = np.zeros((N, C, H, W), np.float32)
    loc[:, :, mask] = A[t0g - 1]
    Loc = torch.from_numpy(loc).to(dev)
    ang = 2 * np.pi * tdoy / 365.0
    Cal = torch.from_numpy(np.stack([np.sin(ang), np.cos(ang)], -1).astype(np.float32)).to(dev)
    Yt = torch.from_numpy(target.reshape(N, NLEAD, -1)).to(dev)
    GC = torch.from_numpy(gcell).to(dev)
    GCp = torch.cat([torch.zeros_like(GC[:, :1]), GC, torch.zeros_like(GC[:, :1])], 1)
    BM = torch.from_numpy(np.concatenate([base, np.zeros_like(base)], 2).astype(np.float32)).to(dev)
    last = np.stack([A[t0g - 1], np.stack([(csA[t] - csA[t - 7]) / 7 for t in t0g])], 1).reshape(N, 2 * C, nc)
    LastC = torch.from_numpy(last.astype(np.float32)).to(dev)
    fcell = 3 * GC.shape[2] + BM.shape[2] + LastC.shape[1]
    box = np.load(os.path.join(cd, a.box), mmap_mode="r")
    Ebox = torch.from_numpy(np.asarray(box[t0g - 1]).astype(np.float16)).to(dev)     # [N, V, he, we], day t0-1
    he, we = Ebox.shape[2], Ebox.shape[3]
    QR = a.re_leads

    def batch_inputs(ii, kk):
        g = torch.stack([Gp[ii, kk], Gp[ii, kk + 1], Gp[ii, kk + 2]], 1).flatten(1, 2).float()
        xc = torch.cat([GCp[ii, kk], GCp[ii, kk + 1], GCp[ii, kk + 2], BM[ii, kk], LastC[ii]], 1).transpose(1, 2)
        return g, Loc[ii], Cal[ii, kk], kk, xc

    def re_out(re, ii):                                                            # [B, 15, C*nc], zero beyond QR
        r = re(Ebox[ii].float(), Loc[ii], Cal[ii, 0]).view(len(ii), QR, C * nc)
        return torch.cat([r, r.new_zeros(len(ii), NLEAD - QR, C * nc)], 1)

    def predict(dec, re, idx):
        dec.eval(); re.eval()
        od = torch.zeros(len(idx), NLEAD, C * nc, device=dev)
        orr = torch.zeros(len(idx), NLEAD, C * nc, device=dev)
        with torch.no_grad():
            for i0 in range(0, len(idx), 128):
                ii = torch.as_tensor(idx[i0:i0 + 128], device=dev)
                orr[i0:i0 + 128] = re_out(re, ii)
                for k in range(NLEAD):
                    od[i0:i0 + 128, k] = dec(*batch_inputs(ii, torch.full_like(ii, k)))
        return od, orr

    def fit_joint(fit_i, stop_i, seed):
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        dec = CellNet(3 * CG, hg, wg, H, W, nc, fcell, static, a.static, C, a.width, a.dropout).to(dev)
        dec.no_ctx = True
        re = Probe(Ebox.shape[1], H, W, he, we, QR * C * nc, a.width, a.dropout).to(dev)
        opt = torch.optim.AdamW(list(dec.parameters()) + list(re.parameters()), lr=a.lr, weight_decay=a.wd)
        pairs = np.stack(np.meshgrid(fit_i, np.arange(NLEAD), indexing="ij"), -1).reshape(-1, 2)
        si = torch.as_tensor(stop_i, device=dev)
        best, state, bad = float("inf"), None, 0
        for _ in range(a.epochs):
            dec.train(); re.train()
            perm = np.random.permutation(len(pairs))
            for i0 in range(0, len(perm), a.batch):
                pr = torch.as_tensor(pairs[perm[i0:i0 + a.batch]], device=dev)
                ii, kk = pr[:, 0], pr[:, 1]
                rk = re_out(re, ii)[torch.arange(len(ii), device=dev), kk]
                loss = ((dec(*batch_inputs(ii, kk)) + rk - Yt[ii, kk]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            od, orr = predict(dec, re, stop_i)
            vl = float(((od + orr - Yt[si]) ** 2).mean())
            if vl < best - 1e-6:
                best, bad = vl, 0
                state = ({k: v.detach().clone() for k, v in dec.state_dict().items()},
                         {k: v.detach().clone() for k, v in re.state_dict().items()})
            else:
                bad += 1
                if bad >= a.patience:
                    break
        dec.load_state_dict(state[0]); re.load_state_dict(state[1])
        return dec, re

    fit_idx = np.where(fit)[0]
    later = np.where(~fit)[0]
    inner_lo = t_fit - 3 * 365
    stop_i = fit_idx[t0g[fit_idx] >= inner_lo]
    fit_i = fit_idx[t0g[fit_idx] < inner_lo - (NLEAD + 15)]
    pd_, pr_ = [], []
    for s in [int(v) for v in a.seeds.split(",")]:
        dec, re = fit_joint(fit_i, stop_i, s)
        od, orr = predict(dec, re, later)
        pd_.append(od.cpu().numpy())
        pr_.append(orr.cpu().numpy())
        print(f"[joint] seed {s} done, {time.time() - t_start:.0f}s", flush=True)
    pd_, pr_ = np.mean(pd_, 0), np.mean(pr_, 0)                                    # [Nl, 15, C*nc]
    dtab = np.zeros((N, NLEAD, C, H, W), np.float16)
    tmp = np.zeros((len(later), NLEAD, C, H, W), np.float32)
    tmp[..., mask] = pd_.reshape(len(later), NLEAD, C, nc)
    dtab[later] = tmp.astype(np.float16)
    cfg = dict(vars(a), minutes=round((time.time() - t_start) / 60, 1), fit_starts=int(len(fit_i)), stop_starts=int(len(stop_i)))
    np.savez_compressed(os.path.join(cd, a.out_dec), t0=t0g, table=dtab, fit=fit, leads=np.arange(1, NLEAD + 1),
                        cfg=np.asarray(json.dumps(cfg)))
    last_t = int(t0g[later].max())
    rtab = np.zeros((last_t + 1, QR, C, H, W), np.float16)
    tmp = np.zeros((len(later), QR, C, H, W), np.float32)
    tmp[..., mask] = pr_[:, :QR].reshape(len(later), QR, C, nc)
    rtab[t0g[later]] = tmp.astype(np.float16)
    np.savez_compressed(os.path.join(cd, a.out_re), table=rtab, filled_until=np.asarray(last_t, dtype=np.int64),
                        cfg=np.asarray(json.dumps(cfg)))
    print(f"[joint] saved {a.out_dec} and {a.out_re}; {cfg['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
