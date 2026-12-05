"""R15 EA3 (paper A): do post hoc attribution methods recover what each modality contributes to LSRF?

On the validation starts of one grid, LSRF is rebuilt from its saved parts (linear terms of the prior file, the
reanalysis CNN ensembles <era5 table>.models.pt, the decoder ensemble saved by build_gefs_cell_expert.py --save_models)
and used as a black box of three input groups:
  nwp   forecast-model (GEFS) anomaly fields at the cells, leads k-1..k+1 (decoder input only)
  re    ERA5 box(es) of day t0-1 (CNN input) and the ERA5 block of the teleconnection principal components
  obs   recent anomaly history: persistence features, the national CN05.1 block of the principal components, the
        CNN's local anomaly grid and the decoder's last-day and 7-day anomalies
Removing a group = taking its inputs from another start (a random permutation of the starts), as the permutation
importance of the single-stage fusion networks in R14. Reported, in MSE units by lead and variable:
  exact      MSE without a term minus MSE with it (observation = linear terms, reanalysis = CNN term, nwp = decoder);
             the attribution LSRF gives by construction
  pi         permutation importance of each input group (MSE increase when the group alone is permuted)
  shap       Shapley values of the three groups with the same removal (8 coalitions, exact for three players)
Also the reconstruction check against the official tables. Validation span only; no test start is read.

  python -I posthoc_vs_exact.py --cache_dir .../regions/huaihe --gefs_dir /root/autodl-tmp/gefs_r2 \
      --era5 era5cnn_tele3.npz.models.pt:0:7 --models .../results/interp/C_huaihe.pt --out .../EA3_huaihe.npz
  hjbasin (two CNN sets merged by lead): --era5 era5cnn_tele3.npz.models.pt:0:3,era5cnn_tele3_wide.npz.models.pt:3:7
"""
import argparse
import datetime as dt
import glob
import itertools
import math
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))  # r15/ beside scripts/ (repository) or scripts/r15/ (project)
sys.path.insert(0, next(p for p in (os.path.join(_HERE, "..", "scripts"), os.path.join(_HERE, ".."))
                        if os.path.exists(os.path.join(p, "build_gefs_cell_expert.py"))))
from build_gefs_cell_expert import CellNet, doy_index, harmonics, smooth3  # noqa: E402
from probe_era5_cnn import Probe  # noqa: E402

D0 = dt.date(1961, 1, 1)
Q = 15
GROUPS = ("obs", "re", "nwp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5", required=True, help="comma list <models.pt>:<first lead index>:<end lead index> inside cache_dir")
    ap.add_argument("--era5_table", default="era5cnn_tele3.npz", help="official reanalysis table (reconstruction check)")
    ap.add_argument("--table", default="simple_terrain.npz", help="official decoder table (reconstruction check)")
    ap.add_argument("--models", required=True, help="decoder ensemble (build_gefs_cell_expert.py --save_models)")
    ap.add_argument("--mos", default="gefs_mos_full.npz")
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit, t_val = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    nc = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:t_val], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(T)])
    A = xs - clim[doy[:t_val]]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :Q], cz["persist_b"][:, :Q]
    tw, tb, tp = cz["tele_w"][:, :Q][:, :, :, mask], cz["tele_b"][:, :Q][:, :, mask], cz["tele_pcs"]
    tcv = __import__("json").loads(str(cz["tele_cv"]))
    kmax, srcs = int(tcv["kmax_per_source"]), list(tcv["sources"])
    blk = {s: np.arange(j * kmax, (j + 1) * kmax) for j, s in enumerate(srcs)}
    nat_cols = blk.get("national", np.zeros(0, int))
    e5_cols = np.concatenate([blk[s] for s in srcs if s != "national"]) if len(srcs) > 1 else np.zeros(0, int)

    # ---- GEFS starts and fields, exactly as build_gefs_cell_expert.py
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
    fit = (t0g + Q - 1 < t_fit) & (t0g - K0 >= 0)
    tdoy = doy[t0g[:, None] + np.arange(Q)[None]]
    for k in range(Q):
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
    gcell = np.concatenate([interp(fld), interp(smooth3(fld))], 2).astype(np.float32)          # [N, 15, 12, nc]

    # ---- validation starts (official tables available)
    z5 = np.load(os.path.join(cd, a.era5_table))
    e5_off, e5_fill = z5["table"], int(z5["filled_until"])
    zt = np.load(os.path.join(cd, a.table))
    dpos = {int(t): i for i, t in enumerate(zt["t0"])}
    dtab = zt["table"]
    sel = np.array([i for i, t in enumerate(t0g) if t_fit <= t and t + Q <= t_val and t <= e5_fill and int(t) in dpos])
    tv = t0g[sel]
    Nv = len(tv)
    print(f"[ea3] {Nv} validation starts {D0 + dt.timedelta(days=int(tv[0]))} .. {D0 + dt.timedelta(days=int(tv[-1]))}", flush=True)

    # per-start inputs of every group
    Fx = np.stack([np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0) for t in tv])   # [Nv, F, C, nc]
    PC = tp[tv].astype(np.float64)                                                    # [Nv, K]
    loc = np.zeros((Nv, C, H, W), np.float32)
    loc[:, :, mask] = A[tv - 1]
    last = np.stack([A[tv - 1], np.stack([(csA[t] - csA[t - 7]) / 7 for t in tv])], 1).reshape(Nv, 2 * C, nc)
    ang = 2 * np.pi * tdoy[sel] / 365.0
    Cal = torch.from_numpy(np.stack([np.sin(ang), np.cos(ang)], -1).astype(np.float32)).to(dev)            # [Nv, 15, 2]
    GCv = torch.from_numpy(gcell[sel]).to(dev)
    GCp = torch.cat([torch.zeros_like(GCv[:, :1]), GCv, torch.zeros_like(GCv[:, :1])], 1)               # [Nv, 17, 12, nc]
    Loc = torch.from_numpy(loc).to(dev)
    LastC = torch.from_numpy(last.astype(np.float32)).to(dev)
    tday = tv[:, None] + np.arange(Q)[None]
    CL = clim[doy[tday]]
    Y = xs[tday]

    # reanalysis CNN ensembles
    cnn_sets = []
    for item in a.era5.split(","):
        path, k0, k1 = item.split(":")
        sv = torch.load(os.path.join(cd, path), map_location="cpu", weights_only=False)
        cfg = sv["cfg"]
        box = np.load(os.path.join(cd, cfg.get("box", "ctx_era5_box.npy")), mmap_mode="r")
        D = int(cfg.get("days", 1))
        Eb = torch.from_numpy(np.stack([np.stack([np.asarray(box[t - d]) for d in range(1, D + 1)]) for t in tv])
                              .reshape(Nv, -1, box.shape[2], box.shape[3]).astype(np.float32)).to(dev)
        Nb, nd = None, (0, 0, 0)
        if cfg.get("nat_box"):
            nb = np.load(os.path.join(cd, cfg["nat_box"]), mmap_mode="r")
            Nb = torch.from_numpy(np.stack([np.asarray(nb[t - 1]) for t in tv]).astype(np.float32)).to(dev)
            nd = (Nb.shape[1], Nb.shape[2], Nb.shape[3])
        QL = int(cfg.get("leads", 7))
        models = []
        for st in sv["states"]:
            m = Probe(Eb.shape[1], H, W, Eb.shape[2], Eb.shape[3], QL * C * nc, int(cfg.get("width", 64)),
                      float(cfg.get("dropout", 0.3)), *nd, decoder=cfg.get("decoder", "dense"), mask=mask, q=QL).to(dev)
            m.load_state_dict(st)
            m.eval()
            models.append(m)
        cnn_sets.append(dict(models=models, Eb=Eb, Nb=Nb, QL=QL, k0=int(k0), k1=int(k1)))
    calc = torch.from_numpy(np.stack([np.sin(2 * np.pi * doy[tv] / 365.0), np.cos(2 * np.pi * doy[tv] / 365.0)], 1)
                            .astype(np.float32)).to(dev)
    # decoder ensemble
    sd = torch.load(a.models, map_location="cpu", weights_only=False)
    dcfg = sd["cfg"]
    static = None
    if dcfg["static"] == "terrain":
        ter = np.load(os.path.join(cd, "terrain_stats.npy")).astype(np.float64)[:, mask].T
        st_ = np.concatenate([np.nan_to_num(ter), clat[:, None], clon[:, None]], 1)
        st_ = (st_ - st_.mean(0)) / (st_.std(0) + 1e-9)
        static = torch.from_numpy(st_.astype(np.float32)).to(dev)
    fcell = int(sd["fcell"])
    decs = []
    for st in sd["states"]:
        m = CellNet(3 * CG, hg, wg, H, W, nc, fcell, static, dcfg["static"], C, int(dcfg["width"]), float(dcfg["dropout"])).to(dev)
        m.load_state_dict(st)
        m.no_ctx = bool(dcfg["no_ctx"])
        m.eval()
        decs.append(m)
    if not all(m.no_ctx for m in decs):
        raise ValueError("this check assumes the final decoder without field context")
    dummy_g = torch.zeros(1, 3 * CG, hg, wg, device=dev)

    def forward(io, ir, inn):
        """forecast anomaly parts for every validation start when the obs / re / nwp inputs come from starts io / ir / inn"""
        per = np.einsum("nfcm,cpf->npcm", Fx[io], pw) + pb.T[None, :, :, None]
        pcs = PC[ir].copy()
        pcs[:, nat_cols] = PC[io][:, nat_cols]
        tel = np.einsum("nk,cpkm->npcm", pcs, tw) + tb.transpose(1, 0, 2)[None]
        lin = per + tel
        rea = np.zeros_like(lin)
        with torch.no_grad():
            ti, tr = torch.as_tensor(io, device=dev), torch.as_tensor(ir, device=dev)
            for s in cnn_sets:
                outs = []
                for m in s["models"]:
                    args = [s["Eb"][tr], Loc[ti], calc]
                    if s["Nb"] is not None:
                        args.append(s["Nb"][tr])
                    outs.append(m(*args).view(Nv, s["QL"], C, nc))
                r = torch.stack(outs).mean(0).cpu().numpy().astype(np.float16).astype(np.float64)
                rea[:, s["k0"]:s["k1"]] = r[:, s["k0"]:s["k1"]]
            base = torch.from_numpy(np.concatenate([lin + rea, np.zeros_like(lin)], 2).astype(np.float32)).to(dev)   # [Nv, 15, 6, nc]
            tn = torch.as_tensor(inn, device=dev)
            dec = torch.zeros(Nv, Q, C * nc, device=dev)
            for i0 in range(0, Nv, 256):
                ii = torch.arange(i0, min(Nv, i0 + 256), device=dev)
                for k in range(Q):
                    kk = torch.full_like(ii, k)
                    xc = torch.cat([GCp[tn[ii], kk], GCp[tn[ii], kk + 1], GCp[tn[ii], kk + 2], base[ii, kk], LastC[ti[ii]]], 1).transpose(1, 2)
                    g_ = dummy_g.expand(len(ii), -1, -1, -1)
                    dec[ii, k] = sum(m(g_, None, Cal[ii, kk], kk, xc) for m in decs) / len(decs)
        dec = dec.view(Nv, Q, C, nc).cpu().numpy().astype(np.float16).astype(np.float64)
        return lin, rea, dec

    def se(anom):
        f = CL + anom
        f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0
        return ((f - Y) ** 2).mean(axis=(0, 3))                                       # [Q, C]

    ident = np.arange(Nv)
    lin, rea, dec = forward(ident, ident, ident)
    off_rea = np.zeros_like(rea)
    off_rea[:, :e5_off.shape[1]] = np.stack([e5_off[t][:, :, mask].astype(np.float64) for t in tv])
    off_dec = np.stack([dtab[dpos[int(t)]][:, :, mask].astype(np.float64) for t in tv])
    chk = {"re_max_abs": float(np.abs(rea - off_rea).max()), "dec_max_abs": float(np.abs(dec - off_dec).max()),
           "dec_mean_abs": float(np.abs(dec - off_dec).mean())}
    print(f"[ea3] reconstruction vs official tables: {chk}", flush=True)
    full = lin + rea + dec
    m0 = se(full)
    exact = {"obs": se(rea + dec) - m0, "re": se(lin + dec) - m0, "nwp": se(lin + rea) - m0}
    m_cl, m_l, m_lr = se(np.zeros_like(full)), se(lin), se(lin + rea)
    seq = {"obs": m_cl - m_l, "re": m_l - m_lr, "nwp": m_lr - m0}                   # gains in the stacking order
    # revision R5: the same stacking order with the groups of the post hoc methods. The observation term is linear, so
    # its forecast splits exactly by input block: persistence + national (gauge) PCs + intercepts stay "obs", the ERA5
    # PC block joins the reanalysis CNN as "re". Nothing is refitted.
    per0 = np.einsum("nfcm,cpf->npcm", Fx, pw) + pb.T[None, :, :, None]
    tel_nat = np.einsum("nk,cpkm->npcm", PC[:, nat_cols], tw[:, :, nat_cols]) + tb.transpose(1, 0, 2)[None]
    tel_e5 = np.einsum("nk,cpkm->npcm", PC[:, e5_cols], tw[:, :, e5_cols]) if len(e5_cols) else np.zeros_like(lin)
    chk["split_max_abs"] = float(np.abs(per0 + tel_nat + tel_e5 - lin).max())
    m_g = se(per0 + tel_nat)
    seq_g = {"obs": m_cl - m_g, "re": m_g - m_lr, "nwp": m_lr - m0}
    print(f"[ea3] obs-term split check (max abs) {chk['split_max_abs']:.2e}; ERA5-PC share of the obs-term day-1 gain "
          f"{float((m_g - m_l)[0].mean() / max((m_cl - m_l)[0].mean(), 1e-12)):.3f}", flush=True)
    rng = np.random.default_rng(0)
    pi = {g: np.zeros((Q, C)) for g in GROUPS}
    shap = {g: np.zeros((Q, C)) for g in GROUPS}
    n = len(GROUPS)
    for _ in range(a.repeats):
        perm = rng.permutation(Nv)
        cache = {}
        for S in itertools.chain.from_iterable(itertools.combinations(GROUPS, r) for r in range(n + 1)):
            src = [ident if g in S else perm for g in GROUPS]                         # groups outside S are permuted
            l_, r_, d_ = (lin, rea, dec) if len(S) == n else forward(*src)
            cache[S] = se(l_ + r_ + d_)
        for g in GROUPS:
            others = tuple(x for x in GROUPS if x != g)
            pi[g] += (cache[others] - m0) / a.repeats
            for r in range(n):
                for Sm in itertools.combinations(others, r):
                    w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                    Sg = tuple(x for x in GROUPS if x in Sm or x == g)
                    shap[g] += w * (cache[Sm] - cache[Sg]) / a.repeats
    for name, d in (("seq", seq), ("seq_g", seq_g), ("exact", exact), ("pi", pi), ("shap", shap)):
        print(f"[ea3] {name:5s} " + " | ".join(f"{g} d1 {d[g][0].mean():+.4f} d2-3 {d[g][1:3].mean():+.4f} d4-7 {d[g][3:7].mean():+.4f} "
                                              f"d8-15 {d[g][7:].mean():+.4f}" for g in GROUPS), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, groups=np.array(GROUPS), mse0=m0, seq=np.stack([seq[g] for g in GROUPS]),
             seq_g=np.stack([seq_g[g] for g in GROUPS]), exact=np.stack([exact[g] for g in GROUPS]),
             pi=np.stack([pi[g] for g in GROUPS]), shap=np.stack([shap[g] for g in GROUPS]), starts=np.int64(Nv),
             check=np.array(__import__("json").dumps(chk)))
    print(f"[ea3] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
