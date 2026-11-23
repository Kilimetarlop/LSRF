"""
U-Net baselines on the 12x24 target grid for the comparison table (R09), lead-shared over leads 1..15:
  gefs_only  image-to-image NWP post-processing: GEFS anomaly fields of leads k-1..k+1 regridded to the target grid
             (+ a GEFS-box context vector) -> observed anomaly at lead k
  early      early fusion, one network for all modalities, no stacked priors: GEFS (as above) + ERA5 regional box at
             t0-1 (context vector) + last 7 days of observed anomalies + 19 terrain statistics + season -> anomaly
  stack      the U-Net as the NWP expert inside the stacked framework: + base forecast anomaly and the MOS term;
             target = residual after the MOS (same target as the cell-shared decoder)
Fitting on the fit span (early stopping on its last 10% of starts), seed ensemble; written as a GEFS-format table
holding (forecast - climatology - base) for the starts after the fit span (fit-span rows are zero; they are not scored).

  python -I scripts/unet_baselines.py --cache_dir data/grid_cache_finetune --gefs_dir /root/autodl-tmp/gefs_r2 \
      --mode early --mos gefs_mos_full.npz --out unet_early_full.npz
"""
import argparse
import datetime as dt
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D0 = dt.date(1961, 1, 1)
NLEAD = 15


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GELU(), nn.Conv2d(co, co, 3, padding=1), nn.GELU())


class CtxEnc(nn.Module):
    def __init__(self, cin, hh, ww, dout=64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, stride=2, padding=1),
                                 nn.GELU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d((3, 3)),
                                 nn.Flatten(), nn.Linear(64 * 9, dout), nn.GELU())

    def forward(self, x):
        return self.net(x)


class GridUNet(nn.Module):
    def __init__(self, cin, ctx_specs, nout=3, w=32, dropout=0.2):
        super().__init__()
        self.ctx = nn.ModuleList([CtxEnc(c, h, ww) for c, h, ww in ctx_specs])
        self.lead = nn.Embedding(NLEAD, 16)
        nctx = 64 * len(ctx_specs) + 16
        self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.film = nn.Linear(nctx, 4 * w)
        self.d2, self.d1 = block(4 * w + 2 * w, 2 * w), block(2 * w + w, w)
        self.drop = nn.Dropout2d(dropout)
        self.out = nn.Conv2d(w, nout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, ctxs, lead):
        h1 = self.e1(x)                                                                 # 12x24
        h2 = self.e2(F.max_pool2d(h1, 2))                                               # 6x12
        h3 = self.e3(F.max_pool2d(h2, 2))                                               # 3x6
        c = torch.cat([enc(z) for enc, z in zip(self.ctx, ctxs)] + [self.lead(lead)], 1)
        h3 = h3 + self.film(c)[:, :, None, None]
        u2 = self.d2(torch.cat([F.interpolate(h3, scale_factor=2), h2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2), h1], 1))
        return self.out(self.drop(u1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--mode", choices=["gefs_only", "early", "stack"], required=True)
    ap.add_argument("--mos", default="", help="MOS table (needed by --mode stack)")
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3_mix.npz")
    ap.add_argument("--era5_box", default="ctx_era5_box.npy")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    cd, P = a.cache_dir, 64
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit, t_end = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    n = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:t_end], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(t_end)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :NLEAD], cz["persist_b"][:, :NLEAD]
    tw, tb, tp = cz["tele_w"][:, :NLEAD][:, :, :, mask], cz["tele_b"][:, :NLEAD][:, :, mask], cz["tele_pcs"]
    e5 = np.load(os.path.join(cd, a.era5_table))["table"] if a.era5_table else None

    def base_anom(t):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        if e5 is not None:
            b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
        return b

    mos_pos = mos_tab = None
    if a.mode == "stack":
        zm = np.load(os.path.join(cd, a.mos))
        mos_tab, mos_pos = zm["table"], {int(t): i for i, t in enumerate(zm["t0"])}

    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, fld = [], []
    for f in files:
        zg = np.load(f)
        x = zg["x"].astype(np.float32)
        t = (dt.date.fromisoformat(str(zg["init"])) - D0).days + 1
        if not np.isfinite(x).all() or t + P > t_end or t - K0 < 0 or (mos_pos is not None and t not in mos_pos):
            continue
        x[0] = np.sqrt(np.maximum(x[0], 0.0))
        t0g.append(t)
        fld.append(x.transpose(1, 0, 2, 3))
    glat, glon = np.load(files[0])["lat"].astype(np.float64), np.load(files[0])["lon"].astype(np.float64)
    t0g = np.array(t0g)
    o = np.argsort(t0g)
    t0g, fld = t0g[o], np.stack(fld)[o]                                                 # [N, 15, 6, hg, wg]
    N, _, CG, hg, wg = fld.shape
    fit = t0g + NLEAD - 1 < t_fit
    tday = t0g[:, None] + np.arange(NLEAD)[None]
    tdoy = doy[tday]
    for k in range(NLEAD):
        Hk = harmonics(tdoy[:, k])
        Y = fld[:, k].reshape(N, -1).astype(np.float64)
        beta = np.linalg.lstsq(Hk[fit], Y[fit], rcond=None)[0]
        fld[:, k] = (Y - Hk @ beta).reshape(N, CG, hg, wg).astype(np.float32)
    fld = fld / (fld[fit].std(axis=(0, 1, 3, 4), keepdims=True) + 1e-6)
    # bilinear regrid of the GEFS box to all target grid points
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")).astype(np.float64), np.load(os.path.join(cd, "lon_vals.npy")).astype(np.float64)
    gy, gx = np.meshgrid(lat_v, lon_v, indexing="ij")
    ry, rx = (glat[0] - gy) / (glat[0] - glat[1]), (gx - glon[0]) / (glon[1] - glon[0])
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    ggrid = ((1 - wy) * (1 - wx) * fld[..., r0, c0] + (1 - wy) * wx * fld[..., r0, c0 + 1]
             + wy * (1 - wx) * fld[..., r0 + 1, c0] + wy * wx * fld[..., r0 + 1, c0 + 1]).astype(np.float32)   # [N, 15, 6, H, W]

    base = np.stack([base_anom(int(t)) for t in t0g])                                   # [N, 15, C, n]
    Ya = A[tday]                                                                         # observed anomaly
    if a.mode == "stack":
        mos = np.stack([mos_tab[mos_pos[int(t)]][:, :, mask].astype(np.float64) for t in t0g])
        target = Ya - base - mos
    else:
        target = Ya

    def grid(Z):
        o = np.zeros(Z.shape[:-1] + (H, W), np.float32)
        o[..., mask] = Z
        return o
    dv = lambda z_: torch.from_numpy(np.ascontiguousarray(z_)).to(dev)
    GG = dv(np.concatenate([np.zeros_like(ggrid[:, :1]), ggrid, np.zeros_like(ggrid[:, :1])], 1).astype(np.float16))
    Gb = dv(np.concatenate([np.zeros_like(fld[:, :1]), fld, np.zeros_like(fld[:, :1])], 1).astype(np.float16))
    Yt = dv(grid(target).astype(np.float32))                                             # [N, 15, C, H, W]
    Mk = dv(mask.astype(np.float32))
    ang = 2 * np.pi * tdoy / 365.0
    Cal = dv(np.stack([np.sin(ang), np.cos(ang)], -1).astype(np.float32))               # [N, 15, 2]
    extra_grid, ctx_specs = [], [(3 * CG, hg, wg)]
    if a.mode in ("early",):
        last7 = np.stack([A[t - 7:t] for t in t0g])                                     # [N, 7, C, n]
        L7 = dv(grid(last7.reshape(N, 7 * C, n)))
        ter = np.load(os.path.join(cd, "terrain_stats.npy")).astype(np.float64)
        tm, ts = np.nanmean(ter[:, mask], 1), np.nanstd(ter[:, mask], 1) + 1e-9
        ter = np.nan_to_num((ter - tm[:, None, None]) / ts[:, None, None]) * mask
        TER = dv(ter.astype(np.float32))
        box = np.load(os.path.join(cd, a.era5_box), mmap_mode="r")
        E5 = dv(np.stack([np.asarray(box[t - 1]) for t in t0g]).astype(np.float16))  # [N, 7, he, we]
        ctx_specs.append((E5.shape[1], E5.shape[2], E5.shape[3]))
    if a.mode == "stack":
        BM = dv(grid(np.concatenate([base, mos], 2)))                                   # [N, 15, 6, H, W]

    def inputs(ii, kk):
        g = torch.cat([GG[ii, kk], GG[ii, kk + 1], GG[ii, kk + 2]], 1).float()            # [B, 18, H, W]
        B = g.shape[0]
        planes = [g, Cal[ii, kk][:, :, None, None].expand(-1, -1, H, W), Mk[None, None].expand(B, 1, H, W)]
        ctx = [torch.cat([Gb[ii, kk], Gb[ii, kk + 1], Gb[ii, kk + 2]], 1).float()]
        if a.mode == "early":
            planes += [L7[ii], TER[None].expand(B, -1, -1, -1)]
            ctx.append(E5[ii].float())
        if a.mode == "stack":
            planes.append(BM[ii, kk])
        return torch.cat(planes, 1), ctx

    xin, _ = inputs(torch.zeros(1, dtype=torch.long, device=dev), torch.zeros(1, dtype=torch.long, device=dev))
    cin = xin.shape[1]

    def predict(net, idx):
        net.eval()
        out = torch.zeros(len(idx), NLEAD, C, H, W, device=dev)
        with torch.no_grad():
            for i0 in range(0, len(idx), 128):
                ii = torch.as_tensor(idx[i0:i0 + 128], device=dev)
                for k in range(NLEAD):
                    kk = torch.full_like(ii, k)
                    x, ctx = inputs(ii, kk)
                    out[i0:i0 + 128, k] = net(x, ctx, kk)
        return out

    def loss_on(net, idx):
        p = predict(net, idx)
        ii = torch.as_tensor(idx, device=dev)
        return float((((p - Yt[ii]) ** 2) * Mk).sum() / (Mk.sum() * len(idx) * NLEAD * C))

    fit_idx = np.where(fit)[0]
    n_stop = max(len(fit_idx) // 10, 1)
    stop_i, fit_i = fit_idx[-n_stop:], fit_idx[:-n_stop]
    fit_i = fit_i[t0g[fit_i] < t0g[stop_i[0]] - NLEAD - 15]
    later = np.where(~fit)[0]
    preds = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        net = GridUNet(cin, ctx_specs, C).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        pairs = np.stack(np.meshgrid(fit_i, np.arange(NLEAD), indexing="ij"), -1).reshape(-1, 2)
        best, state, bad = float("inf"), None, 0
        for ep in range(a.epochs):
            net.train()
            perm = np.random.permutation(len(pairs))
            for i0 in range(0, len(perm), a.batch):
                pr = torch.as_tensor(pairs[perm[i0:i0 + a.batch]], device=dev)
                ii, kk = pr[:, 0], pr[:, 1]
                x, ctx = inputs(ii, kk)
                loss = (((net(x, ctx, kk) - Yt[ii, kk]) ** 2) * Mk).sum() / (Mk.sum() * len(ii) * C)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            vl = loss_on(net, stop_i)
            if vl < best - 1e-6:
                best, bad, state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        net.load_state_dict(state)
        preds.append(predict(net, later).cpu().numpy())
        print(f"[unet:{a.mode}] seed {seed}: stop-set loss {best:.5f}, {time.time() - t_start:.0f}s", flush=True)
    pr = np.mean(preds, 0)[..., mask].astype(np.float64)                                  # [Nl, 15, C, n]
    tab = np.zeros((N, NLEAD, C, H, W), np.float16)
    if a.mode == "stack":
        rows = mos[later] + pr                                                             # MOS + U-Net residual
    else:
        rows = pr - base[later]                                                            # anomaly forecast - base
    full = np.zeros((len(later), NLEAD, C, H, W), np.float16)
    full[..., mask] = rows.astype(np.float16)
    tab[later] = full
    np.savez_compressed(os.path.join(cd, a.out), t0=t0g, table=tab, fit=fit, leads=np.arange(1, NLEAD + 1), method=np.array(f"unet_{a.mode}"))
    fc_anom = base[later] + rows
    mse = ((((fc_anom - Ya[later]) ** 2)).mean(axis=(0, 1, 3))).mean()
    print(f"[unet:{a.mode}] {a.out}: {len(later)} evaluated starts, anomaly MSE leads 1-15 {mse:.5f}; "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
