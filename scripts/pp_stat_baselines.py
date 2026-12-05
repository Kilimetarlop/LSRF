"""
Statistical NWP post-processing baselines and a simple late fusion, for the comparison table (R09). All use the GEFS
Reforecast v2 ensemble mean at the cells (bilinear from 1 degree), the same fit span and the same forecast starts as
the experts. Leads 1..15; every method is written as a sparse table in the GEFS-table format, holding
(method forecast - climatology - base terms), so scripts/score_dense_val.py and scripts/dump_from_table.py
reconstruct exactly the method's forecast for leads 1..15 (and the common persistence prior after day 15).

  bc     GEFS + mean bias per (cell, lead, calendar month of the target day); precipitation: ratio of means
  qm     empirical quantile mapping per (cell, lead, 3-month window centred on the target month), 99 quantiles
  anen   analog ensemble: per (cell, lead), the 20 fit-span starts with the closest standardised GEFS predictors
         (precip^0.5, t2m, wind speed, precipitable water at the lead) within +-45 days of the target day of year;
         forecast = mean of their observations
  late   late fusion: per (lead, variable) linear blend of the system without NWP (climatology + frozen terms) and the
         GEFS-only MOS (--gefs_only_table, out-of-fold on the fit span), weights fitted on the fit span

  python -I scripts/pp_stat_baselines.py --cache_dir data/grid_cache_finetune --gefs_dir /root/autodl-tmp/gefs_r2 \
      --methods bc,qm,anen,late --gefs_only_table gefs_only_mos_full.npz --out_prefix pp_
"""
import argparse
import datetime as dt
import glob
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
NLEAD = 15


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3_mix.npz")
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--methods", default="bc,qm,anen,late")
    ap.add_argument("--gefs_only_table", default="", help="GEFS-only MOS table (build_gefs_expert.py --features gefs --out)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out_prefix", default="pp_")
    a = ap.parse_args()
    cd, P = a.cache_dir, 64
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit, t_end = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))       # nothing after the validation span
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    n = int(mask.sum())
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    clat = np.broadcast_to(lat_v[:, None], (H, W))[mask]
    clon = np.broadcast_to(lon_v[None, :], (H, W))[mask]
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    raw = np.nan_to_num(np.asarray(X[:t_end], dtype=np.float64)[:, :, mask])           # physical [t_end, C, n]
    xs = (raw - mean[None, :, None]) / std[None, :, None]
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(t_end)])
    month = np.array([(D0 + dt.timedelta(days=i)).month - 1 for i in range(t_end)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :NLEAD], cz["persist_b"][:, :NLEAD]
    tw, tb, tp = cz["tele_w"][:, :NLEAD][:, :, :, mask], cz["tele_b"][:, :NLEAD][:, :, mask], cz["tele_pcs"]
    e5 = None
    if a.era5_table:
        z5 = np.load(os.path.join(cd, a.era5_table))
        e5 = z5["table"]

    def base_anom(t):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        if e5 is not None:
            b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
        return b

    # GEFS at the cells, physical units: precip, t2m, wspd, pwat
    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, G = [], []
    for i, f in enumerate(files):
        zg = np.load(f)
        if i == 0:
            glat, glon = zg["lat"].astype(np.float64), zg["lon"].astype(np.float64)
            ry, rx = (glat[0] - clat) / (glat[0] - glat[1]), (clon - glon[0]) / (glon[1] - glon[0])
            r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
            wy, wx = ry - r0, rx - c0
        x = zg["x"].astype(np.float64)[[0, 1, 2, 5]]                                     # precip, t2m, wspd, pwat
        if not np.isfinite(x).all():
            continue
        t = (dt.date.fromisoformat(str(zg["init"])) - D0).days + 1
        if t + P > t_end or t - K0 < 0:
            continue
        g = ((1 - wy) * (1 - wx) * x[..., r0, c0] + (1 - wy) * wx * x[..., r0, c0 + 1]
             + wy * (1 - wx) * x[..., r0 + 1, c0] + wy * wx * x[..., r0 + 1, c0 + 1])
        t0g.append(t)
        G.append(np.maximum(g, [[[0.0]], [[-99.0]], [[0.0]], [[0.0]]]))
    t0g = np.array(t0g)
    o = np.argsort(t0g)
    t0g, G = t0g[o], np.stack(G)[o]                                                  # [N, 4, 15, n]
    N = len(t0g)
    fit = t0g + NLEAD - 1 < t_fit
    ev = ~fit
    tday = t0g[:, None] + np.arange(NLEAD)[None]                                       # [N, 15]
    obs = raw[tday]                                                                    # [N, 15, C, n] physical
    print(f"[pp] {N} starts ({int(fit.sum())} fit, {int(ev.sum())} evaluated)", flush=True)
    base = np.stack([base_anom(int(t)) for t in t0g])                                  # [N, 15, C, n]
    CL = clim[doy[tday]]                                                               # standardised clim [N, 15, C, n]
    gv = G[:, :3]                                                                      # GEFS counterpart of each variable
    mon = month[tday]                                                                  # [N, 15]
    tdoy = doy[tday]

    def to_table(fc_phys, name):
        """fc_phys [N, 15, C, n] physical -> table of (forecast - clim - base) in standardised units"""
        fs = (fc_phys - mean[None, None, :, None]) / std[None, None, :, None]
        tab = np.zeros((N, NLEAD, C, H, W), np.float16)
        tab[..., mask] = (fs - CL - base).astype(np.float16)
        np.savez_compressed(os.path.join(cd, f"{a.out_prefix}{name}.npz"), t0=t0g, table=tab, fit=fit,
                            leads=np.arange(1, NLEAD + 1), method=np.array(name))
        mse = (((fs - xs[tday]) ** 2)[ev].mean(axis=(0, 1, 3))).mean()
        print(f"[pp] {name}: table written; evaluated-start MSE (leads 1-15, standardised) {mse:.5f}", flush=True)

    methods = [m for m in a.methods.split(",") if m]
    if "raw" in methods:                    # revision R4 (paper A review): the uncorrected GEFS ensemble mean at the cells
        to_table(np.ascontiguousarray(gv.transpose(0, 2, 1, 3)), "raw")
    if "bc" in methods:
        fc = np.zeros_like(obs)
        for k in range(NLEAD):
            for m in range(12):
                sel = fit & (mon[:, k] == m)
                tsel = mon[:, k] == m
                for v in range(C):
                    if v == 0:
                        ratio = obs[sel, k, 0].mean(0) / np.maximum(gv[sel, 0, k].mean(0), 1e-3)
                        fc[tsel, k, 0] = gv[tsel, 0, k] * np.clip(ratio, 0.2, 5.0)
                    else:
                        fc[tsel, k, v] = gv[tsel, v, k] + (obs[sel, k, v] - gv[sel, v, k]).mean(0)
        to_table(fc, "bc")
    if "qm" in methods:
        lev = np.linspace(0.005, 0.995, 99)
        fc = np.zeros_like(obs)
        for k in range(NLEAD):
            for m in range(12):
                win = np.isin(mon[:, k], [(m - 1) % 12, m, (m + 1) % 12])
                sel = fit & win
                tsel = mon[:, k] == m
                for v in range(C):
                    qg = np.quantile(gv[sel, v, k], lev, axis=0)                       # [99, n]
                    qo = np.quantile(obs[sel, k, v], lev, axis=0)
                    x = gv[tsel, v, k]                                                  # [Nt, n]
                    out = np.empty_like(x)
                    for c in range(n):
                        out[:, c] = np.interp(x[:, c], qg[:, c], qo[:, c], left=qo[0, c], right=qo[-1, c])
                    fc[tsel, k, v] = out
        to_table(fc, "qm")
    if "anen" in methods:
        pr = np.stack([np.sqrt(G[:, 0]), G[:, 1], G[:, 2], G[:, 3]], 1)                # [N, 4, 15, n]
        fi = np.where(fit)[0]
        ei = np.where(ev)[0]
        fc = np.zeros_like(obs)
        for k in range(NLEAD):
            Z = pr[:, :, k]                                                             # [N, 4, n]
            mu, sd = Z[fi].mean(0), Z[fi].std(0) + 1e-9
            Z = (Z - mu) / sd
            dd = np.abs(tdoy[ei, k][:, None] - tdoy[fi, k][None])
            ok = np.minimum(dd, 365 - dd) <= 45                                         # [Ne, Nf]
            for c in range(n):
                dist = ((Z[ei, :, c][:, None] - Z[fi, :, c][None]) ** 2).sum(-1)          # [Ne, Nf]
                dist = np.where(ok, dist, np.inf)
                nn = np.argpartition(dist, a.k, axis=1)[:, :a.k]
                fc[ei, k, :, c] = obs[fi[nn], k, :, c].mean(1)
        to_table(fc, "anen")
    if "late" in methods:
        if not a.gefs_only_table:
            raise ValueError("late fusion needs --gefs_only_table")
        zg = np.load(os.path.join(cd, a.gefs_only_table))
        gpos = {int(t): i for i, t in enumerate(zg["t0"])}
        Sg = np.stack([zg["table"][gpos[int(t)]][:, :, mask].astype(np.float64) for t in t0g])   # GEFS-only anomaly
        Sb = base                                                                       # no-NWP system anomaly
        Y = xs[tday] - CL
        fc_anom = np.zeros_like(Y)
        for k in range(NLEAD):
            for v in range(C):
                Xd = np.stack([Sb[fit, k, v].ravel(), Sg[fit, k, v].ravel(), np.ones(int(fit.sum()) * n)], 1)
                w = np.linalg.lstsq(Xd, Y[fit, k, v].ravel(), rcond=None)[0]
                fc_anom[:, k, v] = w[0] * Sb[:, k, v] + w[1] * Sg[:, k, v] + w[2]
        fc = (CL + fc_anom) * std[None, None, :, None] + mean[None, None, :, None]
        to_table(fc, "late")


if __name__ == "__main__":
    main()
