"""R15 EA1: score fusion variants that differ in both learned terms, validation span only (no test start is read).

--variants name=era5_table:decoder_table,...   ('none' drops a term). Forecast of a variant = climatology + linear terms
(--clim_file) + its reanalysis table + its decoder table, precipitation floor as score_dense_val.py. Per variant:
  mse            MSE (standardised, mean of 3 variables) by lead group
  contrib_re     MSE without the reanalysis term minus MSE with it (exact contribution by removal)
  contrib_nwp    the same for the decoder term
  vs_ref         paired moving-block bootstrap of the full-forecast MSE against --ref (block 10, 2000 resamples)
All variants are scored on the same starts (validation starts present in every table).

  python -I order_score.py --cache_dir D --variants O1=era5cnn_tele3.npz:simple_terrain.npz,O5g=r15/a.npz:r15/b.npz \
      --ref O1 --out EA1_x.json
"""
import argparse
import datetime as dt
import json
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
Q = 15
GROUPS = {"d1": (0, 1), "d2-3": (1, 3), "d4-7": (3, 7), "d8-15": (7, 15), "d1-15": (0, 15)}


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cd = a.cache_dir
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    lo, hi = int(T * a.train_ratio), int(T * (a.train_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    floor0 = -mean[0] / std[0]
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:hi], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(hi)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :Q], cz["persist_b"][:, :Q]
    tw, tb, tp = cz["tele_w"][:, :Q][:, :, :, mask], cz["tele_b"][:, :Q][:, :, mask], cz["tele_pcs"]

    var = {}
    for item in a.variants.split(","):
        nm, _, pair = item.partition("=")
        e5n, _, decn = pair.partition(":")
        var[nm.strip()] = (e5n.strip(), decn.strip())
    e5s, decs, starts = {}, {}, None
    for e5n, decn in var.values():
        if e5n != "none" and e5n not in e5s:
            z5 = np.load(os.path.join(cd, e5n))
            e5s[e5n] = (z5["table"], int(z5["filled_until"]))
        if decn != "none" and decn not in decs:
            zt = np.load(os.path.join(cd, decn))
            decs[decn] = ({int(t): i for i, t in enumerate(zt["t0"])}, zt["table"])
    for e5n, decn in var.values():
        if decn != "none":
            s = {t for t in decs[decn][0] if lo <= t and t + Q <= hi}
            starts = s if starts is None else starts & s
    for tab, fill in e5s.values():
        starts = {t for t in starts if t <= fill}
    t0s = np.array(sorted(starts))
    N = len(t0s)
    print(f"[order] {N} validation starts ({D0 + dt.timedelta(days=int(t0s[0]))} .. {D0 + dt.timedelta(days=int(t0s[-1]))})", flush=True)
    lin = np.empty((N, Q, C, int(mask.sum())))
    for i, t in enumerate(t0s):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        lin[i] = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
    tday = t0s[:, None] + np.arange(Q)[None]
    CL = clim[doy[tday]]
    Y = xs[tday]

    def term_e5(e5n):
        out = np.zeros_like(lin)
        if e5n != "none":
            tab = e5s[e5n][0]
            out[:, :tab.shape[1]] = np.stack([tab[t][:, :, mask].astype(np.float64) for t in t0s])
        return out

    def term_dec(decn):
        if decn == "none":
            return np.zeros_like(lin)
        pos, tab = decs[decn]
        return np.stack([tab[pos[int(t)]][:, :, mask].astype(np.float64) for t in t0s])

    def se(f):
        f = f.copy()
        f[:, :, 0] = floor0 + np.logaddexp(0.0, 10.0 * (f[:, :, 0] - floor0)) / 10.0
        return ((f - Y) ** 2).mean(axis=3)                                          # [N, Q, C]

    def group_mse(e):
        return {g: round(float(e[:, s:t].mean()), 5) for g, (s, t) in GROUPS.items()}

    res, full_se = {}, {}
    for nm, (e5n, decn) in var.items():
        r5, rd = term_e5(e5n), term_dec(decn)
        e_full, e_nore, e_nonwp = se(CL + lin + r5 + rd), se(CL + lin + rd), se(CL + lin + r5)
        full_se[nm] = e_full
        m_full, m_nore, m_nonwp = group_mse(e_full), group_mse(e_nore), group_mse(e_nonwp)
        res[nm] = {"tables": [e5n, decn], "mse": m_full,
                   "contrib_re": {g: round(m_nore[g] - m_full[g], 5) for g in GROUPS},
                   "contrib_nwp": {g: round(m_nonwp[g] - m_full[g], 5) for g in GROUPS},
                   "mse_by_var_d1-15": [round(float(e_full[:, :, v].mean()), 5) for v in range(C)],
                   # revision R6: daily out-of-sample errors and term gains by lead
                   "mse_lead": [round(float(e_full[:, k].mean()), 5) for k in range(Q)],
                   "mse_lead_var": [[round(float(e_full[:, k, v].mean()), 5) for v in range(C)] for k in range(Q)],
                   "contrib_re_lead": [round(float((e_nore[:, k] - e_full[:, k]).mean()), 5) for k in range(Q)],
                   "contrib_nwp_lead": [round(float((e_nonwp[:, k] - e_full[:, k]).mean()), 5) for k in range(Q)]}
        print(f"[order] {nm:8s} mse " + " ".join(f"{g} {v:.4f}" for g, v in m_full.items())
              + f" | re {res[nm]['contrib_re']['d1']:+.4f}/{res[nm]['contrib_re']['d2-3']:+.4f} (d1/d2-3)"
              + f" | nwp {res[nm]['contrib_nwp']['d1']:+.4f}/{res[nm]['contrib_nwp']['d1-15']:+.4f} (d1/d1-15)", flush=True)
    rng = np.random.default_rng(0)
    nb = int(np.ceil(N / a.block))
    sb = rng.integers(0, N - a.block + 1, size=(a.boot, nb))
    idx = (sb[:, :, None] + np.arange(a.block)[None, None]).reshape(a.boot, -1)[:, :N]
    for nm in var:
        if nm == a.ref:
            continue
        d = full_se[nm] - full_se[a.ref]
        res[nm]["vs_ref"] = {}
        for g, (s, t) in GROUPS.items():
            per = d[:, s:t].mean(axis=(1, 2))
            bs = per[idx].mean(axis=1)
            res[nm]["vs_ref"][g] = {"diff": round(float(per.mean()), 5),
                                    "ci95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)]}
    json.dump({"starts": N, "ref": a.ref, "clim_file": a.clim_file, "results": res}, open(a.out, "w"), indent=1)
    print(f"[order] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
