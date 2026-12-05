"""Paper A, deepened claim A-I2: does the decoder's learned trust in the forecast model follow the forecast model's own
skill? Validation period only (no test data).

trust gamma_{k,v} (Eq. trust) per grid, lead, variable from figs_data/interp/C_<grid>.npz (as in fig_decoder_interpretation);
forecast-model skill = TCC and MSSS of the model-only MOS (ridge on GEFS per cell, `gonly_rb.npz`) per grid, lead group,
variable from figs_data/fusion/DENSE_val_<grid>.json. Gamma is averaged within the lead groups 1, 2-3, 4-7, 8-15.
Output: figs_data/analysis/trust_vs_skill.json and a printed summary (Spearman correlations, pooled and per variable)."""
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "figs_data")
GRIDS = ["hjbasin", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
GROUPS = [("d1", 0, 1), ("d2-3", 1, 3), ("d4-7", 3, 7), ("d8-15", 7, 15)]
VARS = ["P", "T", "W"]


def gamma(z):
    feats = [str(f) for f in z["features"]]
    g = z["grads"]                                         # [15, 3, n_features]
    out = np.zeros((15, 3))
    chan = {"P": "precip", "T": "t2m", "W": "wspd"}
    for v, name in enumerate(VARS):
        idx = [feats.index(f"k:{chan[name]}"), feats.index(f"k:{chan[name]}_s3")]      # raw and smoothed, same lead
        out[:, v] = g[:, v, idx].sum(-1)
    return out


def main():
    rows = []
    for gname in GRIDS:
        c = np.load(os.path.join(DATA, "interp", f"C_{gname}.npz"))
        gm = gamma(c)
        d = json.load(open(os.path.join(DATA, "fusion", f"DENSE_val_{gname}.json")))
        sk = d["results"]["gonly_rb.npz"]
        for gk, a, b in GROUPS:
            for v, name in enumerate(VARS):
                tcc = sk["tcc"][gk]
                msss = sk["msss"][gk]
                tv = tcc[name] if isinstance(tcc, dict) else tcc[v]
                mv = msss[name] if isinstance(msss, dict) else msss[v]
                rows.append(dict(grid=gname, group=gk, var=name, gamma=float(gm[a:b, v].mean()), tcc=float(tv),
                                 msss=float(mv)))
    g = np.array([r["gamma"] for r in rows])
    out = {"n": len(rows)}
    for key in ("tcc", "msss"):
        x = np.array([r[key] for r in rows])
        rho, p = spearmanr(g, x)
        out[f"spearman_gamma_{key}"] = [float(rho), float(p)]
        for name in VARS:
            sel = np.array([r["var"] == name for r in rows])
            rv, pv = spearmanr(g[sel], x[sel])
            out[f"spearman_gamma_{key}_{name}"] = [float(rv), float(pv)]
    out["rows"] = rows
    os.makedirs(os.path.join(DATA, "analysis"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "analysis", "trust_vs_skill.json"), "w"), indent=1)
    print({k: v for k, v in out.items() if k != "rows"})
    fixed = fixed_lead(rows)
    json.dump(fixed, open(os.path.join(DATA, "analysis", "trust_vs_skill_fixed_lead.json"), "w"), indent=1)
    print(fixed)


def fixed_lead(rows):
    """Review comment 6: within one lead group, does trust follow skill across the eight grids? Spearman rho and p of
    gamma against the TCC of model-only MOS per variable and lead group, and pooled over the lead groups after removing
    each group's mean (32 points per variable, 96 for all variables)."""
    out, rg_all, rx_all = {}, [], []
    for name in VARS:
        rg, rx = [], []
        for gk, _, _ in GROUPS:
            sel = [r for r in rows if r["var"] == name and r["group"] == gk]
            g = np.array([r["gamma"] for r in sel])
            x = np.array([r["tcc"] for r in sel])
            rho, p = spearmanr(g, x)
            out[f"{name}_{gk}"] = [round(float(rho), 3), round(float(p), 4), len(sel)]
            rg += list(g - g.mean())
            rx += list(x - x.mean())
        rho, p = spearmanr(rg, rx)
        out[f"{name}_within_lead"] = [round(float(rho), 3), round(float(p), 4), len(rg)]
        rg_all += rg
        rx_all += rx
    rho, p = spearmanr(rg_all, rx_all)
    out["all_within_lead"] = [round(float(rho), 3), round(float(p), 4), len(rg_all)]
    return out


if __name__ == "__main__":
    main()
