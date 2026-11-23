"""What the cell-shared forecast decoder learned (validation): (a) permutation importance of its input groups by
lead; (b) learned trust in the forecast model, d(output)/d(same-variable model anomaly at lead k); (c) effective
weight of the slower terms in the final forecast, 1 + d(output)/d(base forecast); (d) trust against the skill of the
forecast model alone (model-only MOS, TCC), 8 grids x 4 lead groups, with Spearman correlations per variable
(figs_data/analysis/trust_vs_skill.json). Lines: mean over grids; bands: range over grids. Variables are told apart by line style and marker (colours stay reserved for modalities)."""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import style as S

DATA = os.path.join(os.path.dirname(S.HERE), "figs_data", "interp")
GROUPS = [("nwp_lead", "Model, lead $k$", S.C["nwp"], "-"), ("nwp_adjacent", "Model, leads $k\\pm1$", "#F0B341", "--"),
          ("base", "Slower terms", S.C["gauge"], "-"), ("recent_obs", "Recent obs.", "#74A9CF", ":"),
          ("season", "Season", S.C["season"], "-."), ("terrain", "Terrain", S.C["terrain"], (0, (5, 1.5)))]
VSTY = [("#1A1A1A", "-", "o"), ("#6E6E6E", (0, (4, 1.5)), "s"), ("#A6A6A6", (0, (5, 1.2, 1, 1.2)), "^")]


def band(ax, x, M, col, ls="-", mk=None, lab=None):
    m = np.nanmean(M, 0)
    if M.shape[0] > 1:
        ax.fill_between(x, np.nanmin(M, 0), np.nanmax(M, 0), color=col, alpha=0.16, lw=0)
    ax.plot(x, m, color=col, ls=ls, lw=1.2, marker=mk, ms=3.4, markevery=[0, 2, 6, 14] if mk else None, mec=S.dark(col),
            mew=0.3, label=lab)


def main():
    S.setup()
    files = sorted(glob.glob(os.path.join(DATA, "C_*.npz")))
    Z = [np.load(f) for f in files]
    x = np.arange(1, 16)
    fig, axs = plt.subplots(1, 4, figsize=(S.COL2, 2.35), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 0.95]))
    ax = axs[0]
    for key, lab, col, ls in GROUPS:
        M = np.stack([z["importance"][list(z["groups"]).index(key)].mean(1) for z in Z if key in list(z["groups"])])
        band(ax, x, M, col, ls, lab=lab)
    ax.set_xlabel("Lead $k$ (days)")
    ax.set_ylabel("MSE increase when shuffled")
    ax.set_title("(a) Input-group importance", loc="left", fontsize=7.8)
    ax.legend(fontsize=6.3, handlelength=1.8, loc="upper right", borderaxespad=0.1, labelspacing=0.25)
    ax.set_xlim(1, 15)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.set_ylim(0, None)
    feats = list(Z[0]["features"])
    for p, (title, fn) in enumerate([
            ("(b) Trust in the forecast model", lambda z, v: z["grads"][:, v, feats.index("k:" + ["precip", "t2m", "wspd"][v])]
             + z["grads"][:, v, feats.index("k:" + ["precip", "t2m", "wspd"][v] + "_s3")]),
            ("(c) Weight of the slower terms", lambda z, v: 1 + z["grads"][:, v, feats.index(["base_P", "base_T", "base_W"][v])])]):
        ax = axs[p + 1]
        for v in range(3):
            col, ls, mk = VSTY[v]
            band(ax, x, np.stack([fn(z, v) for z in Z]), col, ls, mk, S.VARS[v])
        ax.set_xlabel("Lead $k$ (days)")
        ax.set_title(title, loc="left", fontsize=7.8)
        ax.set_xlim(1, 15)
        ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
        ax.grid(axis="y")
    axs[1].set_ylabel(r"$\partial f_{\mathrm{nwp}}/\partial g_{k}$ (same variable)")
    axs[1].set_ylim(0, None)
    axs[2].set_ylabel(r"$1+\partial f_{\mathrm{nwp}}/\partial b_{k}$")
    axs[2].set_ylim(0, 1.05)
    axs[2].axhline(1, color="#9E9E9E", lw=0.6, ls=":")
    axs[1].legend(fontsize=6.4, loc="upper right", handlelength=2.2, borderaxespad=0.1)
    axs[2].text(14.8, 0.975, "slower terms kept unchanged", ha="right", va="top", fontsize=6.0, color="#5A5A5A")
    ax = axs[3]
    T = json.load(open(os.path.join(os.path.dirname(S.HERE), "figs_data", "analysis", "trust_vs_skill.json")))
    for v, name in enumerate(["P", "T", "W"]):
        col, ls, mk = VSTY[v]
        r = [row for row in T["rows"] if row["var"] == name]
        ax.plot([row["tcc"] for row in r], [row["gamma"] for row in r], mk, ms=3.4, mfc=col, mec="#1A1A1A", mew=0.3,
                ls="none", label=rf"{S.VARS[v]}, $\rho$ = {T['spearman_gamma_tcc_' + name][0]:.2f}")
    ax.set_xlabel("Model-only skill (TCC)")
    ax.set_ylabel(r"Trust $\partial f_{\mathrm{nwp}}/\partial g_{k}$")
    ax.set_title("(d) Trust follows predictability", loc="left", fontsize=7.8)
    ax.set_ylim(0, 0.84)
    ax.set_xlim(0.05, 1.0)
    ax.legend(fontsize=6.0, loc="upper left", handlelength=1.0, borderaxespad=0.1, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.42, bottom=0.2, top=0.88, left=0.055, right=0.99)
    S.save(fig, "fig_decoder_interpretation")


if __name__ == "__main__":
    main()
