"""What the learned terms read (validation; replaces fig_decoder_interpretation and fig_saliency in the 10-page
version).
(a-d) Forecast decoder: permutation importance of its input groups by lead; trust in the forecast model,
      d f_nwp / d g_k (same variable); weight of the slower terms, 1 + d f_nwp / d b_k; trust against the skill of the
      forecast model alone (model-only MOS, TCC; 8 grids x 4 lead groups) with Spearman correlations.
(e-h) Reanalysis term: gradient x input attribution of the grid-mean day-1 precipitation output to 850-hPa specific
      humidity and meridional wind at t0-1, composited over the wettest tenth of the validation starts, for the
      Danjiangkou basin and Huaihe grids; scaled by the largest absolute value over the three fields of each grid
      (500-hPa height included), so the two fields of a grid compare directly. Contours: composite input anomaly
      (solid positive, dashed negative); rectangle: target grid; coastline and the national boundary of China."""
import json
import os

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import fig_decoder_interpretation as FD
import fig_saliency as FS
import nature_style as N
import style as S

PC = ccrs.PlateCarree()
MAPS = [("hjbasin", "q850", "humidity"), ("hjbasin", "v850", "meridional wind"), ("huaihe", "q850", "humidity"),
        ("huaihe", "v850", "meridional wind")]


def decoder_row(fig, y0, h):
    import glob
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(FD.DATA, "C_*.npz")))]
    x = np.arange(1, 16)
    X = [0.055, 0.31, 0.545, 0.785]
    W = [0.2, 0.18, 0.18, 0.205]
    axs = [fig.add_axes([x0, y0, w, h]) for x0, w in zip(X, W)]
    ax = axs[0]
    for key, lab, col, ls in FD.GROUPS:
        M = np.stack([z["importance"][list(z["groups"]).index(key)].mean(1) for z in Z if key in list(z["groups"])])
        FD.band(ax, x, M, col, ls, lab=lab)
    ax.set_xlabel("Lead $k$ (days)", labelpad=1)
    ax.set_ylabel("Permutation importance", labelpad=1)
    ax.set_title("(a) Decoder input importance", loc="left", fontsize=7.8)
    ax.legend(fontsize=6.0, handlelength=1.8, loc="upper right", borderaxespad=0.1, labelspacing=0.2)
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
            col, ls, mk = FD.VSTY[v]
            FD.band(ax, x, np.stack([fn(z, v) for z in Z]), col, ls, mk, S.VARS[v])
        ax.set_xlabel("Lead $k$ (days)", labelpad=1)
        ax.set_title(title, loc="left", fontsize=7.8)
        ax.set_xlim(1, 15)
        ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    axs[1].set_ylabel(r"$\gamma_{k,\!v}$", labelpad=1)
    axs[1].set_ylim(0, None)
    axs[2].set_ylabel(r"$\omega_{k,\!v}$", labelpad=1)
    axs[2].set_ylim(0, 1.05)
    axs[2].axhline(1, color="#9E9E9E", lw=0.6, ls=":")
    axs[1].legend(fontsize=6.0, loc="upper right", handlelength=2.2, borderaxespad=0.1)
    axs[2].text(14.8, 0.975, "slower terms kept", ha="right", va="top", fontsize=6.0, color=N.INK)
    # the point of each panel, where the curves leave room (author review 2026-11-23)
    axs[0].text(14.8, 0.125, "model at lead $k$ first", ha="right", va="center", fontsize=6.0, color=N.INK)
    axs[1].text(7.3, 0.33, r"trust falls with lead $\searrow$", ha="left", va="center", fontsize=6.0, color=N.INK)
    axs[2].text(14.8, 0.12, r"slower terms regain weight $\nearrow$", ha="right", va="center", fontsize=6.0,
                color=N.INK)
    ax = axs[3]
    T = json.load(open(os.path.join(os.path.dirname(S.HERE), "figs_data", "analysis", "trust_vs_skill.json")))
    for v, name in enumerate(["P", "T", "W"]):
        col, ls, mk = FD.VSTY[v]
        r = [row for row in T["rows"] if row["var"] == name]
        ax.plot([row["tcc"] for row in r], [row["gamma"] for row in r], mk, ms=3.4, mfc=col, mec=S.dark(col), mew=0.3,
                ls="none", label=rf"{S.VARS[v]}, $\rho$ = {T['spearman_gamma_tcc_' + name][0]:.2f}")
    ax.set_xlabel("Model-only skill (TCC)", labelpad=1)
    ax.set_ylabel(r"Trust $\gamma_{k,\!v}$", labelpad=1)
    ax.set_title("(d) Trust follows predictability", loc="left", fontsize=7.8)
    ax.set_ylim(0, 0.93)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlim(0.05, 1.0)
    ax.legend(fontsize=6.0, loc="upper left", handlelength=1.0, borderaxespad=0.1, handletextpad=0.3)


def saliency_row(fig, y0, h):
    data = {g: np.load(os.path.join(FS.DATA, f"S_{g}.npz")) for g in {m[0] for m in MAPS}}
    scale = {}
    for g, z in data.items():
        names = list(z["variables"])
        att = z["gxi_heavy"][0]
        scale[g] = float(np.nanmax(np.abs(att[[names.index(f) for f, _ in FS.FIELDS]]))) * 0.85
    wfig = S.COL2
    x0, gap, right = 0.02, 0.012, 0.075
    pw = (1 - x0 - right - 3 * gap) / 4
    im = None
    for i, (g, f, lab) in enumerate(MAPS):
        z = data[g]
        names = list(z["variables"])
        blat, blon = z["box_lat"], z["box_lon"]
        ext = [blon.min() - 0.75, blon.max() + 0.75, blat.min() - 0.75, blat.max() + 0.75]
        ax = fig.add_axes([x0 + i * (pw + gap), y0, pw, h], projection=PC)
        ax.set_extent(ext, crs=PC)
        k = names.index(f)
        im = ax.imshow(z["gxi_heavy"][0][k] / scale[g], cmap=FS.CMAP, norm=TwoSlopeNorm(0, -1, 1), extent=ext,
                       origin="upper", interpolation="bilinear", transform=PC, zorder=1)
        Yg, Xg = np.meshgrid(blat, blon, indexing="ij")
        ax.contour(Xg, Yg, z["input_heavy"][k], levels=[-1.0, -0.5, 0.5, 1.0], colors=N.INK, linewidths=0.45,
                   linestyles=["--", "--", "-", "-"], transform=PC, zorder=4)
        FS.coast(ax, ext)
        FS.border(ax, ext)
        gl_, gn = z["grid_lat"], z["grid_lon"]
        for lw, col in ((1.8, "white"), (0.8, N.INK)):
            ax.add_patch(plt.Rectangle((gn.min() - 0.125, gl_.min() - 0.125), gn.max() - gn.min() + 0.25,
                                       gl_.max() - gl_.min() + 0.25, fill=False, ec=col, lw=lw, transform=PC, zorder=5))
        ax.spines["geo"].set_linewidth(0.5)
        ax.set_title(f"({'efgh'[i]}) 850-hPa {lab}", loc="left", fontsize=7.8)
        if i % 2 == 0:
            fig.text(x0 + i * (pw + gap) + pw + gap / 2, y0 + h + 0.03, S.GRID_NAMES[g], ha="center", va="bottom",
                     fontsize=N.TEXT, fontweight="bold")
            fig.add_artist(plt.Line2D([x0 + i * (pw + gap), x0 + i * (pw + gap) + 2 * pw + gap], [y0 + h + 0.024] * 2,
                                      color=N.INK, lw=0.4, transform=fig.transFigure))
    cax = fig.add_axes([1 - right + 0.012, y0 + 0.1 * h, 0.009, 0.8 * h])
    cb = fig.colorbar(im, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.tick_params(labelsize=N.SMALL, length=1.5, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Attribution, scaled", fontsize=N.SMALL, labelpad=1)
    return wfig


def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, 3.35))
    decoder_row(fig, 0.655, 0.30)
    saliency_row(fig, 0.06, 0.30)
    S.save(fig, "fig_learned_v2")


if __name__ == "__main__":
    main()
