"""Fig. 6 of the 10-page paper A (author review 2026-11-21: one result figure carries at least two former figures, and
the content dropped by the compression returns): what the learned terms read and how post hoc attribution reads the
same forecasts, on the validation period. Redrawn at caption-size text with every axis named (author review
2026-11-23, house rule H-22); the decoder row now lives here instead of fig_learned_v2.py.
Row 1: (a) permutation importance of the decoder's input groups by lead; (b) trust in the forecast model, gamma; (c)
       weight of the slower terms, omega; (d) trust against the skill of the forecast model alone (8 grids x 4 lead
       groups) with Spearman correlations.
Row 2: (e) mean absolute gradient-times-input attribution of the day-1 precipitation output of the reanalysis term to
       each of its seven fields before heavy rain, scaled by the largest field of each grid, four grids; (f-i) the
       composite attribution maps of 850-hPa humidity and meridional wind for the Danjiangkou basin and Huaihe grids
       (contours: composite input anomaly).
Row 3: (j) shares of the skill gain in the stacking order (seq), by permutation importance (PI), and by Shapley values
       (SV) by lead group; (k) permutation importance divided by the stacking-order gain on day 1; (l) day-1
       permutation importance of the reanalysis inputs in LSRF and in the 40 single-stage networks."""
import glob
import json
import os

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

import fig_decoder_interpretation as FD
import fig_saliency as FSAL
import nature_style as N
import style as S

WMM, HMM = S.COL2 / S.MM, 114.5
R15 = os.path.join(S.ROOT, "exp_record", "r15")
PC = ccrs.PlateCarree()
INK = S.C["lsrf"]
FS = N.SMALL
FIELDS = [("z500", "Z500"), ("mslp", "MSLP"), ("t850", "T850"), ("q850", "Q850"), ("u850", "U850"), ("v850", "V850"),
          ("sst", "SST")]
BAR_GRIDS = ["hjbasin", "huaihe", "xijiang", "songhua"]
SHORT = dict(S.GRID_NAMES, hjbasin="Danjiangkou")
MAPS = [("hjbasin", "q850", "humidity"), ("hjbasin", "v850", "meridional wind"), ("huaihe", "q850", "humidity"),
        ("huaihe", "v850", "meridional wind")]
GROUPS = [("d1", 0, 1), ("d2-3", 1, 3), ("d4-7", 3, 7), ("d8-15", 7, 15)]
MODS = [("obs", "Observation", S.C["gauge"]), ("re", "Reanalysis", S.C["reanalysis"]), ("nwp", "Forecast model", S.C["nwp"])]
LEADS = [1, 5, 10, 15]


def axmm(fig, x, top, w, h, **kw):
    return fig.add_axes([x / WMM, (HMM - top - h) / HMM, w / WMM, h / HMM], **kw)


def note(ax, s):
    """The point of a panel, in one line above it (author review 2026-11-23: every figure shows its point at a glance)."""
    ax.text(1.0, 1.04, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS, color=INK, clip_on=False)


def basin_outline(ax, g):
    """The basin named over a map (author review 2026-11-21): the Danjiangkou basin above the dam from 15" HydroSHEDS,
    the Huai River basin from HydroBASINS level 5 (prep_river_basins.py), in the basin colour of Fig. 1."""
    import matplotlib.patheffects as pe
    import cartopy.io.shapereader as shpreader
    from shapely.geometry import box, shape
    from shapely.ops import unary_union
    halo = [pe.Stroke(linewidth=1.6, foreground="white"), pe.Normal()]
    if g == "hjbasin":
        b = np.load(os.path.join(S.ROOT, "..", "HydroFM", "data", "runoff_hanjiang", "basins_hydrosheds.npz"))
        cs = ax.contour(b["lon"], b["lat"], b["mask_danjiangkou"].astype(float), levels=[0.5], colors=["#1F4E79"],
                        linewidths=0.8, transform=PC, zorder=6)
        for c in cs.collections if hasattr(cs, "collections") else [cs]:
            c.set_path_effects(halo)
        return
    d = os.path.join(S.DATA, "hydrobasins", "hybas_as_lev05_v1c")
    rd = shpreader.Reader(os.path.join(d, [f for f in os.listdir(d) if f.endswith(".shp")][0]))
    spec = json.load(open(os.path.join(S.DATA, "catchments", "river_basins_lev05.json")))["Huai"]
    keep = set(spec["units"])
    geom = unary_union([r.geometry for r in rd.records() if int(r.attributes["HYBAS_ID"]) in keep]).buffer(0)
    coast = json.load(open(os.path.join(S.DATA, "catchments", spec["coast_geojson"])))["geometry"]   # Lianyungang-Rizhao
    geom = unary_union([geom, shape(coast)]).buffer(0)
    geom = geom.difference(box(120.4, 30.0, 123.5, 32.25)).simplify(0.01)
    ax.add_geometries([geom], PC, facecolor="none", edgecolor="#1F4E79", linewidth=0.8, zorder=6, path_effects=halo)


def decoder_row(fig, t1, h1):
    """(a-d) The forecast decoder: what it reads, how far it trusts the forecast model, and why."""
    Z = [np.load(f) for f in sorted(glob.glob(os.path.join(FD.DATA, "C_*.npz")))]
    x = np.arange(1, 16)
    axs = [axmm(fig, x0, t1, w, h1) for x0, w in ((10.0, 36.0), (56.5, 35.0), (102.5, 35.0), (147.5, 34.0))]
    ax = axs[0]
    for key, lab, col, ls in FD.GROUPS:
        M = np.stack([z["importance"][list(z["groups"]).index(key)].mean(1) for z in Z if key in list(z["groups"])])
        FD.band(ax, x, M, col, ls, lab=lab)
    ax.set_ylabel("Importance (PI)", labelpad=1)
    ax.set_ylim(0, None)
    hs, lb = ax.get_legend_handles_labels()                      # the input groups of (a), in one line above the row
    fig.legend([plt.Line2D([], [], ls="none")] + hs, ["Decoder input:"] + lb, loc="upper left",
               bbox_to_anchor=(4.0 / WMM, 1.0), ncol=len(hs) + 1, handlelength=1.8, handletextpad=0.35,
               columnspacing=0.9, fontsize=FS, borderaxespad=0.1)
    feats = list(Z[0]["features"])
    var = ["precip", "t2m", "wspd"]
    fns = [lambda z, v: z["grads"][:, v, feats.index("k:" + var[v])] + z["grads"][:, v, feats.index("k:" + var[v] + "_s3")],
           lambda z, v: 1 + z["grads"][:, v, feats.index(["base_P", "base_T", "base_W"][v])]]
    for p, fn in enumerate(fns):
        for v in range(3):
            col, ls, mk = FD.VSTY[v]
            FD.band(axs[p + 1], x, np.stack([fn(z, v) for z in Z]), col, ls, mk, S.VARS[v])
    for ax in axs[:3]:
        ax.set_xlabel("Lead $k$ (days)", labelpad=1)
        ax.set_xlim(1, 15)
        ax.set_xticks(LEADS)
    axs[1].set_ylabel(r"Trust $\gamma_{k,\!v}$", labelpad=1)
    axs[1].set_ylim(0, 0.62)
    axs[1].legend(loc="upper right", fontsize=FS, handlelength=2.2, borderaxespad=0.1, labelspacing=0.2)
    axs[2].set_ylabel(r"Weight $\omega_{k,\!v}$", labelpad=1)
    axs[2].set_ylim(0, 1.05)
    axs[2].axhline(1, color="#9E9E9E", lw=0.6, ls=":")
    axs[2].text(1.4, 0.975, "slower terms kept", ha="left", va="top", fontsize=FS, color=INK)
    note(axs[0], "model at lead $k$ first")
    note(axs[1], "trust falls with lead")
    note(axs[2], "slower terms regain weight")
    ax = axs[3]
    T = json.load(open(os.path.join(os.path.dirname(S.HERE), "figs_data", "analysis", "trust_vs_skill.json")))
    rho = []
    for v, name in enumerate(["P", "T", "W"]):
        col, ls, mk = FD.VSTY[v]
        r = [row for row in T["rows"] if row["var"] == name]
        rho.append(T["spearman_gamma_tcc_" + name][0])
        ax.plot([row["tcc"] for row in r], [row["gamma"] for row in r], mk, ms=3.4, mfc=col, mec=S.dark(col), mew=0.3,
                ls="none", label=rf"$\rho$ = {rho[-1]:.2f}")
    ax.legend(loc="upper left", fontsize=FS, handlelength=1.0, borderaxespad=0.1, handletextpad=0.3, labelspacing=0.2)
    note(ax, rf"trust follows skill, $\rho$ ≥ {min(rho):.2f}")
    ax.set_xlabel("Model-only skill (TCC)", labelpad=1)
    ax.set_ylabel(r"Trust $\gamma_{k,\!v}$", labelpad=1)
    ax.set_ylim(0, 0.93)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlim(0.05, 1.0)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    for ax, s in zip(axs, ("(a) Decoder inputs", "(b) Trust in the model", "(c) Weight of slower terms",
                           "(d) Trust and skill")):
        ax.set_title(s)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))

    # ------------------------------------------------------------------ row 1: the forecast decoder
    decoder_row(fig, 8.6, 20.0)

    # ------------------------------------------------------------------ row 2: the reanalysis term
    t2, h2 = 48.0, 17.6
    sal = {g: np.load(os.path.join(FSAL.DATA, f"S_{g}.npz")) for g in BAR_GRIDS}
    ax = axmm(fig, 10.0, t2, 54.0, h2)
    cols = N.ramp(S.C["reanalysis"], len(BAR_GRIDS))
    w = 0.19
    for i, g in enumerate(BAR_GRIDS):
        z = sal[g]
        names = list(z["variables"])
        att = np.nanmean(np.abs(z["gxi_heavy"][0]), axis=(1, 2))
        v = np.array([att[names.index(f)] for f, _ in FIELDS]) / att.max()
        ax.bar(np.arange(len(FIELDS)) + (i - 1.5) * w, v, width=w, color=cols[i], ec=S.dark(cols[i]), lw=0.3,
               label=SHORT[g])
    ax.set_xticks(range(len(FIELDS)))
    ax.set_xticklabels([f[1] for f in FIELDS])
    ax.set_xlim(-0.55, len(FIELDS) - 0.45)
    q, w_ = [f for f, _ in FIELDS].index("q850"), [f for f, _ in FIELDS].index("v850")
    ax.plot([q - 0.4, q - 0.4, w_ + 0.4, w_ + 0.4], [1.06, 1.1, 1.1, 1.06], color=INK, lw=0.5)   # what drives it
    ax.text((q + w_) / 2, 1.13, "850-hPa moisture and wind", ha="center", va="bottom", fontsize=FS, color=INK)
    ax.set_ylim(0, 1.42)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Reanalysis field", labelpad=1)
    ax.set_ylabel("Attribution", labelpad=1)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=FS, handlelength=0.9, columnspacing=0.8,
              handletextpad=0.3, borderaxespad=0.1, labelspacing=0.15)
    ax.set_title("(e) Field importance")
    scale = {}
    for g in {m[0] for m in MAPS}:
        z = sal[g]
        names = list(z["variables"])
        scale[g] = float(np.nanmax(np.abs(z["gxi_heavy"][0][[names.index(f) for f, _ in FSAL.FIELDS]]))) * 0.85
    im = None
    for i, (g, f, lab) in enumerate(MAPS):
        z = sal[g]
        names = list(z["variables"])
        blat, blon = z["box_lat"], z["box_lon"]
        ext = [blon.min() - 0.75, blon.max() + 0.75, blat.min() - 0.75, blat.max() + 0.75]
        x0m = 67.5 + i * 26.0
        mx = axmm(fig, x0m, t2, 23.2, h2, projection=PC)
        mx.set_extent(ext, crs=PC)
        k = names.index(f)
        im = mx.imshow(z["gxi_heavy"][0][k] / scale[g], cmap=FSAL.CMAP, norm=TwoSlopeNorm(0, -1, 1), extent=ext,
                       origin="upper", interpolation="bilinear", transform=PC, zorder=1)
        Yg, Xg = np.meshgrid(blat, blon, indexing="ij")
        mx.contour(Xg, Yg, z["input_heavy"][k], levels=[-1.0, -0.5, 0.5, 1.0], colors=N.INK, linewidths=0.4,
                   linestyles=["--", "--", "-", "-"], transform=PC, zorder=4)
        FSAL.coast(mx, ext)
        FSAL.border(mx, ext)
        basin_outline(mx, g)
        gl_, gn = z["grid_lat"], z["grid_lon"]
        for lw, col in ((1.1, "white"), (0.45, N.INK)):     # light frame: it must not hide the field in the basin
            mx.add_patch(plt.Rectangle((gn.min() - 0.125, gl_.min() - 0.125), gn.max() - gn.min() + 0.25,
                                       gl_.max() - gl_.min() + 0.25, fill=False, ec=col, lw=lw, transform=PC, zorder=5))
        mx.spines["geo"].set_linewidth(0.5)
        mx.set_title(f"({'fghi'[i]}) {lab.capitalize()}")
        if i % 2 == 0:                                       # the grid of each pair of maps, over the pair
            yl = (HMM - t2 + 1.0) / HMM
            fig.text((x0m + 25.25) / WMM, yl + 0.5 / HMM, S.GRID_NAMES[g], ha="center", va="bottom", fontsize=FS,
                     fontweight="bold")
            fig.add_artist(plt.Line2D([x0m / WMM, (x0m + 50.5) / WMM], [yl] * 2, color=N.INK, lw=0.4,
                                      transform=fig.transFigure))
    cax = axmm(fig, 171.2, t2 + 1.0, 1.6, h2 - 2.0)
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["−1", "0", "1"])
    cb.ax.tick_params(labelsize=FS, length=1.5, width=0.4, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Attribution", fontsize=FS, labelpad=1)

    # ------------------------------------------------------------------ row 3: gains against post hoc attribution
    t3, h3 = 82.0, 20.5
    Z = {g: np.load(os.path.join(R15, f"EA3_{g}.npz")) for g in S.GRID_ORDER}
    ax = axmm(fig, 10.0, t3, 64.0, h3)                                    # (j) shares
    meth = [("seq", "seq"), ("pi", "PI"), ("shap", "SV")]
    bw, step, gap = 0.28, 0.31, 0.36
    xt, xl = [], []
    for i, (gk, s0, s1) in enumerate(GROUPS):
        for j, (key, lab) in enumerate(meth):
            x = i * (3 * step + gap) + j * step
            v = np.clip(np.array([Z[g][key][:, s0:s1].mean(axis=(1, 2)) for g in S.GRID_ORDER]), 0, None)
            sh = (v / v.sum(1, keepdims=True)).mean(0)
            b = 0.0
            for m, (_, mlab, col) in enumerate(MODS):
                ax.bar(x, sh[m], bottom=b, width=bw, color=col, ec="white", lw=0.4,
                       label=mlab if (i == 0 and j == 0) else None)
                if m == 2:                                       # the share credited to the forecast model, % :
                    ax.text(x, b + sh[m] / 2, f"{100 * sh[m]:.0f}", ha="center", va="center", fontsize=FS, color=INK,
                            fontweight="bold" if key == "seq" else "normal")      # small in seq, large post hoc
                b += sh[m]
            ax.text(x, -0.035, lab, fontsize=FS, ha="center", va="top", fontweight="bold" if key == "seq" else "normal")
            if j == 1:
                xt.append(x)
                xl.append("day 1" if gk == "d1" else f"days {gk[1:].replace('-', '–')}")
    ax.set_xticks(xt)
    ax.set_xticklabels(xl)
    ax.tick_params(axis="x", length=0, pad=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_ylabel("Share of gain", labelpad=1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=FS, frameon=False, handlelength=1.0,
              columnspacing=1.0, borderaxespad=0.2)
    ax.set_title("(j) Gain shares")
    ax = axmm(fig, 86.0, t3, 40.0, h3)                                    # (k) PI over gain
    ax.axhline(2, color=INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(1.0, 1.75, "expected without redundancy", fontsize=FS, ha="center", va="top")
    rng = np.random.default_rng(1)
    for m, (_, mlab, col) in enumerate(MODS):
        r = np.array([Z[g]["pi"][m, 0].mean() / Z[g]["seq"][m, 0].mean() for g in S.GRID_ORDER])
        ax.plot(m + rng.uniform(-0.12, 0.12, len(r)), r, "o", ms=3.4, mfc=col, mec=S.dark(col), mew=0.4)
    ax.set_yscale("log")
    ax.set_ylim(0.08, 5)
    ax.set_yticks([0.1, 0.3, 1, 2, 3])
    ax.set_yticklabels(["0.1", "0.3", "1", "2", "3"])
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Obs.", "Reanalysis", "Forecast"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_xlabel("Modality", labelpad=1)
    ax.set_ylabel("PI ÷ gain, day 1", labelpad=1)
    ax.set_title("(k) Importance and gain")
    ax = axmm(fig, 138.0, t3, 43.0, h3)                                   # (l) reanalysis PI
    lsrf = [1e3 * Z[g]["pi"][1, 0].mean() for g in S.GRID_ORDER]
    single = []
    for f in sorted(glob.glob(os.path.join(S.DATA, "fusion", "I_*.npz"))):
        z = np.load(f)
        single.append(1e3 * z["importance"][list(z["groups"]).index("reanalysis")][0].mean())
    ax.axhline(0, color=INK, lw=0.6)
    ax.plot(0 + rng.uniform(-0.15, 0.15, len(lsrf)), lsrf, "o", ms=3.4, mfc=S.C["reanalysis"],
            mec=S.dark(S.C["reanalysis"]), mew=0.4)
    ax.plot(1 + rng.uniform(-0.2, 0.2, len(single)), single, "o", ms=3.2, mfc="white", mec=S.FUSION["Middle"], mew=0.7)
    ax.set_xticks([0, 1])
    S.bold_ours(ax.set_xticklabels(["LSRF", "Single-stage"]))
    ax.text(1, 3.0, f"40 networks:\n{min(single):+.1f} to {max(single):+.1f}".replace("-", "−"), fontsize=FS, ha="center", va="bottom")
    ax.text(0, max(lsrf) + 0.9, f"{min(lsrf):.1f} to {max(lsrf):.1f}", fontsize=FS, ha="center", va="bottom")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-1.5, 24)
    ax.set_xlabel("Method", labelpad=1)
    ax.set_ylabel(r"PI, day 1 ($\times10^{-3}$)", labelpad=1)
    ax.set_title("(l) Reanalysis importance")
    S.save(fig, "fig_results_interp")


if __name__ == "__main__":
    main()
