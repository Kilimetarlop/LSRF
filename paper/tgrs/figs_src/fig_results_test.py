"""Fig. 5 of the 10-page paper A (author review 2026-11-21: one result figure carries at least two former figures, and
the content dropped by the compression returns): the independent test period, from the grids to the rivers.
Row 1: (a) relative MSE increase of every method over LSRF, leads 1-15, by grid (degree sign: not significant, or
       within the six-seed training noise for networks; dagger: the grid with the 2013 wind discontinuity);
       (b) MSE differences of the four closest methods, markers only (author review 2026-11-21: no dumbbell
       form), band = theta.
Row 2: (c-e) MSSS and (f-h) temporal anomaly correlation by lead group, mean of the seven region grids, band = range
       of LSRF over the regions.
Row 3: (i-l) NSE of daily flow by lead group at the four gauges for each forcing (filled LSRF markers: flow error
       significantly below the forcing without the forecast model, paired block bootstrap p < 0.05).
Row 4: (m-p) the largest test-period flood at each gauge with five-day-ahead forecasts."""
import datetime as dt
import json
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator

import nature_style as N
import style as S

WMM, HMM = S.COL2 / S.MM, 165.0
METHODS = [("pp_qm.npz", "Quantile mapping"), ("pp_bc.npz", "Bias correction"), ("none", "No forecast model"),
           ("pp_anen.npz", "Analog ensemble"), ("gonly_rb_all.npz", "Model-only MOS"), ("unet_early_all.npz", "U-Net early"),
           ("pp_late.npz", "Forecast blend"), ("gefs_mos_all.npz", "Stacked MOS"), ("unet_stack_all.npz", "U-Net stack")]
CLOSE = [("gefs_mos_all.npz", "Stacked MOS", "o"), ("pp_late.npz", "Forecast blend", "s"),
         ("unet_early_all.npz", "U-Net early", "^"), ("unet_stack_all.npz", "U-Net stack", "D")]
LINES = [("none", "No forecast model", S.C["obs_only"], "v", (0, (1, 1.2))),
         ("gonly_rb_all.npz", "Model-only MOS", S.PP["AnEn"], "s", (0, (4, 1.5))),
         ("unet_early_all.npz", "U-Net early", S.FUSION["Late"], "^", (0, (2.5, 1.2))),
         ("unet_stack_all.npz", "U-Net stack", "#9A9A9A", "D", (0, (5, 1.2, 1, 1.2))),
         ("final_all.npz", "LSRF", S.C["lsrf"], "o", "-")]
GAUGES = [("baihe", "Baihe"), ("wangjiaba", "Wangjiaba"), ("bantai", "Bantai"), ("lutaizi", "Lutaizi")]
FGROUPS, FLAB = ["d1", "d2-3", "d4-7", "d8-15", "d16-30"], ["1", "2–3", "4–7", "8–15", "16–30"]
SRC = [("obs", "Observed forcing", S.C["upper"], (0, (4, 1.5)), "none"),
       ("clim", "Climatological forcing", S.C["clim"], "-", "none"),
       ("nogefs", "No forecast model", S.C["obs_only"], (0, (1, 1.2)), "v"),
       ("gefs", "LSRF forcing", S.C["lsrf"], "-", "o")]
NOISE = 0.0018
REG = [g for g in S.GRID_ORDER if g != "hjbasin"]
SHORT = dict(S.GRID_NAMES, hjbasin="Danjiangkou")
D0 = dt.date(1961, 1, 1)
LEAD = 5
INK = S.C["lsrf"]
FS = N.SMALL


def axmm(fig, x, top, w, h):
    return fig.add_axes([x / WMM, (HMM - top - h) / HMM, w / WMM, h / HMM])


def gname(g):
    return SHORT[g] + ("$^\\dagger$" if g == "hjbasin" else "")


def takeaway(ax, x, y, lines, ha="left", dy=0.1, data=False, size=None):
    """The point of a panel where the data leave room (author review 2026-11-23: every figure shows its point at a
    glance); `lines` = [(text, bold)], numbers computed from the data drawn."""
    tr = ax.transData if data else ax.transAxes
    step = -dy if (data and ax.yaxis_inverted()) else dy
    for i, (s, bold) in enumerate(lines):
        ax.text(x, y - i * step, s, transform=tr, ha=ha, va="center", fontsize=size or FS, color=INK, zorder=7,
                fontweight="bold" if bold else "normal", bbox=dict(fc="white", ec="none", pad=0.2) if data else None)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    Z = {g: json.load(open(os.path.join(S.TEST4, f"DENSE_test_{g}.json"))) for g in S.GRID_ORDER}
    ng = len(S.GRID_ORDER)

    # ------------------------------------------------------------------ row 1: every method, closest methods
    t1, h1 = 17.0, 28.0
    rel = np.zeros((ng, len(METHODS)))
    star = np.zeros_like(rel, dtype=bool)
    for i, g in enumerate(S.GRID_ORDER):
        fin = Z[g]["results"]["final_all.npz"]["mse"]["d1-15"]
        for j, (k, _) in enumerate(METHODS):
            d = Z[g]["bootstrap_vs_ref"][k]["d1-15"]
            rel[i, j] = 100 * d["diff"] / fin
            star[i, j] = (1 - d["p_not_better"]) < 0.05 and d["diff"] > 0 and (not k.startswith("unet") or d["diff"] > NOISE)
    rel = np.c_[rel, np.zeros(ng)]                                # LSRF, the reference, as the last column
    star = np.c_[star, np.ones(ng, dtype=bool)]
    cols = [m[1] for m in METHODS] + ["LSRF"]
    best = rel <= rel.min(axis=1, keepdims=True) + 1e-9           # the lowest error of each grid, ties included
    ax = axmm(fig, 21.5, t1, 70.0, h1)
    im = ax.imshow(np.clip(rel, 0.1, 100), cmap="YlOrBr", norm=LogNorm(vmin=0.1, vmax=100), aspect="auto")
    ax.axvline(len(METHODS) - 0.5, color="white", lw=1.6)
    for i in range(ng):
        for j in range(len(cols)):
            v = rel[i, j]
            t = "0" if j == len(METHODS) else (f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}").replace("-", "−")
            ax.text(j, i, t + ("" if star[i, j] else "°"), ha="center", va="center", fontsize=FS,
                    color="white" if np.clip(v, 0.1, 100) > 12 else INK, fontweight="bold" if best[i, j] else "normal")
    jl = len(METHODS)                                             # the LSRF column, framed: the eye starts here
    ax.add_patch(plt.Rectangle((jl - 0.5, -0.5), 1.0, ng, fill=False, ec=INK, lw=1.0, zorder=5, clip_on=False))
    low, sig = int((rel[:, :jl] > 0).sum()), int(star[:, :jl].sum())
    yn = (HMM - t1 - h1 - 1.2) / HMM                              # the point of (a), one line under the heat map
    t_ = fig.text(21.5 / WMM, yn, f"LSRF lower in {low} of {rel[:, :jl].size} pairs", fontsize=FS, fontweight="bold",
                  va="top")
    fig.canvas.draw()
    fig.text(t_.get_window_extent().x1 / fig.bbox.width, yn, f", significantly in {sig}", fontsize=FS, va="top")
    fig.text(20.0 / WMM, (HMM - t1 + 0.8) / HMM, "Method", fontsize=FS, ha="right", va="bottom")   # column header
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(cols)))
    S.bold_ours(ax.set_xticklabels(cols, rotation=40, ha="left", rotation_mode="anchor"))
    ax.set_yticks(range(ng))
    ax.set_yticklabels([gname(g) for g in S.GRID_ORDER])
    ax.set_ylabel("Grid", labelpad=1)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) Every method, leads 1–15")
    cax = axmm(fig, 93.0, t1, 1.8, h1)
    cb = fig.colorbar(im, cax=cax, ticks=[0.1, 1, 10, 100])
    cb.ax.set_yticklabels(["≤0.1", "1", "10", "100"])
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.set_label("MSE increase over LSRF (%)", labelpad=1)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=FS, length=1.5)
    bx = axmm(fig, 107.0, t1, 74.5, h1)
    bx.axvspan(-NOISE * 1e3, NOISE * 1e3, color="#E8E8E8", zorder=0, lw=0)
    bx.plot([0, 0], [-0.55, ng - 0.45], color=INK, lw=0.7, zorder=1)
    xmax = 34
    for m, (k, lab, mk) in enumerate(CLOSE):
        col = S.STACKED[lab]
        for j, g in enumerate(S.GRID_ORDER):
            d = Z[g]["bootstrap_vs_ref"][k]["d1-15"]
            y = j + (m - 1.5) * 0.18
            v, lo, hi = 1e3 * d["diff"], 1e3 * d["ci95"][0], 1e3 * d["ci95"][1]
            if v > xmax:
                bx.annotate(f"{v:.0f}", xy=(xmax - 0.3, y), xytext=(xmax - 4.4, y), fontsize=FS, va="center",
                            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=col, mutation_scale=6), color=INK)
                continue
            bx.plot(v, y, marker=mk, ms=4.0, mfc=col, mec=S.dark(col), mew=0.35, ls="", zorder=3)
    for j in range(1, ng):                                      # row rules, read across from the grid names of (a)
        bx.axhline(j - 0.5, color="#DDDDDD", lw=0.4, zorder=0.5)
    bx.set_ylim(ng - 0.45, -0.55)
    bx.set_yticks(range(ng))
    bx.set_yticklabels([])
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(-4, xmax)
    dc = np.array([[Z[g]["bootstrap_vs_ref"][k]["d1-15"]["diff"] for k, _, _ in CLOSE] for g in S.GRID_ORDER])
    bx.text(33.4, 5.0, rf"LSRF better in {(dc > 0).sum()} of {dc.size}, {(dc > NOISE).sum()} beyond $\theta$", ha="right",
            va="center", fontsize=FS, fontweight="bold", color=INK, zorder=7)   # one line, inside the Loess Plateau row
    bx.set_xlabel(r"MSE(method) $-$ MSE(LSRF), leads 1–15 ($\times10^{-3}$)", labelpad=1)
    hs = [plt.Line2D([], [], marker=mk, ms=4.0, mfc=S.STACKED[lab], mec=S.dark(S.STACKED[lab]), mew=0.35, ls="",
                     label=lab) for _, lab, mk in CLOSE]
    hs.append(plt.Rectangle((0, 0), 1, 1, fc="#E8E8E8", ec="none", label=r"$\pm\theta$"))
    bx.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.35, borderaxespad=0.2,
              fontsize=FS, handlelength=1.4, columnspacing=0.8)
    bx.set_title("(b) Closest methods, by grid")

    # ------------------------------------------------------------------ row 2: skill by lead
    t2, h2 = 63.5, 19.5
    xg = np.arange(len(S.LEAD_GROUPS))
    names = ["Precip.", "Temp.", "Wind"]
    for p, metric in enumerate(["msss", "tcc"]):
        for v in range(3):
            ax = axmm(fig, (10.0 if p == 0 else 101.0) + v * 27.5, t2, 25.5, h2)
            for k, lab, col, mk, ls in LINES:
                vals = np.array([[Z[g]["results"][k][metric][grp][v] for grp in S.LEAD_GROUPS] for g in REG])
                if k == "final_all.npz":
                    ax.fill_between(xg, vals.min(0), vals.max(0), color="#D4D4D4", lw=0, zorder=0)
                ax.plot(xg, vals.mean(0), color=col, ls=ls, marker=mk, ms=2.8, mec=S.dark(col), mew=0.35,
                        lw=1.2 if k == "final_all.npz" else 0.9, label=lab, zorder=3 if k == "final_all.npz" else 2)
            ax.axhline(0, color="#7F7F7F", lw=0.5, zorder=0)
            pick = {("msss", 0): 0, ("tcc", 1): 2}.get((metric, v))   # the values that Section V-E quotes
            if pick is not None:
                val = lambda k: np.mean([Z[g]["results"][k][metric][S.LEAD_GROUPS[pick]][v] for g in REG])  # noqa: E731
                ls_, no_ = val("final_all.npz"), val("none")
                ax.text(pick, ls_ + 0.075, f"{ls_:.2f}", ha="center", va="bottom", fontsize=FS, fontweight="bold",
                        zorder=6, bbox=dict(fc="white", ec="none", pad=0.15))
                ax.text(pick + (0.0 if pick == 0 else -0.16), no_ - 0.06, f"{no_:.2f}", ha="center" if pick == 0 else "right",
                        va="top", fontsize=FS, zorder=6)
            ax.set_xticks(xg)
            ax.set_xticklabels(S.LEAD_LABELS)
            ax.set_xlabel("Lead (days)", labelpad=1)
            ax.set_ylim(-0.05, 1.0)
            ax.set_xlim(-0.35, 3.35)
            ax.set_yticks([0, 0.5, 1.0])
            if v == 0:
                ax.set_ylabel("MSSS" if metric == "msss" else "TCC", labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            ax.set_title(f"({'cdefgh'[p * 3 + v]}) {names[v]}, {metric.upper()}")
            if p == 0 and v == 0:
                h_, l_ = ax.get_legend_handles_labels()
    S.bold_ours(fig.legend(h_[::-1], l_[::-1], loc="lower center", ncol=5, bbox_to_anchor=(0.5, (HMM - t2 + 1.0) / HMM),
                           handlelength=2.4, columnspacing=1.2, fontsize=FS, borderaxespad=0.0))

    # ------------------------------------------------------------------ row 3: streamflow skill
    t3, h3 = 101.5, 19.0
    xs = np.arange(len(FGROUPS))
    for j, (st, name) in enumerate(GAUGES):
        z = json.load(open(os.path.join(S.TEST4, f"FLOW_test_{st}.json")))
        r, b = z["results"], z["bootstrap"]["gefs - nogefs"]
        ax = axmm(fig, 10.0 + j * 43.0, t3, 40.0, h3)
        yg, yn = [r["gefs"][g]["nse"] for g in FGROUPS], [r["nogefs"][g]["nse"] for g in FGROUPS]
        ax.fill_between(xs, yn, yg, where=np.array(yg) >= np.array(yn), color="#D9D9D9", lw=0, zorder=1,
                        interpolate=True)                         # what the fused forcing adds to the flow skill
        gi = FGROUPS.index("d4-7")
        sig4 = b["d4-7"]["p_not_better"] < 0.05
        takeaway(ax, 0.98, 0.70, [("days 4–7", False), (f"{yg[gi] - yn[gi]:+.2f}" + ("" if sig4 else ", n.s."), sig4)],
                 ha="right", dy=0.16)
        for k, lab, col, ls, mk in SRC:
            y = [r[k][g]["nse"] for g in FGROUPS]
            ax.plot(xs, y, color=col, ls=ls, lw=1.2 if k == "gefs" else 0.9, label=lab, zorder=3 if k == "gefs" else 2)
            if mk != "none":
                for i, g in enumerate(FGROUPS):
                    sig = k == "gefs" and b[g]["p_not_better"] < 0.05
                    ax.plot(xs[i], y[i], marker=mk, ms=3.0, mec=col if k == "gefs" else S.dark(col), mew=0.6,
                            mfc=(col if (k != "gefs" or sig) else "white"), zorder=4)
        ax.set_ylim(-0.05, 1.0)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xticks(xs)
        ax.set_xticklabels(FLAB)
        ax.set_xlabel("Lead (days)", labelpad=1)
        if j == 0:
            ax.set_ylabel("NSE", labelpad=1)
            h_, l_ = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"({'ijkl'[j]}) {name}, NSE")

    # ------------------------------------------------------------------ row 4: largest floods
    t4, h4 = 134.5, 18.5
    for j, (st, name) in enumerate(GAUGES):
        p = np.load(os.path.join(S.TEST4, f"FLOW_test_{st}_pred.npz"))
        t0 = p["t0"].astype(int)
        d0 = int(t0.min())                                        # daily observed flow from the windows of all starts
        qd = np.full(int(t0.max()) + p["y_log"].shape[1] - d0, np.nan)
        for i, t in enumerate(t0):
            qd[t - d0:t - d0 + p["y_log"].shape[1]] = np.exp(p["y_log"][i])
        pk = d0 + int(np.nanargmax(qd))                           # the largest daily flood of the test span
        day = t0 + LEAD - 1                                       # five-day forecasts of successive starts
        q_ls, q_no = (np.exp(p[k][:, LEAD - 1]) for k in ("log_gefs", "log_nogefs"))
        win = (day >= pk - 40) & (day <= pk + 40)
        dd = np.arange(pk - 40, pk + 41)
        ddates = [D0 + dt.timedelta(days=int(d)) for d in dd]
        dates = [D0 + dt.timedelta(days=int(d)) for d in day[win]]
        ax = axmm(fig, 9.6 + j * 45.3, t4, 35.8, h4)
        ax.fill_between(ddates, 0, qd[dd - d0] / 1e3, color="#E3E3E3", lw=0, zorder=0)
        ax.plot(ddates, qd[dd - d0] / 1e3, color="#5A5A5A", lw=0.8, label="Observed flow", zorder=2)
        ax.plot(dates, q_no[win] / 1e3, color=S.C["obs_only"], lw=0.9, ls=(0, (1, 1.2)), marker="o", ms=1.6, zorder=3)
        ax.plot(dates, q_ls[win] / 1e3, color=INK, lw=1.1, marker="o", ms=1.8, zorder=4)
        po = qd[pk - d0]                                          # forecast peaks within 5 days of the observed peak,
        near = win & (np.abs(day - pk) <= 5)                       # as a share of the observed daily peak
        top = 1.55 * max(po, q_ls[win].max(), q_no[win].max())
        ax.set_ylim(0, top / 1e3)
        ax.text(0.03, 0.92, "Peak, % of observed", transform=ax.transAxes, ha="left", va="center", fontsize=FS,
                zorder=7)
        xk = 0.03
        for q, col, ls, w, lw in ((q_ls, INK, "-", "bold", 1.1), (q_no, S.C["obs_only"], (0, (1, 1.2)), "normal", 0.9)):
            ax.plot([xk, xk + 0.09], [0.76, 0.76], color=col, ls=ls, lw=lw, transform=ax.transAxes, zorder=7)
            ax.text(xk + 0.12, 0.76, f"{100 * q[near].max() / po:.0f}%", transform=ax.transAxes, ha="left",
                    va="center", fontsize=FS, fontweight=w, zorder=7)
            xk += 0.36
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_xlabel(f"Date ({ddates[40].year})", labelpad=1)
        ax.set_ylabel(r"Flow ($10^3$ m$^3$ s$^{-1}$)", labelpad=1)
        if j == 0:
            hf = ax.get_legend_handles_labels()
        ax.set_title(f"({'mnop'[j]}) {name} flood")
    S.bold_ours(fig.legend(h_[::-1] + hf[0], l_[::-1] + hf[1], loc="lower center", ncol=5,
                           bbox_to_anchor=(0.5, (HMM - t3 + 1.0) / HMM), handlelength=2.4, columnspacing=1.2,
                           fontsize=FS, borderaxespad=0.0))
    S.save(fig, "fig_results_test")


if __name__ == "__main__":
    main()
