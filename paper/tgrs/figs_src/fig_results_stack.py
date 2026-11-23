"""Fig. 4 of the 10-page paper A (author review 2026-11-21: one result figure carries at least two former figures, and
the content dropped by the compression returns): where each term acts and why the stack is fitted term by term, on
the validation period.
Row 1: (a-c) error left after each term by lead for precipitation, temperature, and wind speed, relative to
       climatology, mean of the eight grids; (d) share of the error removed over leads 1-15 that each term supplies,
       by grid; (e) grid-mean three-day rain of the wettest validation start of three grids split by term, with the
       observed total (the former case-decomposition figure).
Row 2: (f) single-stage fusion minus LSRF over leads 1-15 per grid (markers only, no whiskers: author review
       2026-11-21, no dumbbell form), band = theta;
       (g) fitting variants minus LSRF on day 1 per grid, band = first-day retraining noise; (h) fusion gap by lead
       group and by variable, mean of the grids, band = theta; (i) day-1 gain of the reanalysis term in each fitting
       variant; (j) error with in-sample instead of out-of-fold reanalysis forecasts as the decoder's base."""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

import nature_style as N
import style as S

INTERP = os.path.join(os.path.dirname(S.HERE), "figs_data", "interp")
FUS = os.path.join(os.path.dirname(S.HERE), "figs_data", "fusion")
R15 = os.path.join(S.ROOT, "exp_record", "r15")
WMM, HMM = S.COL2 / S.MM, 99.0
TERMS = [("Persistence", S.C["persistence"]), ("Teleconnection", S.C["teleconnection"]),
         ("Reanalysis term", S.C["reanalysis"]), ("Forecast decoder", S.C["nwp"])]
STRUCT = [("fusion_early.npz", "Early", "o"), ("fusion_middle.npz", "Middle", "s"), ("fusion_late.npz", "Late", "^"),
          ("fusion_gated.npz", "Gated", "v"), ("fusion_cross.npz", "Cross-attention", "D")]
VAR = [("O0", "No reanalysis term", "o", "white", "#7A7A7A"),
       ("O1g", "Synchronous sample", "s", "#C4C4C4", S.dark("#C4C4C4")),
       ("O4g", "Swapped order", "D", "#7A7A7A", S.dark("#7A7A7A")),
       ("O5g", "Joint training", "o", S.FUSION["Middle"], S.dark(S.FUSION["Middle"]))]
CASES = [("huaiup", 2, "Upper Huaihe"), ("xijiang", 1, "Xijiang"), ("hjbasin", 2, "Danjiangkou")]
SHORT = dict(S.GRID_NAMES, hjbasin="Danjiangkou")
THR = 2.6
NOISE = {"d1": 4.03, "d2-3": 2.08, "d4-7": 1.68, "d8-15": 0.88}         # SD of null differences, 3-seed arms (EB2)
INK = S.C["lsrf"]
BAND = "#E6E6E6"
FS = N.SMALL


def axmm(fig, x, top, w, h):
    """Axes from millimetres: x from the left edge, top from the top edge."""
    return fig.add_axes([x / WMM, (HMM - top - h) / HMM, w / WMM, h / HMM])


def bands(ax, cm, x):
    for j, (lab, col) in enumerate(TERMS):
        ax.fill_between(x, cm[j + 1], cm[j], color=col, lw=0, alpha=0.92, label=lab)
    ax.fill_between(x, 0, cm[4], color="#F2F2F2", lw=0, label="Remaining error")
    ax.plot(x, cm[4], color=INK, lw=1.0, label="LSRF")
    ax.set_xlim(1, 15)
    ax.set_xticks([1, 5, 10, 15])
    ax.set_ylim(0, 1)


def takeaway(ax, x, y, lines, ha="left", dy=0.105, data=False):
    """The point of a panel, written where the data leave room (author review 2026-11-23: every figure shows its point
    at a glance). Each line is (colour or None, text): a square in the term's colour associates the line with its band,
    the text stays black; numbers are computed from the data drawn."""
    tr = ax.transData if data else ax.transAxes
    step = -dy if (data and ax.yaxis_inverted()) else dy               # lines run downward on the page
    box = dict(fc="white", ec="none", pad=0.25) if data else None      # row rules pass behind, not through, the text
    for i, (col, s) in enumerate(lines):
        yy = y - i * step
        if col is not None:
            ax.plot([x], [yy], "s", ms=3.3, mfc=col, mec=S.dark(col), mew=0.35, transform=tr, clip_on=False, zorder=6)
        ax.text(x + (0.06 if col is not None else 0.0), yy, s, transform=tr, ha=ha, va="center", fontsize=FS, color=INK,
                zorder=6, bbox=box)


def grid_rows(ax, grids, labels):
    for j in range(1, len(grids)):                              # row rules between the grids
        ax.axhline(j - 0.5, color="#DDDDDD", lw=0.4, zorder=0.5)
    ax.set_yticks(range(len(grids)))
    ax.set_yticklabels([SHORT[g] for g in grids] if labels else [])
    ax.tick_params(axis="y", length=0 if not labels else 2)
    ax.set_ylim(len(grids) - 0.45, -0.55)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    D = {g: np.load(os.path.join(INTERP, f"D_{g}.npz")) for g in S.GRID_ORDER}
    x = np.arange(1, 16)

    # ------------------------------------------------------------------ row 1: horizons, shares, cases
    t1, h1 = 7.5, 24.0
    for v, xx in enumerate((9.0, 37.0, 65.0)):
        ax = axmm(fig, xx, t1, 24.0, h1)
        c = np.stack([D[g]["cum_mse"][:5, :, v] / D[g]["cum_mse"][0, :, v] for g in S.GRID_ORDER]).mean(0)
        bands(ax, c, x)
        ax.set_xlabel("Lead (days)", labelpad=1)
        if v == 0:
            ax.set_ylabel("MSE / climatology", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"({'abc'[v]}) {S.VARS[v]}")
        if v == 0:
            h_, l_ = ax.get_legend_handles_labels()
        # the point of each panel, in the light area of the error that is left (Section V-C)
        notes = {0: [(S.C["nwp"], "decoder: days 1–10"), (S.C["reanalysis"], "reanalysis: first days")],
                 1: [(S.C["teleconnection"], "teleconnection:"), (None, "     first week")],
                 2: [(S.C["persistence"], "persistence:"), (None, "     every lead")]}[v]
        takeaway(ax, 0.30 if v == 0 else 0.42, 0.27 if v == 0 else 0.24, notes)
    h_ = [plt.Rectangle((0, 0), 1, 1, fc="#BDBDBD", ec="none", label="Climatology")] + h_ + \
        [plt.Line2D([], [], color=INK, lw=0, marker="|", ms=6, mew=1.0, label="Observed total")]
    S.bold_ours(fig.legend(handles=h_, loc="upper center", ncol=len(h_), bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
                           columnspacing=0.9, fontsize=FS, borderaxespad=0.1))
    ax = axmm(fig, 106.0, t1, 28.0, h1)                                   # (d) shares by grid
    rows = []
    for g in S.GRID_ORDER:
        m = D[g]["cum_mse"][:5].mean(axis=(1, 2))
        rows.append((m[:-1] - m[1:]) / (m[:-1] - m[1:]).sum())
    M = np.array([D[g]["cum_mse"][:5].mean(axis=(1, 2)) for g in S.GRID_ORDER]).mean(0)
    rows.append((M[:-1] - M[1:]) / (M[:-1] - M[1:]).sum())
    yy = np.r_[np.arange(len(S.GRID_ORDER)), len(S.GRID_ORDER) + 0.35]
    for i, (r, y) in enumerate(zip(rows, yy)):
        left = 0.0
        for j, (_, col) in enumerate(TERMS):
            ax.barh(y, 100 * r[j], left=left, height=0.8 if i < len(rows) - 1 else 0.95, color=col, ec="white", lw=0.3)
            if j in (0, 3) and i == len(rows) - 1:
                ax.text(left + 50 * r[j], y, f"{100 * r[j]:.0f}", ha="center", va="center", fontsize=FS,
                        color="white" if j == 0 else INK)
            left += 100 * r[j]
    ax.set_yticks(yy)
    ax.set_yticklabels([SHORT[g] for g in S.GRID_ORDER] + ["Eight grids"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(yy[-1] + 0.6, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of removed error (%)", labelpad=1)
    ax.set_title("(d) Leads 1–15, by grid")
    ax = axmm(fig, 150.0, t1, 30.0, h1)                                   # (e) heavy-rain cases
    for i, (g, ci, name) in enumerate(CASES):
        z = D[g]
        mu, sd, m = float(z["mean"][0]), float(z["std"][0]), z["mask"].astype(bool)
        f = lambda a: float(np.nansum(np.where(m, a, 0)) / m.sum())      # noqa: E731
        clim, obs, terms = z[f"case{ci}_clim"][:3, 0], z[f"case{ci}_obs"][:3, 0], z[f"case{ci}_terms"][:, :3, 0]
        parts = [("#BDBDBD", f(np.maximum(mu + sd * clim, 0).sum(0)))] + \
            [(col, f(sd * terms[k].sum(0))) for k, (_, col) in enumerate(TERMS)]
        left, neg = 0.0, 0.0
        for col, v in parts:                                      # a negative term is drawn left of zero
            if v < 0:
                ax.barh(i, v, left=neg, height=0.62, color=col, ec="white", lw=0.3)
                neg += v
                continue
            ax.barh(i, v, left=left, height=0.62, color=col, ec="white", lw=0.3)
            if v >= 12:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=FS,
                        color="white" if col in (S.C["reanalysis"], S.C["persistence"]) else INK)
            left += v
        to = f(np.maximum(mu + sd * (clim + obs), 0).sum(0))
        ax.plot([to, to], [i - 0.42, i + 0.42], color=INK, lw=1.0)
        ax.text(to + 2.0, i, f"{to:.0f}", ha="left", va="center", fontsize=FS)
        fc = sum(v for _, v in parts)                              # the forecast, as a share of the observed total
        ax.text(left + 1.5, i, f"{100 * fc / to:.0f}%", ha="left", va="center", fontsize=FS, fontweight="bold")
    ax.set_yticks(range(len(CASES)))
    ax.set_yticklabels([c[2] for c in CASES])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(CASES) - 0.5, -0.5)
    ax.set_xlim(-5, 140)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Three-day rain (mm); % of observed", labelpad=1)
    ax.set_title("(e) Heavy-rain cases")

    # ------------------------------------------------------------------ row 2: fitting term by term
    t2, h2 = 50.5, 33.0
    files = {os.path.basename(p)[len("DENSE_val_"):-5]: p for p in glob.glob(os.path.join(FUS, "DENSE_val_*.json"))}
    grids = [g for g in S.GRID_ORDER if g in files]
    Z = {g: json.load(open(files[g]))["bootstrap_vs_ref"] for g in grids}
    E = {g: json.load(open(os.path.join(R15, f"EA1_{g}.json")))["results"] for g in grids}
    ax = axmm(fig, 15.5, t2, 30.0, h2)                                   # (f) single-stage fusion per grid
    ax.axvspan(-THR, THR, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.6)
    for m, (k, lab, mk) in enumerate(STRUCT):
        col = S.FUSION[lab]
        for j, g in enumerate(grids):
            d = Z[g][k]["d1-15"]
            y = j + (m - 2) * 0.15
            ax.plot(1e3 * d["diff"], y, marker=mk, ms=3.8, mfc=col, mec=S.dark(col), mew=0.35, ls="", zorder=3)
    grid_rows(ax, grids, True)
    dd = np.array([[Z[g][k]["d1-15"]["diff"] for k, _, _ in STRUCT] for g in grids])
    takeaway(ax, 32.6, 3.0, [(None, "single-stage worse"), (None, f"in {(dd > 0).sum()} of {dd.size} pairs,"),
                             (None, rf"{(dd > THR * 1e-3).sum()} beyond $\theta$")], ha="right", dy=0.55, data=True)
    ax.set_xlim(-4, 33)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel(r"$\Delta$MSE, days 1–15 ($\times10^{-3}$)", labelpad=1)
    ax.set_title("(f) Single-stage fusion")
    ax = axmm(fig, 47.5, t2, 27.0, h2)                                   # (g) fitting variants per grid
    ax.axvspan(-2 * NOISE["d1"], 2 * NOISE["d1"], color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.6)
    for j, g in enumerate(grids):
        for m, (k, lab, mk, fc, ec) in enumerate(VAR):
            v = 1e3 * E[g][k]["vs_ref"]["d1"]["diff"]
            ax.plot(v, j + (m - 1.5) * 0.17, mk, ms=3.2, mfc=fc, mec=ec, mew=0.7 if fc == "white" else 0.35, zorder=3)
    grid_rows(ax, grids, False)
    dj = np.array([E[g]["O5g"]["vs_ref"]["d1"]["diff"] for g in grids])
    takeaway(ax, 27.6, 3.75, [(None, "joint training"), (None, f"worse in {(dj > 0).sum()} of {len(dj)}")], ha="right",
             dy=0.52, data=True)
    ax.set_xlim(-10, 28)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel(r"$\Delta$MSE, day 1 ($\times10^{-3}$)", labelpad=1)
    ax.set_title("(g) Fitting variants")
    ax = axmm(fig, 85.0, t2, 34.0, h2)                                   # (h) gap by lead and by variable
    ax.axhspan(-THR, THR, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=0.6)
    xl, xv = np.arange(4), 4.7 + np.arange(3)
    for m, (k, lab, mk) in enumerate(STRUCT):
        col = S.FUSION[lab]
        L = 1e3 * np.array([[Z[g][k][grp]["diff"] for grp in S.LEAD_GROUPS] for g in grids]).mean(0)
        V = 1e3 * np.array([Z[g][k]["by_var_d1-15"] for g in grids]).mean(0)
        ax.plot(xl, L, color=col, marker=mk, ms=3.0, mec=S.dark(col), mew=0.35, lw=1.0)
        ax.plot(xv + (m - 2) * 0.12, V, ls="none", marker=mk, ms=3.0, mfc=col, mec=S.dark(col), mew=0.35)
    ax.axvline(4.05, color=INK, lw=0.4, ls=(0, (2, 2)))
    ax.set_xticks(np.r_[xl, xv])
    ax.set_xticklabels(S.LEAD_LABELS + ["P", "T", "W"])
    ax.set_xlim(-0.4, 7.1)
    ax.set_ylim(-4, 48)
    ax.set_ylabel(r"$\Delta$MSE ($\times10^{-3}$)", labelpad=1)
    ax.set_xlabel("Lead (days)      variable", labelpad=1)
    takeaway(ax, 1.3, 42.0, [(None, "single-stage worse,"), (None, "most on day 1")], dy=4.6, data=True)
    ax.set_title("(h) Fusion gap")
    ax = axmm(fig, 128.0, t2, 22.0, h2)                                  # (i) reanalysis gain by variant
    keys = [("O1", "LSRF"), ("O1g", "Synchr."), ("O4g", "Swapped"), ("O5g", "Joint")]
    rng = np.random.default_rng(2)
    for i, (k, lab) in enumerate(keys):
        v = np.array([1e3 * E[g][k]["contrib_re"]["d1"] for g in grids])
        ax.bar(i, np.median(v), width=0.62, color=S.C["reanalysis"] if k == "O1" else "#CFE7DE", ec="#00694C", lw=0.5,
               zorder=1)
        ax.plot(i + rng.uniform(-0.16, 0.16, len(v)), v, "o", ms=2.8, mfc="white", mec=INK, mew=0.45, zorder=3)
    ax.axhline(0, color=INK, lw=0.6)
    full = np.array([E[g]["O1"]["contrib_re"]["d1"] for g in grids])
    lost = 100 * (1 - np.array([E[g]["O1g"]["contrib_re"]["d1"] for g in grids]) / full)
    takeaway(ax, 2.0, 22.5, [(None, "shared starts"), (None, f"lose {lost.min():.0f}–{lost.max():.0f}%")], ha="center",
             dy=3.6, data=True)
    ax.set_xticks(range(len(keys)))
    S.bold_ours(ax.set_xticklabels([k[1] for k in keys], rotation=35, ha="right", rotation_mode="anchor"))
    ax.set_ylim(-5, 38)
    ax.set_ylabel(r"Gain, day 1 ($\times10^{-3}$)", labelpad=1)
    ax.set_title("(i) Reanalysis gain")
    ax = axmm(fig, 158.0, t2, 22.0, h2)                                  # (j) in-sample hand-off
    lead = ["d1", "d2-3", "d4-7", "d8-15"]
    xx = np.arange(len(lead))
    nz = np.array([2 * NOISE[k] for k in lead])
    ax.fill_between(np.r_[xx - 0.5, xx[-1] + 0.5], np.r_[-nz, -nz[-1]], np.r_[nz, nz[-1]], step="post", color=BAND,
                    lw=0, zorder=0)
    ax.axhline(0, color=INK, lw=0.6)
    allv = []
    for g in S.GRID_ORDER:
        p = os.path.join(R15, f"EA2_{g}.json")
        if os.path.exists(p):
            b = json.load(open(p))["bootstrap_vs_ref"]["r15/ea2_ins.npz"]
            allv.append([1e3 * b[k]["diff"] for k in lead])
            ax.plot(xx, allv[-1], color="#9CB3C9", lw=0.5, zorder=2)
    ax.plot(xx, np.median(allv, 0), "-o", color=INK, lw=1.1, ms=3.0, zorder=3)
    av = np.array(allv)
    takeaway(ax, 3.45, 10.3, [(None, "in-sample worse"), (None, f"in {(av[:, 1] > 0).sum()} of {len(av)} grids,"),
                              (None, "days 2–3")], ha="right", dy=1.45, data=True)
    ax.set_xticks(xx)
    ax.set_xticklabels(S.LEAD_LABELS, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(r"$\Delta$MSE ($\times10^{-3}$)", labelpad=1)
    ax.set_title("(j) In-sample hand-off")
    # one key for the markers of (f)-(h)
    hs = [plt.Line2D([], [], ls="none", label="Single-stage:")]
    hs += [plt.Line2D([], [], color=S.FUSION[lab], marker=mk, ms=3.0, mec=S.dark(S.FUSION[lab]), mew=0.35, lw=1.0,
                      label=lab) for _, lab, mk in STRUCT]
    hs += [plt.Line2D([], [], ls="none", label="   Fitting variant:")]
    hs += [plt.Line2D([], [], ls="none", marker=mk, ms=3.2, mfc=fc, mec=ec, mew=0.7 if fc == "white" else 0.35, label=lab)
           for _, lab, mk, fc, ec in VAR]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, (HMM - t2 + 0.8) / HMM),
               handlelength=1.4, handletextpad=0.35, columnspacing=0.8, fontsize=FS, borderaxespad=0.0)
    S.save(fig, "fig_results_stack")


if __name__ == "__main__":
    main()
