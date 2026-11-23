"""Fig. 2 of paper A, one real forecast read as a matrix, with one point per row (author review 2026-11-23: "A论文的 fig 2
有些混乱，一是小字过多，二是重点不够突出").

Columns are the terms in fitting order. Each row makes one point, stated in its subfigure caption and carried by bold,
data-computed numbers:
(a) Each term reads its own modality: the real input at this start, with one short title and no in-plot notes.
(b) Each term learns from its own record: bars of fit starts (area = number) around the box of the starts that all
    sources share, with the counts in bold; and the error each term removes at each lead.
(c) Each term fits the error left by the last, and the terms sum to the forecast: bold additions along the top row, and
    a shrinking black bar with the RMSE along the bottom row; the last column compares the sum with the observation.

Details that the text states (window lengths, extra fields, leads read by the decoder, out-of-fold blocks) are no longer
drawn. Running example: Upper Huaihe grid, start 2 June 2000, the wettest validation start of the grid. One signed-power
colour scale serves every rain map."""
import os

import cmcrameri.cm as cmc
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import fig_system as F
import nature_style as N
import style as S

W, H = S.COL2 / S.MM, 87.4
INK = N.INK
T_HEAD, T_TITLE, T_TICK, T_KEY = 8.0, 7.0, 6.5, 8.0        # heads, chart titles, ticks, key numbers
KEYS = ["clim", "obs", "rea", "nwp"]
FILL = {"clim": "#F0F0F0", "obs": "#DFECF6", "rea": "#DAF0E8", "nwp": "#FCEED3", "sum": "#FFFFFF"}
DARK = {"clim": "#5F5F5F", "obs": "#00527F", "rea": "#00694C", "nwp": "#9A6A00", "sum": INK}
BAR = {"clim": "#9E9E9E", "obs": S.C["gauge"], "rea": S.C["reanalysis"], "nwp": S.C["nwp"]}
CX = [4.2 + i * 35.5 for i in range(5)]                     # the five columns
CW = 33.4
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]
FO, FR, FN = r"$f_{\mathrm{obs}}$", r"$f_{\mathrm{rea}}$", r"$f_{\mathrm{nwp}}$"
MU, YH, YY = r"$\boldsymbol{\mu}$", r"$\hat{\mathbf{y}}$", r"$\mathbf{y}$"


def txt(ax, x, y, s, size=T_TICK, ha="center", va="center", z=12, color=INK, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=z, **kw)


def axmm(fig, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.patch.set_alpha(0)
    a.tick_params(length=1.3, width=0.4, pad=0.8, labelsize=T_TICK)
    for s_ in ("left", "bottom"):
        a.spines[s_].set_linewidth(0.45)
    return a


def arrow(ax, p, q, lw=0.6, z=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5.0, lw=lw, color=INK, shrinkA=0, shrinkB=0,
                                 zorder=z))


def bold_count(v):
    return r"$\mathbf{" + f"{int(v):,}".replace(",", r"\,") + "}$"


def main():
    S.setup()
    fig = plt.figure(figsize=(W * S.MM, H * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    L = np.load(os.path.join(S.DATA, "system_ledger_huaiup_20000602.npz"))
    Z = np.load(os.path.join(S.DATA, "system_sample_huaiup_20000602.npz"))
    d = np.load(os.path.join(S.DATA, "interp", "D_huaiup.npz"))
    mu, sd = float(d["mean"][0]), float(d["std"][0])
    clim, obs, terms = d["case2_clim"][:, 0], d["case2_obs"][:, 0], d["case2_terms"][:, :, 0]     # [7,..], [4,7,..]
    m = d["mask"].astype(bool)
    lat, lon = d["lat"].astype(float), d["lon"].astype(float)
    gext = [lon.min() - 0.125, lon.max() + 0.125, lat.min() - 0.125, lat.max() + 0.125]
    gasp = (gext[1] - gext[0]) * np.cos(np.radians(lat.mean())) / (gext[3] - gext[2])

    # ------------------------------------------------------------ column heads, in fitting order
    hy, hh = H - 0.4, 4.7
    heads = [("clim", "A", "Climatology " + MU), ("obs", "B", "Observation term " + FO),
             ("rea", "C", "Reanalysis term " + FR), ("nwp", "D", "Forecast decoder " + FN),
             ("sum", "E", "Sum " + YH + ", drives streamflow")]
    for i, (key, num, name) in enumerate(heads):
        x = CX[i]
        ax.add_patch(FancyBboxPatch((x, hy - hh), CW, hh, boxstyle="round,pad=0,rounding_size=0.9", fc=FILL[key],
                                    ec=DARK[key], lw=0.8, zorder=3))
        ax.add_patch(Circle((x + 2.0, hy - hh / 2), 1.4, fc=DARK[key], ec="none", zorder=4))
        txt(ax, x + 2.0, hy - hh / 2 - 0.05, num, T_TICK, color="white", fontweight="bold")
        txt(ax, x + 4.0, hy - hh / 2, name, T_HEAD, ha="left")
        if i < 4:
            arrow(ax, (x + CW + 0.1, hy - hh / 2), (CX[i + 1] - 0.1, hy - hh / 2))

    # ------------------------------------------------------------ (a) each term reads its own modality
    yt, y0a, ha = H - 7.05, H - 20.2, 11.6                     # title line, chart bottom, chart height
    titles = [r"$\mathbf{x}$  rain by date (mm d$^{-1}$)", r"$\mathbf{x}$  recent anomaly (mm d$^{-1}$)",
              r"$\mathbf{r}$  850-hPa humidity, wind, 1 June", r"$\mathbf{g}$  model rain by lead (mm d$^{-1}$)",
              r"$\mathbf{y}$  observed rain, 2–4 June"]
    for x, s_ in zip(CX, titles):
        txt(ax, x + 0.2, yt - 0.75, s_, T_TITLE, ha="left", va="baseline")

    a1 = axmm(fig, CX[0] + 3.4, y0a, CW - 3.8, ha)            # climatology: the annual cycle
    a1.plot(np.arange(365), L["doy_clim"], color=DARK["clim"], lw=1.2)
    a1.axvspan(152, 155, color=S.C["gauge"], lw=0)
    top = float(L["doy_clim"].max()) * 1.3
    a1.text(147, top * 0.86, "2–4 June", fontsize=T_TICK, ha="right", va="center")
    a1.set_xlim(0, 364)
    a1.set_ylim(0, top)
    a1.set_yticks([0, 4, 8])
    a1.set_xticks([0, 90, 181, 273])
    a1.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])

    a2 = axmm(fig, CX[1] + 3.8, y0a, CW - 4.2, ha)            # observation term: recent days and long means
    a2.bar(np.arange(14), L["phi_daily"], width=0.78, color=BAR["obs"], lw=0)
    xm = 15.4 + np.arange(4) * 3.2
    a2.bar(xm, L["phi_means"], width=2.2, color="#74A9CF", lw=0)
    a2.axhline(0, color=INK, lw=0.45)
    a2.set_xlim(-0.8, xm[-1] + 1.3)
    a2.set_ylim(-6, 29)
    a2.set_yticks([0, 10, 20])
    a2.set_xticks([0, 7, 13, xm.mean()])
    a2.set_xticklabels(["−14", "−7", "−1 d", "30–400 d"])
    a2.spines["bottom"].set_visible(False)

    rlat, rlon = Z["rea_lat"].astype(float), Z["rea_lon"].astype(float)     # reanalysis term: the analysed state
    rext = [rlon.min() - 0.75, rlon.max() + 0.75, rlat.min() - 0.75, rlat.max() + 0.75]
    rh = 13.8
    rw = rh * (rext[1] - rext[0]) * np.cos(np.radians(rlat.mean())) / (rext[3] - rext[2])
    rx, ry = CX[2] + 0.3, y0a - 2.3
    ax.imshow(Z["rea_q850"].astype(float), extent=(rx, rx + rw, ry, ry + rh), origin="upper", cmap=cmc.broc_r,
              norm=Normalize(-3, 3), interpolation="bicubic", aspect="auto", zorder=4)
    ax.add_patch(Rectangle((rx, ry), rw, rh, fc="none", ec=DARK["rea"], lw=0.6, zorder=8))
    F.coast_in_rect(ax, rext, (rx, ry, rw, rh), lw=0.25)
    ax.add_patch(Rectangle((rx + (gext[0] - rext[0]) / (rext[1] - rext[0]) * rw,
                            ry + (gext[2] - rext[2]) / (rext[3] - rext[2]) * rh),
                           (gext[1] - gext[0]) / (rext[1] - rext[0]) * rw, (gext[3] - gext[2]) / (rext[3] - rext[2]) * rh,
                           fc="none", ec=INK, lw=0.7, zorder=9))
    jj, ii = np.meshgrid(np.arange(2, len(rlon) - 1, 4), np.arange(2, len(rlat) - 1, 4))
    qscale = 6.0                                              # m/s per mm of the drawing
    Q = ax.quiver(rx + (rlon[jj] - rext[0]) / (rext[1] - rext[0]) * rw, ry + (rlat[ii] - rext[2]) / (rext[3] - rext[2]) * rh,
                  L["u850"][ii, jj], L["v850"][ii, jj], angles="xy", scale_units="xy", scale=qscale, width=0.0011,
                  headwidth=4.2, headlength=5.0, headaxislength=4.4, pivot="mid", color=INK, zorder=8)
    Q.set_clip_path(Rectangle((rx, ry), rw, rh, transform=ax.transData))
    cbx = rx + rw + 0.8
    ax.imshow(np.linspace(1, 0, 128)[:, None], extent=(cbx, cbx + 1.0, ry, ry + rh), cmap=cmc.broc_r, aspect="auto", zorder=5)
    ax.add_patch(Rectangle((cbx, ry), 1.0, rh, fc="none", ec="#5F5F5F", lw=0.35, zorder=6))
    for t in (-3, 0, 3):
        yy = ry + (t + 3) / 6 * rh
        ax.plot([cbx + 1.0, cbx + 1.4], [yy, yy], color=INK, lw=0.4, zorder=6)
        txt(ax, cbx + 1.7, yy, f"{t:d}".replace("-", "−"), ha="left", va="center" if t == 0 else ("bottom" if t < 0 else "top"))
    tx_ = cbx + 5.6
    txt(ax, tx_, ry + rh, "SD", ha="left", va="top")
    arrow(ax, (tx_, ry + 3.0), (tx_ + 10 / qscale, ry + 3.0), lw=0.5)
    txt(ax, tx_, ry + 2.2, "10 m s$^{-1}$", ha="left", va="top")

    a4 = axmm(fig, CX[3] + 3.8, y0a, CW - 4.2, ha)            # decoder: the model run against the slower terms
    leads = np.arange(1, 8)
    slower = (mu + sd * (clim + terms[0] + terms[1] + terms[2]))[:, m].mean(1)
    a4.bar(leads, L["gefs_lead"][:7], width=0.66, color=BAR["nwp"], lw=0, label="forecast model")
    a4.plot(leads, slower, color=INK, lw=1.0, marker="o", ms=2.2, label="slower terms")
    a4.set_xlim(0.4, 7.6)
    a4.set_ylim(0, 58)
    a4.set_yticks([0, 25, 50])
    a4.set_xticks(leads)
    a4.tick_params(axis="x", pad=0.6)
    a4.legend(loc="upper right", fontsize=T_TICK, frameon=False, handlelength=1.0, handletextpad=0.35, labelspacing=0.15,
              borderaxespad=0.0, borderpad=0.0)

    clip = lambda a: np.where(m, a, np.nan)                   # noqa: E731
    gm = lambda a: float(a[m].mean())                         # noqa: E731
    rmse = lambda a: float(np.sqrt((a[m] ** 2).mean()))       # noqa: E731
    y3 = (mu + sd * (clim[:3] + obs[:3])).sum(0)
    add = [(mu + sd * clim[:3]).sum(0), sd * (terms[0, :3] + terms[1, :3]).sum(0), sd * terms[2, :3].sum(0),
           sd * terms[3, :3].sum(0)]
    left = []
    r_ = y3.copy()
    for a_ in add:
        r_ = r_ - a_
        left.append(r_.copy())
    fc3 = np.maximum(mu + sd * (clim[:3] + terms[:, :3].sum(0)), 0).sum(0)
    cnorm = FuncNorm((lambda v: np.sign(v) * np.abs(v) ** 0.42, lambda u: np.sign(u) * np.abs(u) ** (1 / 0.42)),
                     vmin=-210, vmax=210)                     # signed power: weak terms and the storm core both read
    mh, mw = 15.4, 15.4 * gasp
    mx = [c + 1.0 for c in CX]

    tw_ = rh * gasp                                           # the observed target, last column of (a)
    tx0 = CX[4] + (CW - tw_) / 2
    F.img(ax, tx0, ry, tw_, rh, clip(y3), F.CON, norm=cnorm, frame=DARK["clim"], lw=0.5)
    txt(ax, tx0 + 0.6, ry + 0.5, f"{gm(y3):.0f} mm", T_KEY, ha="left", va="bottom", fontweight="bold", path_effects=HALO)
    S.subcap_text(ax, W / 2, H - 23.2, "a", "Each term reads its own modality")

    # ------------------------------------------------------------ (b) each term learns from its own record
    ytb = H - 27.4
    yl1, unit = H - 29.0, 2.6                                 # top of the lanes; bar height of 365 starts per year
    bx0, bx1 = CX[0] + 5.0, 52.0
    yr = lambda t: bx0 + (t - 1961) / (2000 - 1961) * (bx1 - bx0)        # noqa: E731
    txt(ax, CX[0] + 0.2, ytb, "Fit starts of each term (bar area = number)", T_TITLE, ha="left")
    s0, s1 = float(L["span"][0]), float(L["span"][1])
    blocks = L["rea_blocks"]
    n = L["counts"]
    t_first, t_last = float(blocks[0, 0]), float(blocks[-1, 1])
    ratio = float(n[2]) / float(n[3])
    lanes = [("clim", MU, 365, s0, s1, bold_count(n[0])),
             ("obs", FO, 73, t_first, 1999.33, bold_count(n[1])),
             ("rea", FR, 365, t_first, t_last, bold_count(n[2]) + rf"  ${ratio:.1f}\times$ shared"),
             ("nwp", FN, n[3] / (1999.46 - 1984.93), 1984.93, 1999.46, bold_count(n[3]) + "  shared by all")]
    y = yl1
    for key, sym, rate, a_, b_, lab in lanes:
        hb = max(unit * rate / 365, 0.6)
        yb = y - hb
        yc = y - hb / 2
        txt(ax, bx0 - 0.8, yc, sym, T_TITLE, ha="right")
        ax.add_patch(Rectangle((yr(a_), yb), yr(b_) - yr(a_), hb, fc=BAR[key], ec="none", zorder=4))
        txt(ax, yr(2000) + 0.8, yc, lab, T_TITLE, ha="left")
        y = yb - 0.85
    ybase = y + 0.4
    ax.plot([bx0, bx1], [ybase, ybase], color=INK, lw=0.45, zorder=6)
    for t, lab in ((1961, "1961"), (1985, "1985"), (1999.5, "1999")):
        ax.plot([yr(t)] * 2, [ybase, ybase - 0.5], color=INK, lw=0.4, zorder=6)
        txt(ax, yr(t), ybase - 0.75, lab, va="top")
    ax.add_patch(Rectangle((yr(1984.93), ybase), yr(1999.46) - yr(1984.93), yl1 + 0.12 - ybase, fc="#FFF4D9",
                           ec=DARK["nwp"], lw=0.8, zorder=3))           # the starts that all sources share

    a5 = axmm(fig, CX[2] + 4.0, ybase, CX[4] + CW - CX[2] - 4.0, yl1 - ybase)   # error removed at each lead
    k = np.arange(1, 16)
    g = L["gain"]
    up, dn = np.zeros(15), np.zeros(15)                       # gains stack upward, the few small losses downward
    hnd = []
    for key, jg, sym in (("obs", 0, FO), ("rea", 1, FR), ("nwp", 2, FN)):      # bottom to top in fitting order
        v = g[jg]
        hnd.append(a5.bar(k, v, width=0.76, bottom=np.where(v >= 0, up, dn), color=BAR[key], lw=0, label=sym))
        up += np.maximum(v, 0)
        dn += np.minimum(v, 0)
    a5.axhline(0, color=INK, lw=0.45)
    a5.plot([7.5, 7.5], [0, 0.6], color="#6F6F6F", lw=0.5, ls=(0, (2.0, 1.4)))
    a5.set_xlim(0.4, 15.6)
    a5.set_ylim(-0.02, 0.62)
    a5.set_yticks([0, 0.3, 0.6])
    a5.set_yticklabels(["0", "0.3", "0.6"])
    a5.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    a5.spines["bottom"].set_visible(False)
    a5.text(7.72, 0.47, FR + " stops at day 7", fontsize=T_TITLE, ha="left", va="center")
    a5.legend(handles=hnd[::-1], loc="upper right", ncol=3, fontsize=T_KEY, frameon=False, handlelength=0.9, handleheight=0.9,
              handletextpad=0.35, columnspacing=1.2, borderaxespad=0.0, borderpad=0.0)
    txt(ax, CX[2] + 0.2, ytb, r"Rain error removed at each lead day, validation period (SD$^2$)", T_TITLE, ha="left")
    S.subcap_text(ax, W / 2, H - 42.2, "b", "Each term learns from its own record and acts over its own leads")

    # ------------------------------------------------------------ (c) the error shrinks, and the terms sum to the forecast
    ya, yb_ = H - 64.6, H - 83.4                              # bottoms of the two rows of maps
    names = [MU, FO, FR, FN]
    txt(ax, 1.7, ya + mh / 2, "Term adds", T_TITLE, rotation=90)
    txt(ax, 1.7, yb_ + mh / 2, "Error left", T_TITLE, rotation=90)
    r0 = rmse(left[0])
    bar_full = 0.46 * mw
    for i, key in enumerate(KEYS):
        F.img(ax, mx[i], ya, mw, mh, clip(add[i]), F.CON, norm=cnorm, frame=DARK[key], lw=0.8)
        sign = "" if i == 0 else "+"
        txt(ax, mx[i], ya + mh + 1.2, f"{names[i]}  {sign}{gm(add[i]):.0f} mm", T_KEY, ha="left", va="baseline", fontweight="bold")
        F.img(ax, mx[i], yb_, mw, mh, clip(left[i]), F.CON, norm=cnorm, frame=DARK["clim"], lw=0.45)
        e_ = rmse(left[i])                                    # the error left: a bar that shrinks, and its RMSE
        ax.add_patch(Rectangle((mx[i], yb_ + mh + 0.75), bar_full * e_ / r0, 1.05, fc="#2F2F2F", ec="none", zorder=7))
        txt(ax, mx[i] + bar_full + 0.7, yb_ + mh + 1.3, f"{e_:.0f} mm", T_KEY, ha="left", fontweight="bold")
        xv = mx[i] + mw - 1.6
        arrow(ax, (xv, ya - 0.05), (xv, yb_ + mh + 0.1))
        if i < 3:                                             # the next term is fitted to this error
            xg = mx[i] + mw + (mx[i + 1] - mx[i] - mw) / 2
            ym = yb_ + mh * 0.5
            ytop = ya + mh * 0.28
            ax.plot([mx[i] + mw + 0.05, xg, xg], [ym, ym, ytop], color=INK, lw=0.6, zorder=9, solid_joinstyle="miter")
            arrow(ax, (xg, ytop), (mx[i + 1] - 0.1, ytop))
            txt(ax, xg, ya + mh * 0.72, "+", 11.0, fontweight="bold")
    txt(ax, mx[3] + mw + (mx[4] - mx[3] - mw) / 2, ya + mh / 2, "=", 11.0, fontweight="bold")
    F.img(ax, mx[4], ya, mw, mh, clip(fc3), F.CON, norm=cnorm, frame=INK, lw=0.9)         # the forecast
    txt(ax, mx[4], ya + mh + 1.2, f"{YH}  {gm(fc3):.0f} mm", T_KEY, ha="left", va="baseline", fontweight="bold")

    cx_ = mx[4] + mw + 0.8                                    # the colour scale of every rain map
    vals = cnorm.inverse(np.linspace(0, 1, 256))
    ax.imshow(np.asarray(vals)[:, None], extent=(cx_, cx_ + 1.0, ya, ya + mh), origin="lower", cmap=F.CON, norm=cnorm,
              aspect="auto", zorder=5, interpolation="bilinear")
    ax.add_patch(Rectangle((cx_, ya), 1.0, mh, fc="none", ec="#5F5F5F", lw=0.35, zorder=6))
    for t, lab in ((-100, "−100"), (-10, "−10"), (0, "0"), (10, "10"), (100, "100")):
        yy = ya + float(cnorm(t)) * mh
        ax.plot([cx_ + 1.0, cx_ + 1.35], [yy, yy], color=INK, lw=0.4, zorder=6)
        txt(ax, cx_ + 1.55, yy, lab, ha="left", va="center")
    txt(ax, cx_ + 0.5, ya + mh + 1.2, "mm", T_TICK, ha="center", va="baseline")

    txt(ax, mx[4], yb_ + mh + 1.3, "Grid-mean rain (mm)", T_TITLE, ha="left")    # the sum against the observation
    a6 = axmm(fig, CX[4] + 4.2, yb_ + 2.7, CW - 4.6, mh - 3.2)
    start = 0.0
    for i, key in enumerate(KEYS):
        v = gm(add[i])
        a6.barh(1, v, left=start, height=0.62, color=BAR[key], lw=0)
        start += v
    a6.barh(0, gm(y3), height=0.62, color="#2F2F2F", lw=0)
    a6.text(start + 1.5, 1, f"{gm(fc3):.0f}", fontsize=T_KEY, fontweight="bold", ha="left", va="center")
    a6.text(gm(y3) + 1.5, 0, f"{gm(y3):.0f}", fontsize=T_KEY, fontweight="bold", ha="left", va="center")
    a6.set_xlim(0, 132)
    a6.set_ylim(-0.55, 1.55)
    a6.set_yticks([0, 1])
    a6.set_yticklabels([YY, YH], fontsize=T_TITLE)
    a6.set_xticks([0, 50, 100])
    a6.tick_params(axis="x", pad=0.6)
    S.subcap_text(ax, W / 2, H - 84.1, "c", "Each term fits the error left by the last, and the terms sum to the forecast of 2–4 June")
    for ln in ax.lines:                                       # coastlines clipped to their maps do not widen the figure
        if ln.get_clip_path() is not None:
            ln.set_in_layout(False)
    print("sum of terms %.2f, forecast %.2f, observed %.2f; rmse %s; reanalysis/shared starts %.2f" % (
        sum(gm(a_) for a_ in add), gm(fc3), gm(y3), [round(rmse(x), 1) for x in left], ratio))
    S.save(fig, "fig_system_v5")


if __name__ == "__main__":
    main()
