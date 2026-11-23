"""Fig. 2 of paper A, one real forecast read as a matrix of terms, redrawn for legibility (author review 2026-11-23:
"子图名称过长，不方便阅读。很多图的纵坐标有表示含义的，却没有标注。而且图内的文本大小起码要和图注文本大小一致").

Every text is at least the size of the printed figure caption (7.97 pt): the drawing is set in 8.1 pt, which prints at
about 8.05 pt once the PDF is scaled to the text width. The column heads are 9 pt, so that their subscripts keep the 6-pt
script size of the caption. Subfigure names are short, and each chart labels its axes with variable and unit:
(a) Modality inputs: what each term reads at this start.
(b) Fit starts: the record of each term, around the box of the starts that all sources share.
(c) Rain error removed: the error each term removes at each lead over the validation period.
(d) Residual stacking: what each term adds on 2-4 June, the error it leaves, and the sum against the observation.

Running example: Upper Huaihe grid, start 2 June 2000, the wettest validation start of the grid. One signed-power colour
scale serves every rain map. All numbers are computed from the saved run."""
import os

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import fig_system as F
import nature_style as N
import style as S

W, H = S.COL2 / S.MM, 87.3
INK = N.INK
T, T_HEAD = 8.1, 9.0                                        # all text; column heads
KEYS = ["clim", "obs", "rea", "nwp"]
NAMES = ["Climatology", "Observation", "Reanalysis", "Decoder"]
FILL = {"clim": "#F0F0F0", "obs": "#DFECF6", "rea": "#DAF0E8", "nwp": "#FCEED3", "sum": "#FFFFFF"}
DARK = {"clim": "#5F5F5F", "obs": "#00527F", "rea": "#00694C", "nwp": "#9A6A00", "sum": INK}
BAR = {"clim": "#9E9E9E", "obs": S.C["gauge"], "rea": S.C["reanalysis"], "nwp": S.C["nwp"]}
CX = [4.2 + i * 35.5 for i in range(5)]                     # the five columns
CW = 33.4
FO, FR, FN = r"$f_{\mathrm{obs}}$", r"$f_{\mathrm{rea}}$", r"$f_{\mathrm{nwp}}$"
MU, YH = r"$\boldsymbol{\mu}$", r"$\hat{\mathbf{y}}$"


def txt(ax, x, y, s, size=T, ha="center", va="center", z=12, color=INK, **kw):
    """Text at its true size: the house wrapper of Axes.text caps sizes at 7 pt, below the caption size."""
    return S._ORIG["atext"](ax, x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=z, **kw)


def axmm(fig, x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.patch.set_alpha(0)
    a.tick_params(length=1.3, width=0.4, pad=0.8, labelsize=T)
    for s_ in ("left", "bottom"):
        a.spines[s_].set_linewidth(0.45)
    return a


def arrow(ax, p, q, lw=0.6, z=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5.0, lw=lw, color=INK, shrinkA=0, shrinkB=0,
                                 zorder=z))


def bold_count(v):
    return r"$\mathbf{" + f"{int(v):,}".replace(",", r"\,") + "}$"


def subcaption(ax, x, y, letter, name):
    txt(ax, x, y, f"({letter}) {name}", ha="center", va="top", fontfamily=S.SUBCAP_FAMILY)


def main():
    S.setup()
    plt.rcParams["image.composite_image"] = False            # each map stays its own image in the PDF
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
    mh, mw = 12.6, 12.6 * gasp                                # every rain map has this size
    mx = [c + 0.2 for c in CX]

    def rain_key(x, y, lo, ticks):
        """Colour key of the rain maps from `lo` to the top of the scale, with its unit below the bar."""
        u0 = float(cnorm(lo))
        vals = cnorm.inverse(np.linspace(u0, 1, 256))
        ax.imshow(np.asarray(vals)[:, None], extent=(x, x + 1.0, y, y + mh), origin="lower", cmap=F.CON, norm=cnorm,
                  aspect="auto", zorder=5, interpolation="bilinear")
        ax.add_patch(Rectangle((x, y), 1.0, mh, fc="none", ec="#5F5F5F", lw=0.35, zorder=6))
        for t in ticks:
            yy = y + (float(cnorm(t)) - u0) / (1 - u0) * mh
            ax.plot([x + 1.0, x + 1.35], [yy, yy], color=INK, lw=0.4, zorder=6)
            if t != 0:                                        # the unlabelled tick marks zero
                txt(ax, x + 1.55, yy, f"{t:d}".replace("-", "−"), ha="left", va="bottom" if t == lo else "center")
        txt(ax, x, y - 1.8, "mm", ha="left")

    # ------------------------------------------------------------ column heads, in fitting order
    hy, hh = H - 0.3, 4.6
    heads = [("clim", "A", "Climatology " + MU), ("obs", "B", "Observation term " + FO),
             ("rea", "C", "Reanalysis term " + FR), ("nwp", "D", "Forecast decoder " + FN),
             ("sum", "E", "Sum " + YH + " to streamflow")]
    for i, (key, num, name) in enumerate(heads):
        x = CX[i]
        ax.add_patch(FancyBboxPatch((x, hy - hh), CW, hh, boxstyle="round,pad=0,rounding_size=0.9", fc=FILL[key],
                                    ec=DARK[key], lw=0.8, zorder=3))
        ax.add_patch(Circle((x + 2.2, hy - hh / 2), 1.75, fc=DARK[key], ec="none", zorder=4))
        txt(ax, x + 2.2, hy - hh / 2 - 0.05, num, T, color="white", fontweight="bold")
        txt(ax, x + 4.6, hy - hh + 1.35, name, T_HEAD, ha="left", va="baseline")
        if i < 4:
            arrow(ax, (x + CW + 0.1, hy - hh / 2), (CX[i + 1] - 0.1, hy - hh / 2))

    # ------------------------------------------------------------ (a) what each term reads
    yta, ytop, ha = H - 7.7, H - 8.6, 12.6                    # title baseline, top and height of the charts
    y0a = ytop - ha
    yxa = y0a - 4.4                                           # the line of the x labels
    titles = [r"Calendar-day mean $\mathbf{x}$", r"Recent anomaly $\mathbf{x}$",
              r"850-hPa humidity $\mathbf{r}$, 1 June", r"Forecast model $\mathbf{g}$", r"Observed $\mathbf{y}$, 2–4 June"]
    for x, s_ in zip(CX, titles):
        txt(ax, x + 0.2, yta, s_, ha="left", va="baseline")
    px, pw = 7.0, CW - 7.4                                    # plot offset and width inside a column
    for i, xl in ((0, "Calendar month"), (1, "Days before start"), (3, "Lead (days)")):
        txt(ax, CX[i] + 1.5, y0a + ha / 2, "Rain (mm/d)", rotation=90)
        txt(ax, CX[i] + px + pw / 2, yxa, xl)

    a1 = axmm(fig, CX[0] + px, y0a, pw, ha)                   # climatology: the annual cycle
    a1.plot(np.arange(365), L["doy_clim"], color=DARK["clim"], lw=1.2)
    a1.axvspan(152, 155, color=S.C["gauge"], lw=0)
    top = float(L["doy_clim"].max()) * 1.3
    txt(a1, 163, top * 0.9, "2–4 June", ha="left")
    a1.set_xlim(0, 364)
    a1.set_ylim(0, top)
    a1.set_yticks([0, 4, 8])
    a1.set_xticks([0, 181, 273])
    a1.set_xticklabels(["Jan", "Jul", "Oct"])
    a1.get_xticklabels()[0].set_ha("left")                    # clear of the 0 of the rain axis

    a2 = axmm(fig, CX[1] + px, y0a, pw, ha)                   # observation term: recent days and long means
    a2.bar(np.arange(14), L["phi_daily"], width=0.78, color=BAR["obs"], lw=0)
    xm = 15.4 + np.arange(4) * 3.2
    a2.bar(xm, L["phi_means"], width=2.2, color="#74A9CF", lw=0)
    a2.axhline(0, color=INK, lw=0.45)
    a2.set_xlim(-0.8, xm[-1] + 1.3)
    a2.set_ylim(-6, 29)
    a2.set_yticks([0, 10, 20])
    a2.set_xticks([0, 7, 13, xm.mean()])
    a2.set_xticklabels(["−14", "−7", "−1", "30–400"])
    a2.spines["bottom"].set_visible(False)

    rlat, rlon = Z["rea_lat"].astype(float), Z["rea_lon"].astype(float)     # reanalysis term: the analysed state
    rext = [rlon.min() - 0.75, rlon.max() + 0.75, rlat.min() - 0.75, rlat.max() + 0.75]
    rh = ha
    rw = rh * (rext[1] - rext[0]) * np.cos(np.radians(rlat.mean())) / (rext[3] - rext[2])
    rx, ry = CX[2] + 0.2, y0a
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
    txt(ax, cbx, ry - 1.8, "SD", ha="left")
    arrow(ax, (rx, yxa), (rx + 10 / qscale, yxa), lw=0.5)
    txt(ax, rx + 10 / qscale + 0.7, yxa, "10 m/s wind", ha="left")

    a4 = axmm(fig, CX[3] + px, y0a, pw, ha)                   # decoder: the model run against the slower terms
    leads = np.arange(1, 8)
    slower = (mu + sd * (clim + terms[0] + terms[1] + terms[2]))[:, m].mean(1)
    a4.bar(leads, L["gefs_lead"][:7], width=0.66, color=BAR["nwp"], lw=0, label="Model")
    a4.plot(leads, slower, color=INK, lw=1.0, marker="o", ms=2.2, label="Slower terms")
    a4.set_xlim(0.4, 7.6)
    a4.set_ylim(0, 58)
    a4.set_yticks([0, 25, 50])
    a4.set_xticks(leads)
    a4.tick_params(axis="x", pad=0.6)
    a4.legend(loc="upper right", fontsize=T, frameon=False, handlelength=1.0, handletextpad=0.35, labelspacing=0.15,
              borderaxespad=0.0, borderpad=0.0, markerfirst=False)

    F.img(ax, mx[4], y0a, mw, mh, clip(y3), F.CON, norm=cnorm, frame=DARK["clim"], lw=0.5)     # the observed target
    rain_key(mx[4] + mw + 0.8, y0a, 0, (0, 10, 100))
    txt(ax, mx[4] + mw / 2, yxa, rf"Grid mean $\mathbf{{{gm(y3):.0f}}}$ mm")
    capa = y0a - 5.9
    subcaption(ax, W / 2, capa, "a", "Modality inputs")

    # ------------------------------------------------------------ (b) the record of each term
    yl1, pitch, unit = capa - 3.3, 3.15, 2.9                    # top of the lanes; lane pitch; bar height of 365 starts/yr
    ybase = yl1 - 4 * pitch - 0.05
    yxb = ybase - 4.4
    capb = ybase - 5.9
    bx0, bx1 = 20.0, 60.0
    yr = lambda t: bx0 + (t - 1961) / (2000 - 1961) * (bx1 - bx0)        # noqa: E731
    s0, s1 = float(L["span"][0]), float(L["span"][1])
    blocks = L["rea_blocks"]
    n = L["counts"]
    t_first, t_last = float(blocks[0, 0]), float(blocks[-1, 1])
    ratio = float(n[2]) / float(n[3])
    lanes = [("clim", 365, s0, s1, bold_count(n[0])),
             ("obs", 73, t_first, 1999.33, bold_count(n[1])),
             ("rea", 365, t_first, t_last, bold_count(n[2]) + rf"  ${ratio:.1f}\times$ shared"),
             ("nwp", n[3] / (1999.46 - 1984.93), 1984.93, 1999.46, bold_count(n[3]) + "  shared by all")]
    for j, (key, rate, a_, b_, lab) in enumerate(lanes):
        yc = yl1 - pitch * (j + 0.5)
        hb = unit * rate / 365
        txt(ax, bx0 - 0.8, yc, NAMES[j], ha="right")
        ax.add_patch(Rectangle((yr(a_), yc - hb / 2), yr(b_) - yr(a_), hb, fc=BAR[key], ec="none", zorder=4))
        txt(ax, yr(2000) + 0.8, yc, lab, ha="left")
    ax.plot([bx0, bx1], [ybase, ybase], color=INK, lw=0.45, zorder=6)
    for t, lab in ((1961, "1961"), (1985, "1985"), (1999.5, "1999")):
        ax.plot([yr(t)] * 2, [ybase, ybase - 0.5], color=INK, lw=0.4, zorder=6)
        txt(ax, yr(t), ybase - 0.75, lab, va="top")
    ax.add_patch(Rectangle((yr(1984.93), ybase), yr(1999.46) - yr(1984.93), yl1 + 0.12 - ybase, fc="#FFF4D9",
                           ec=DARK["nwp"], lw=0.8, zorder=3))           # the starts that all sources share
    txt(ax, 1.7, (yl1 + ybase) / 2, "Term", rotation=90)
    txt(ax, (bx0 + bx1) / 2, yxb, "Year (bar height = starts/year)")
    subcaption(ax, (bx0 + bx1) / 2, capb, "b", "Fit starts")

    # ------------------------------------------------------------ (c) the error each term removes at each lead
    x5 = 102.0
    w5 = W - 0.5 - x5
    a5 = axmm(fig, x5, ybase, w5, yl1 - ybase)
    k = np.arange(1, 16)
    g = L["gain"]
    up, dn = np.zeros(15), np.zeros(15)                       # gains stack upward, the few small losses downward
    hnd = []
    for key, jg, nm in (("obs", 0, "Observation"), ("rea", 1, "Reanalysis"), ("nwp", 2, "Decoder")):   # in fitting order
        v = g[jg]
        hnd.append(a5.bar(k, v, width=0.76, bottom=np.where(v >= 0, up, dn), color=BAR[key], lw=0, label=nm))
        up += np.maximum(v, 0)
        dn += np.minimum(v, 0)
    a5.axhline(0, color=INK, lw=0.45)
    a5.plot([7.5, 7.5], [0, 0.44], color="#6F6F6F", lw=0.5, ls=(0, (2.0, 1.4)))
    a5.set_xlim(0.4, 15.6)
    a5.set_ylim(-0.02, 0.62)
    a5.set_yticks([0, 0.3, 0.6])
    a5.set_yticklabels(["0", "0.3", "0.6"])
    a5.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    a5.spines["bottom"].set_visible(False)
    txt(a5, 7.72, 0.29, "Reanalysis stops at day 7", ha="left")
    a5.legend(handles=hnd, loc="upper right", ncol=3, fontsize=T, frameon=False, handlelength=0.9, handleheight=0.9,
              handletextpad=0.35, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    txt(ax, 93.6, (yl1 + ybase) / 2, "MSE\nreduction", rotation=90, linespacing=1.3)
    txt(ax, x5 + w5 / 2, yxb, "Lead (days), validation period")
    subcaption(ax, x5 + w5 / 2, capb, "c", "Rain error removed")

    # ------------------------------------------------------------ (d) the error shrinks, and the terms sum to the forecast
    ya = capb - 5.9 - mh                                        # top row of maps
    yb_ = ya - 3.4 - mh                                       # bottom row of maps
    txt(ax, 1.7, ya + mh / 2, "Added (mm)", rotation=90)
    txt(ax, 1.7, yb_ + mh / 2, "Error (mm)", rotation=90)
    r0 = rmse(left[0])
    bar_x, bar_full = 8.4, 5.6
    for i, key in enumerate(KEYS):
        F.img(ax, mx[i], ya, mw, mh, clip(add[i]), F.CON, norm=cnorm, frame=DARK[key], lw=0.8)
        sign = "" if i == 0 else "+"
        txt(ax, mx[i], ya + mh + 1.1, NAMES[i], ha="left", va="baseline")
        txt(ax, mx[i] + mw, ya + mh + 1.1, f"{sign}{gm(add[i]):.0f}", ha="right", va="baseline", fontweight="bold")
        F.img(ax, mx[i], yb_, mw, mh, clip(left[i]), F.CON, norm=cnorm, frame=DARK["clim"], lw=0.45)
        e_ = rmse(left[i])                                    # the error left: a bar that shrinks, and its RMSE
        yrow = yb_ + mh + 1.7
        txt(ax, mx[i], yrow, "RMSE", ha="left")
        ax.add_patch(Rectangle((mx[i] + bar_x, yrow - 0.55), bar_full * e_ / r0, 1.1, fc="#2F2F2F", ec="none", zorder=7))
        txt(ax, mx[i] + bar_x + bar_full + 0.6, yrow, f"{e_:.0f}", ha="left", fontweight="bold")
        xv = mx[i] + mw - 1.2
        arrow(ax, (xv, ya - 0.05), (xv, yb_ + mh + 0.1))
        if i < 3:                                             # the next term is fitted to this error
            xg = mx[i] + mw + (mx[i + 1] - mx[i] - mw) / 2
            ym = yb_ + mh * 0.5
            ytop_ = ya + mh * 0.28
            ax.plot([mx[i] + mw + 0.05, xg, xg], [ym, ym, ytop_], color=INK, lw=0.6, zorder=9, solid_joinstyle="miter")
            arrow(ax, (xg, ytop_), (mx[i + 1] - 0.1, ytop_))
            txt(ax, xg, ya + mh * 0.72, "+", 11.0, fontweight="bold")
    txt(ax, mx[3] + mw + (mx[4] - mx[3] - mw) / 2, ya + mh / 2, "=", 11.0, fontweight="bold")
    F.img(ax, mx[4], ya, mw, mh, clip(fc3), F.CON, norm=cnorm, frame=INK, lw=0.9)         # the forecast
    txt(ax, mx[4], ya + mh + 1.1, "Forecast", ha="left", va="baseline")
    txt(ax, mx[4] + mw, ya + mh + 1.1, f"{gm(fc3):.0f}", ha="right", va="baseline", fontweight="bold")
    rain_key(mx[4] + mw + 0.8, ya, -210, (-100, -10, 0, 10, 100))

    x6 = CX[4] + 12.4                                         # the sum against the observation
    w6 = W - 0.7 - x6
    a6 = axmm(fig, x6, yb_ + 5.6, w6, mh - 5.6)
    start = 0.0
    for i, key in enumerate(KEYS):
        v = gm(add[i])
        a6.barh(1, v, left=start, height=0.62, color=BAR[key], lw=0)
        start += v
    a6.barh(0, gm(y3), height=0.62, color="#2F2F2F", lw=0)
    txt(a6, start + 2.0, 1, f"{gm(fc3):.0f}", ha="left", fontweight="bold")
    txt(a6, gm(y3) + 2.0, 0, f"{gm(y3):.0f}", ha="left", fontweight="bold")
    a6.set_xlim(0, 140)
    a6.set_ylim(-0.55, 1.55)
    a6.set_yticks([0, 1])
    a6.set_yticklabels(["Observed", "Forecast"], fontsize=T)
    a6.set_xticks([0, 50, 100])
    a6.tick_params(axis="x", pad=1.2)
    txt(ax, CX[4] + CW / 2, yb_ + 1.0, "Mean rain, 2–4 June (mm)")
    txt(ax, x6 - 13.6, yb_ + 5.6 + (mh - 5.6) / 2, "Source", rotation=90)
    subcaption(ax, W / 2, yb_ - 0.7, "d", "Residual stacking")
    for ln in ax.lines:                                       # coastlines clipped to their maps do not widen the figure
        if ln.get_clip_path() is not None:
            ln.set_in_layout(False)
    print("sum of terms %.2f, forecast %.2f, observed %.2f; rmse %s; reanalysis/shared starts %.2f" % (
        sum(gm(a_) for a_ in add), gm(fc3), gm(y3), [round(rmse(x), 1) for x in left], ratio))
    S.save(fig, "fig_system_v6")


if __name__ == "__main__":
    main()
