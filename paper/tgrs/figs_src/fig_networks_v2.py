"""Learned components (compact copy of fig_networks.py for the 10-page version, panel c 8 mm lower) drawn to the Nature standard (Hydro Skills, author review H-1): tensors as solids
whose height follows the grid rows, whose thickness follows log(channels), and whose depth follows the grid columns;
dense layers as neuron columns; the recurrent network unrolled in time; real data at the inputs and outputs.

a  Reanalysis term. The seven reanalysis fields and the last gauge day of one validation start (Upper Huaihe sample,
   figs_data/P1_samples_huaiup.npz) pass two convolutional branches; a dense layer returns the residual of leads 1-7
   for every cell. Layer sizes from the reanalysis-term code: 7x21x33 -> conv 64 -> conv/2 64 -> conv/2 128 -> 6912;
   3x12x24 -> conv 32 -> conv/2 32 -> 2304; concatenation with the season (9218) -> dense 256 -> dense 7*3*|N|.
b  Cell-shared forecast decoder (build_gefs_cell_expert.py): input groups of the decoder input u, two dense layers
   of 192 units, three outputs; one set of weights for every cell and lead.
c  Streamflow network: encoder LSTM over the past year, decoder LSTM over 64 lead days started from the encoder
   state. Real data: Baihe observed log flow and basin precipitation (dataset/grid_cache_finetune/X_dyn.dat with the
   Baihe basin weights) around one test start, and the forecast driven by LSRF forcing
   (exp_record/test4/FLOW_test_baihe_pred.npz)."""
import os

import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import nature_style as N
import style as S

W, H = S.COL2 / S.MM, 88.0          # drawing coordinates in millimetres (top at the layer labels)
Y0 = 3.0                            # the canvas starts at y = 3 mm, below the caption of panel c
GREEN, GREEN_L, GREEN_E = S.C["reanalysis"], "#D3EEE4", "#00694C"
BLUE, BLUE_L, BLUE_E = S.C["gauge"], "#D4E6F3", "#00527F"
ORANGE, ORANGE_L, ORANGE_E = S.C["nwp"], "#FBE9C6", "#9A6A00"
BROWN, BROWN_L = S.C["terrain"], "#E7E0D8"
GREY_L, GREY_M = "#EEEEEE", "#5F5F5F"          # fill and its dark shade (borders)
LAB = N.SMALL


def txt(ax, x, y, s, size=N.SMALL, ha="center", va="center", color=N.INK, zorder=9, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=zorder, **kw)


def letter(ax, x, y, ch, title):
    txt(ax, x, y, ch, N.LABEL, ha="left", va="baseline", fontweight="bold")
    txt(ax, x + 3.6, y, title, N.TITLE, ha="left", va="baseline")


def bar(ax, x, y, w, h, fc, ec, lw=0.5, z=4):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))


def fan(ax, xs0, ys0, xs1, ys1, color="#C4C4C4", lw=0.18, z=1):
    for a in zip(xs0, ys0):
        for b in zip(xs1, ys1):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, zorder=z, solid_capstyle="round")


def column(ax, x, yc, n_show, gap, r, ec, fc="white"):
    pts = N.neurons(ax, x, yc, n_show, gap, r, fc=fc, ec=ec, lw=0.5)
    return [p[0] for p in pts], [p[1] for p in pts]


def coast_in_rect(ax, ext, rect, lw=0.3, color="#3D3D3D", z=6):
    """Natural Earth coastline of a lon-lat extent drawn into a thumbnail rectangle of the canvas."""
    x0, y0, w, h = rect
    clip = Rectangle((x0, y0), w, h, transform=ax.transData)
    for rec in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).records():
        b = rec.geometry.bounds
        if b[2] < ext[0] or b[0] > ext[1] or b[3] < ext[2] or b[1] > ext[3]:
            continue
        geoms = getattr(rec.geometry, "geoms", [rec.geometry])
        for g in geoms:
            lo, la = np.asarray(g.xy[0]), np.asarray(g.xy[1])
            xs = x0 + (lo - ext[0]) / (ext[1] - ext[0]) * w
            ys = y0 + (la - ext[2]) / (ext[3] - ext[2]) * h
            ln, = ax.plot(xs, ys, color=color, lw=lw, zorder=z)
            ln.set_clip_path(clip)


def flow_data():
    z = np.load(os.path.join(S.TEST4, "FLOW_test_baihe_pred.npz"))
    t0, yl, fc = z["t0"].astype(int), z["y_log"], z["log_gefs"]
    obs = {}
    for i in range(len(t0)):
        for j in range(yl.shape[1]):
            obs.setdefault(int(t0[i] + j), float(yl[i, j]))
    best, bi = -np.inf, None
    for i in range(len(t0)):
        jm = int(np.argmax(yl[i]))
        cover = np.mean([(int(t0[i]) - d) in obs for d in range(1, 366)])
        if 6 <= jm <= 22 and cover > 0.97 and yl[i, jm] > best:
            best, bi = yl[i, jm], i
    s = int(t0[bi])
    hist = np.array([obs.get(s - d, np.nan) for d in range(365, 0, -1)])
    x = np.memmap(os.path.join(S.ROOT, "dataset", "grid_cache_finetune", "X_dyn.dat"), dtype=np.float32, mode="r",
                  shape=(20088, 3, 12, 24))
    w = np.load(os.path.join(S.DATA, "basin_baihe_weights.npz"))["w"].astype(float)
    p = np.array([np.nansum(np.asarray(x[t, 0]) * w) / w.sum() for t in range(s - 365, s + 64)])
    return hist, yl[bi], fc[bi], p[:365], p[365:]


def spark(ax, x0, y0, w, h, v, color, lw=0.6, fill=None, z=4, vmin=None, vmax=None):
    v = np.asarray(v, float)
    vmin = np.nanmin(v) if vmin is None else vmin
    vmax = np.nanmax(v) if vmax is None else vmax
    xs = x0 + np.linspace(0, w, len(v))
    ys = y0 + (v - vmin) / (vmax - vmin + 1e-9) * h
    if fill:
        ax.fill_between(xs, y0, ys, color=fill, lw=0, zorder=z - 0.5)
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_joinstyle="round")


def rain_bars(ax, x0, y0, w, h, v, color, z=4):
    v = np.clip(np.asarray(v, float), 0, None)
    vm = np.nanpercentile(v, 99.5) + 1e-9
    xs = x0 + np.linspace(0, w, len(v), endpoint=False)
    dx = w / len(v)
    for xx, vv in zip(xs, v):
        if vv > 0:
            ax.add_patch(Rectangle((xx, y0), dx * 0.85, min(vv / vm, 1) * h, facecolor=color, edgecolor="none", zorder=z))


def lstm_cell(ax, x, y, w=8.4, h=6.6, fc=GREY_L, ec=GREY_M):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", facecolor=fc, edgecolor=ec,
                                linewidth=0.6, zorder=4))
    txt(ax, x + w / 2, y + h / 2, "LSTM", N.SMALL)


def chain(ax, xs, cy, w=8.4, h=6.6):
    for i, x in enumerate(xs):
        lstm_cell(ax, x, cy, w, h)
        if i == len(xs) - 1:
            break
        if i == 1:
            mid = (x + w + xs[i + 1]) / 2
            txt(ax, mid, cy + h / 2, "···", N.TEXT, color=N.INK)
            N.arrow(ax, (x + w + 0.2, cy + h / 2), (mid - 2.4, cy + h / 2), lw=0.6, head=3.2)
            N.arrow(ax, (mid + 2.4, cy + h / 2), (xs[i + 1] - 0.2, cy + h / 2), lw=0.6, head=3.2)
        else:
            N.arrow(ax, (x + w + 0.2, cy + h / 2), (xs[i + 1] - 0.2, cy + h / 2), lw=0.6, head=3.2)


def main():
    S.setup()
    fig = plt.figure(figsize=(W * S.MM, (H - Y0) * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(Y0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    sm = np.load(os.path.join(S.DATA, "P1_samples_huaiup.npz"))

    # ------------------------------------------------------------------------------------------------ a
    S.subcap_text(ax, 48.5, 45.4, "a", "Reanalysis term")
    ym, yl = 75.5, 57.0
    rb = sm["rea_box"].astype(float)
    order = (0, 1, 2, 4, 5, 6, 3)                       # specific humidity at 850 hPa in front
    flds = [np.where(np.isfinite(rb[i]), rb[i], 0.0) for i in order]
    lims = [(-np.nanpercentile(np.abs(f), 98), np.nanpercentile(np.abs(f), 98)) for f in flds]
    sx, sy, sw, sh = 2.5, ym - 4.6, 11.5, 8.7
    N.stack(ax, sx, sy, sw, sh, flds, [plt.get_cmap("BrBG")] * 7, step=(0.72, 0.72), vlims=lims, lw=0.35)
    rlat, rlon = sm["rea_lat"], sm["rea_lon"]
    coast_in_rect(ax, (rlon.min() - 0.75, rlon.max() + 0.75, rlat.min() - 0.75, rlat.max() + 0.75), (sx, sy, sw, sh))
    txt(ax, sx + 7.9, sy - 2.2, r"$\mathbf{r}$, day $t_0{-}1$", N.SMALL)
    txt(ax, sx + 7.9, sy - 4.7, "7 × 21 × 33", LAB, color=N.INK)
    m = sm["mask"].astype(bool)
    gl = [np.where(m, sm["gauge_last"][i], np.nan) for i in range(3)]
    gl = [np.where(np.isfinite(f), f, np.nanmin(f)) for f in gl]
    N.stack(ax, 3.2, yl - 3.1, 10.4, 6.2, gl, [N.sequential(BLUE)] * 3, step=(0.72, 0.72), lw=0.35)
    txt(ax, 9.4, yl - 5.4, r"$\mathbf{x}$, day $t_0{-}1$", N.SMALL)
    txt(ax, 9.4, yl - 7.9, "3 × 12 × 24", LAB, color=N.INK)
    # convolutional solids: (x, rows height, thickness, column depth, operation, tensor size)
    main_b = [(22.5, 11.0, 2.6, 6.0, "Conv 3×3", "64 × 21 × 33"), (36.0, 5.8, 2.6, 3.2, "Conv 3×3, /2", "64 × 11 × 17"),
              (48.5, 3.1, 3.3, 1.8, "Conv 3×3, /2", "128 × 6 × 9")]
    loc_b = [(22.5, 6.3, 1.9, 4.4, "Conv 3×3", "32 × 12 × 24"), (36.0, 3.2, 1.9, 2.2, "Conv 3×3, /2", "32 × 6 × 12")]
    for branch, yy, fc, ec, x_in in ((main_b, ym, GREEN_L, GREEN_E, 19.0), (loc_b, yl, BLUE_L, BLUE_E, 14.6)):
        prev = (x_in, yy)
        h0 = branch[0][1]
        for x, h, t, d, top, bot in branch:
            N.arrow(ax, prev, (x - 0.4, yy), lw=0.6, head=3.4)
            N.cuboid(ax, x, yy - h / 2, t, h, d, fc, ec=ec, lw=0.45)
            ox, oy = d * np.cos(np.radians(35)), d * np.sin(np.radians(35))
            cxm = x + (t + ox) / 2
            txt(ax, cxm, yy + h0 / 2 + branch[0][3] * np.sin(np.radians(35)) + 1.6, top, LAB, color=N.INK)
            txt(ax, cxm, yy - h0 / 2 - 1.6, bot, LAB, color=N.INK)
            prev = (x + t + 0.3, yy)
        N.arrow(ax, prev, (57.6, yy), lw=0.6, head=3.4)
    bar(ax, 58.0, ym - 7.0, 1.3, 14.0, GREEN_L, GREEN_E)
    txt(ax, 58.65, ym + 8.4, "6912", LAB, color=N.INK)
    bar(ax, 58.0, yl - 4.0, 1.3, 8.0, BLUE_L, BLUE_E)
    txt(ax, 58.65, yl - 5.6, "2304", LAB, color=N.INK)
    bar(ax, 58.0, 47.8, 1.3, 1.3, GREY_L, GREY_M)
    bar(ax, 58.0, 46.5, 1.3, 1.3, GREY_L, GREY_M)
    txt(ax, 56.8, 47.8, r"season $\mathbf{q}$, 2", LAB, ha="right", color=N.INK)
    # concatenation and dense layers
    cx, c0, c1 = 64.4, 56.5, 77.0
    bar(ax, cx, c1 - 12.8, 1.6, 12.8, GREEN_L, GREEN_E)
    bar(ax, cx, c1 - 12.8 - 6.3, 1.6, 6.3, BLUE_L, BLUE_E)
    bar(ax, cx, c0, 1.4 + 0.2, 1.4, GREY_L, GREY_M)
    N.elbow(ax, [(59.3, ym), (61.8, ym), (61.8, c1 - 6.4), (cx - 0.1, c1 - 6.4)], lw=0.5, head=3.0)
    N.elbow(ax, [(59.3, yl), (61.8, yl), (61.8, c1 - 15.9), (cx - 0.1, c1 - 15.9)], lw=0.5, head=3.0)
    N.elbow(ax, [(59.3, 47.8), (62.9, 47.8), (62.9, c0 + 0.7), (cx - 0.1, c0 + 0.7)], lw=0.5, head=3.0)
    txt(ax, cx + 0.8, c1 + 1.4, "9218", LAB, color=N.INK)
    yc = 67.0
    h1x, h1y = column(ax, 71.2, yc, 7, 2.35, 0.85, GREEN_E)
    h2x, h2y = column(ax, 78.2, yc, 7, 2.35, 0.85, GREEN_E, fc=GREEN_L)
    fan(ax, [cx + 1.6] * 5, np.linspace(c0 + 1, c1 - 1, 5), h1x, h1y)
    fan(ax, h1x, h1y, h2x, h2y)
    txt(ax, 71.2, yc - 10.7, "Dense\n256", LAB, color=N.INK, linespacing=1.0)
    txt(ax, 78.2, yc - 10.7, "Dense\n" + r"$7{\cdot}3{\cdot}|\mathcal{N}|$", LAB, color=N.INK, linespacing=1.0)
    for k in range(7):
        x0, y0 = 84.0 + (6 - k) * 0.72, yc - 3.2 + (6 - k) * 0.72
        ax.add_patch(Rectangle((x0, y0), 9.4, 5.6, facecolor=GREEN_L, edgecolor=GREEN_E, linewidth=0.4, zorder=4 + k * 0.1))
    for i in range(1, 24, 2):
        ax.plot([84.0 + i * 9.4 / 24] * 2, [yc - 3.2, yc + 2.4], color="white", lw=0.25, zorder=5)
    for i in range(1, 12, 2):
        ax.plot([84.0, 93.4], [yc - 3.2 + i * 5.6 / 12] * 2, color="white", lw=0.25, zorder=5)
    N.arrow(ax, (79.5, yc), (83.7, yc), lw=0.6, head=3.4)
    txt(ax, 91.0, yc - 6.2, r"$f_{\mathrm{rea}}$", N.TEXT)
    txt(ax, 91.0, yc - 8.8, "leads 1–7, P, T, W", LAB, color=N.INK)

    # ------------------------------------------------------------------------------------------------ b
    S.subcap_text(ax, 141.0, 45.4, "b", "Cell-shared forecast decoder")
    groups = [("Forecast model $\\mathbf{g}$, leads $k{-}1$ to $k{+}1$", 36, ORANGE_L, ORANGE_E),
              ("Slower terms $\\mathbf{b}$", 3, "#E3E3E3", N.INK2), ("Recent gauge days $\\mathbf{o}$", 6, BLUE_L, BLUE_E),
              ("Lead embedding $\\boldsymbol{\\varepsilon}_k$", 16, GREY_L, GREY_M), ("Season $\\mathbf{q}$", 2, GREY_L, GREY_M),
              ("Terrain embedding $\\boldsymbol{\\psi}(\\mathbf{s}_n)$", 16, BROWN_L, BROWN)]
    bx, btop, scale = 134.0, 82.0, 0.36
    heights = [max(1.3, d * scale) for _, d, _, _ in groups]
    ys_lab = np.linspace(80.2, 53.6, len(groups))
    y = btop
    seg_mid = []
    for (lab, d, fc, ec), hh, yt in zip(groups, heights, ys_lab):
        bar(ax, bx, y - hh, 2.2, hh, fc, ec, lw=0.45)
        seg_mid.append(y - hh / 2)
        txt(ax, bx - 6.2, yt, lab, N.SMALL, ha="right")
        txt(ax, bx - 1.4, yt, f"{d}", LAB, ha="right", color=N.INK)
        ax.plot([bx - 1.2, bx - 0.1], [yt, y - hh / 2], color=N.INK3, lw=0.35, zorder=3)
        y -= hh
    txt(ax, bx + 1.1, btop + 1.8, r"$\mathbf{u}$", N.TEXT)
    a1x, a1y = column(ax, 147.5, 67.0, 9, 2.6, 0.95, ORANGE_E)
    a2x, a2y = column(ax, 159.0, 67.0, 9, 2.6, 0.95, ORANGE_E)
    ox_, oy_ = column(ax, 170.0, 67.0, 3, 3.4, 0.95, ORANGE_E, fc=ORANGE_L)
    fan(ax, [bx + 2.2] * len(seg_mid), seg_mid, a1x, a1y)
    fan(ax, a1x, a1y, a2x, a2y)
    fan(ax, a2x, a2y, ox_, oy_)
    for (xx, yy), s in zip(sorted(zip(ox_, oy_), key=lambda p: -p[1]), ("P", "T", "W")):
        txt(ax, xx + 2.0, yy, s, N.SMALL, ha="left")
    txt(ax, 170.0, 75.0, "Dense 3", LAB, color=N.INK)
    txt(ax, 171.0, 58.4, r"$f_{\mathrm{nwp}}$", N.TEXT)
    txt(ax, 147.5, 52.4, "Dense 192", LAB, color=N.INK)
    txt(ax, 159.0, 52.4, "Dense 192", LAB, color=N.INK)
    txt(ax, 153.3, 48.3, "One set of weights for every cell $n$ and lead $k$", N.SMALL, color=N.INK)

    # ------------------------------------------------------------------------------------------------ c
    S.subcap_text(ax, W / 2, 6.9, "c", "Streamflow network")
    hist, yobs, yfc, p_hist, p_fut = flow_data()
    cy, cw = 21.8, 8.4
    enc = [25.0, 37.0, 57.0, 69.0]
    dec = [99.0, 111.0, 131.0, 143.0]
    chain(ax, enc, cy)
    chain(ax, dec, cy)
    txt(ax, 23.4, cy + 3.3, "Encoder\nLSTM, 128", N.SMALL, ha="right", linespacing=1.05)
    txt(ax, 153.2, cy + 3.3, "Decoder\nLSTM, 128", N.SMALL, ha="left", linespacing=1.05)
    N.arrow(ax, (enc[-1] + cw + 0.2, cy + 3.3), (dec[0] - 0.2, cy + 3.3), lw=0.7, head=3.4)
    txt(ax, (enc[-1] + cw + dec[0]) / 2, cy + 5.1, r"state $(h, c)$", N.SMALL)
    # encoder inputs: past-year log flow and basin precipitation
    sx0, sw, sy0 = enc[0], enc[-1] + cw - enc[0], 11.2
    rain_bars(ax, sx0, sy0, sw, 3.2, p_hist, BLUE)
    spark(ax, sx0, sy0 + 3.6, sw, 4.6, hist, N.INK, lw=0.55, fill="#E0E0E0")
    for x in enc:
        N.arrow(ax, (x + cw / 2, sy0 + 8.6), (x + cw / 2, cy - 0.2), lw=0.45, head=2.8, color=N.INK3)
    txt(ax, sx0 - 1.4, sy0 + 5.9, "log flow", LAB, ha="right", color=N.INK)
    txt(ax, sx0 - 1.4, sy0 + 1.6, "basin rain", LAB, ha="right", color=N.INK)
    txt(ax, sx0, sy0 - 1.8, "day −365", LAB, ha="left", color=N.INK)
    txt(ax, sx0 + sw, sy0 - 1.8, "day −1", LAB, ha="right", color=N.INK)
    # decoder inputs: basin forcing of the 64 lead days
    fx0, fw = dec[0], dec[-1] + cw - dec[0]
    rain_bars(ax, fx0, sy0, fw, 3.2, p_fut, BLUE)
    for x in dec:
        N.arrow(ax, (x + cw / 2, sy0 + 3.8), (x + cw / 2, cy - 0.2), lw=0.45, head=2.8, color=N.INK3)
    txt(ax, fx0, sy0 - 1.8, "lead 1", LAB, ha="left", color=N.INK)
    txt(ax, fx0 + fw, sy0 - 1.8, "lead 64", LAB, ha="right", color=N.INK)
    txt(ax, fx0 + fw / 2, sy0 - 1.8, r"basin forcing $\mathbf{F}$", LAB, color=N.INK)
    # decoder outputs: forecast hydrograph
    hy0, hh = 31.4, 6.9
    vmin = float(np.nanmin(np.r_[yobs, yfc]))
    vmax = float(np.nanmax(np.r_[yobs, yfc]))
    spark(ax, fx0, hy0, fw, hh, yobs, "#8C8C8C", lw=0.5, fill="#E6E6E6", vmin=vmin, vmax=vmax)
    spark(ax, fx0, hy0, fw, hh, yfc, N.INK, lw=0.9, vmin=vmin, vmax=vmax)
    for x in dec:
        N.arrow(ax, (x + cw / 2, cy + 6.8), (x + cw / 2, hy0 - 0.4), lw=0.45, head=2.8, color=N.INK3)
    lx = fx0 + fw + 1.6
    ax.plot([lx, lx + 2.4], [hy0 + hh - 1.2] * 2, color=N.INK, lw=0.9)
    txt(ax, lx + 3.2, hy0 + hh - 1.2, r"forecast $\log\hat{q}$, LSRF forcing", N.SMALL, ha="left")
    ax.add_patch(Rectangle((lx, hy0 + 2.4), 2.4, 1.4, facecolor="#E6E6E6", edgecolor="#8C8C8C", linewidth=0.4))
    txt(ax, lx + 3.2, hy0 + 3.1, r"observed $\log q$", N.SMALL, ha="left")
    txt(ax, lx, hy0 + 0.2, r"Dense 1, plus the last $\log q$", LAB, ha="left", color=N.INK)
    txt(ax, lx, 14.2, "Trained with observed forcing,\nrun with forecast forcing", LAB, ha="left", color=N.INK,
        linespacing=1.1)
    S.save(fig, "fig_networks_v2")


if __name__ == "__main__":
    main()
