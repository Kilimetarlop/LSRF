"""Fig. 2, lead-stacked residual fusion drawn to the Nature standard (Hydro Skills, author review H-1).

Left: one real field per modality (Upper Huaihe sample start, figs_data/P1_samples_huaiup.npz). Centre: the four layers of the stack in fitting order, each with its module
glyph, its lead range, and its real contribution to the three-day precipitation of the Upper Huaihe validation case of
2000-06-02 (figs_data/interp/D_huaiup.npz, as in Fig. 7). Right: the exact sum, the forecast, the share of each
term in the grid-mean three-day total, and the streamflow network with a Baihe forecast of the test period."""
import os

import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import nature_style as N
import style as S

W, H = S.COL2 / S.MM, 84.0
LAB = N.SMALL
TOT = LinearSegmentedColormap.from_list("tot", ["#FFFFFF", "#C6DBEF", "#4A90C8", S.C["gauge"], "#08306B"])
CON = plt.get_cmap("BrBG")
TERM_COL = {"clim": "#9E9E9E", "obs": S.C["gauge"], "rea": S.C["reanalysis"], "nwp": S.C["nwp"]}
TERM_FILL = {"clim": "#BDBDBD", "obs": S.C["gauge"], "rea": S.C["reanalysis"], "nwp": S.C["nwp"]}
TERM_L = {"clim": "#F2F2F2", "obs": "#DFECF6", "rea": "#DAF0E8", "nwp": "#FCEED3"}


def txt(ax, x, y, s, size=N.SMALL, ha="center", va="center", color=N.INK, zorder=9, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=zorder, **kw)


def img(ax, x, y, w, h, a, cmap, vmin=None, vmax=None, norm=None, frame=N.INK, lw=0.45, ls="-", z=4):
    ax.imshow(a, extent=(x, x + w, y, y + h), origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, norm=norm,
              interpolation="nearest", aspect="auto", zorder=z)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=frame, linewidth=lw, linestyle=ls, zorder=z + 0.2))


def coast_in_rect(ax, ext, rect, lw=0.28, color="#3D3D3D", z=5):
    x0, y0, w, h = rect
    clip = Rectangle((x0, y0), w, h, transform=ax.transData)
    for rec in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).records():
        b = rec.geometry.bounds
        if b[2] < ext[0] or b[0] > ext[1] or b[3] < ext[2] or b[1] > ext[3]:
            continue
        for g in getattr(rec.geometry, "geoms", [rec.geometry]):
            lo, la = np.asarray(g.xy[0]), np.asarray(g.xy[1])
            ln, = ax.plot(x0 + (lo - ext[0]) / (ext[1] - ext[0]) * w, y0 + (la - ext[2]) / (ext[3] - ext[2]) * h,
                          color=color, lw=lw, zorder=z)
            ln.set_clip_path(clip)


def crop(a, lat, lon, ext):
    r = (lat >= ext[2]) & (lat <= ext[3])
    c = (lon >= ext[0]) & (lon <= ext[1])
    return a[np.ix_(r, c)]


def glyph_harmonic(ax, x, y, w, h, col):
    t = np.linspace(0, 1, 60)
    ax.plot(x + t * w, y + h / 2 + 0.38 * h * np.sin(2 * np.pi * t), color=col, lw=0.8, zorder=6)


def glyph_ridge(ax, x, y, w, h, col):
    rng = np.random.default_rng(3)
    xs = rng.uniform(0.08, 0.92, 14)
    ys = 0.2 + 0.6 * xs + rng.normal(0, 0.08, 14)
    ax.scatter(x + xs * w, y + np.clip(ys, 0.05, 0.95) * h, s=1.2, color=N.INK3, zorder=6, linewidths=0)
    ax.plot([x + 0.05 * w, x + 0.95 * w], [y + 0.23 * h, y + 0.77 * h], color=col, lw=0.8, zorder=7)


def glyph_cnn(ax, x, y, w, h, col_l, col_e):
    for i, (hh, t, d) in enumerate([(0.9, 0.12, 0.22), (0.6, 0.12, 0.14), (0.36, 0.15, 0.09)]):
        N.cuboid(ax, x + i * w * 0.34, y + (1 - hh) * h / 2, t * w, hh * h, d * w, col_l, ec=col_e, lw=0.35, z=6)


def glyph_mlp(ax, x, y, w, h, col_e):
    cols = [x + 0.1 * w, x + 0.5 * w, x + 0.9 * w]
    pts = []
    for cx, n in zip(cols, [4, 4, 2]):
        ys = y + h / 2 + (np.arange(n) - (n - 1) / 2) * h / 4.4
        pts.append([(cx, yy) for yy in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#C8C8C8", lw=0.2, zorder=6)
    for col in pts:
        for p in col:
            ax.add_patch(Circle(p, h / 12, facecolor="white", edgecolor=col_e, linewidth=0.45, zorder=7))


def glyph_clock(ax, x, y, r):
    ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=N.INK, linewidth=0.6, zorder=6))
    ax.plot([x, x], [y, y + 0.72 * r], color=N.INK, lw=0.7, zorder=7)
    ax.plot([x, x + 0.5 * r], [y, y - 0.25 * r], color=N.INK, lw=0.7, zorder=7)


def glyph_band(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y - h / 2), w, h, facecolor="#DADADA", edgecolor="none", zorder=6))
    ax.plot([x + w / 2] * 2, [y - h, y + h], color=N.INK3, lw=0.4, zorder=6)
    ax.plot(x - 0.25 * w, y, marker="o", ms=2.6, mfc=N.INK, mec="white", mew=0.3, zorder=7)


def main():
    S.setup()
    fig = plt.figure(figsize=(W * S.MM, H * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    sm = np.load(os.path.join(S.DATA, "P1_samples_huaiup.npz"))
    m = sm["mask"].astype(bool)
    la, lo = sm["lat"].astype(float), sm["lon"].astype(float)
    gext = [lo.min() - 0.125, lo.max() + 0.125, la.min() - 0.125, la.max() + 0.125]
    hy = 80.6                                                       # header baseline

    # ---------------------------------------------------------------- modalities (real fields)
    tx, tw, th = 2.5, 19.5, 11.6
    rows = [61.6, 44.2, 26.8, 9.4]
    txt(ax, tx, hy, "Modalities", N.TITLE, ha="left", va="baseline")
    P = np.where(m, sm["gauge_last"][0], np.nan)
    rb = sm["rea_box"].astype(float)
    rlat, rlon = sm["rea_lat"].astype(float), sm["rea_lon"].astype(float)
    rview = [gext[0] - 12.0, gext[1] + 12.0, gext[2] - 8.3, gext[3] + 8.3]
    q = crop(rb[3], rlat, rlon, rview)
    qa = float(np.nanpercentile(np.abs(q), 98))
    nb = sm["nwp_box"][0].astype(float)
    g = crop(np.sqrt(np.maximum(nb, 0)), sm["nwp_lat"].astype(float), sm["nwp_lon"].astype(float), rview)
    terr = sm["terrain"][0].astype(float)
    items = [
        ("Gauge grid", r"$\mathbf{x}$", P, N.sequential(S.C["gauge"]), 0, float(np.nanpercentile(P, 99)), None, "-", N.INK),
        ("Reanalysis", r"$\mathbf{r}$", q, CON, -qa, qa, rview, "-", N.INK),
        ("Forecast model", r"$\mathbf{g}$", g, N.sequential(S.C["nwp"], dark=0.5), 0, None, rview, "-", N.INK),
        ("Terrain", r"$\mathbf{s}$", np.where(m, terr, np.nan),
         LinearSegmentedColormap.from_list("tb", ["#F3EFE6", "#CBBDA4", "#8C7B6B", "#5E5045"]), None, None, None, "-", N.INK),
    ]
    for (name, sym, a, cm, vmin, vmax, view, ls, fr), y in zip(items, rows):
        img(ax, tx, y, tw, th, a, cm, vmin, vmax, frame=fr, ls=ls, lw=0.7 if ls != "-" else 0.45)
        if view is not None:
            coast_in_rect(ax, view, (tx, y, tw, th))
            bx0 = tx + (gext[0] - view[0]) / (view[1] - view[0]) * tw
            by0 = y + (gext[2] - view[2]) / (view[3] - view[2]) * th
            ax.add_patch(Rectangle((bx0, by0), (gext[1] - gext[0]) / (view[1] - view[0]) * tw,
                                   (gext[3] - gext[2]) / (view[3] - view[2]) * th, facecolor="none", edgecolor=N.INK,
                                   linewidth=0.5, zorder=6))
        txt(ax, tx, y + th + 1.5, f"{name} {sym}", N.SMALL, ha="left")

    # ---------------------------------------------------------------- stack (real contributions of one case)
    z = np.load(os.path.join(S.DATA, "interp", "D_huaiup.npz"))
    mu, sd = float(z["mean"][0]), float(z["std"][0])
    clim, obs, terms = z["case2_clim"][:3, 0], z["case2_obs"][:3, 0], z["case2_terms"][:, :3, 0]
    cm_ = z["mask"].astype(bool)
    tot_clim = np.maximum(mu + sd * clim, 0).sum(0)
    tot_obs = np.maximum(mu + sd * (clim + obs), 0).sum(0)
    tot_fc = np.maximum(mu + sd * (clim + terms.sum(0)), 0).sum(0)
    c_obs, c_rea, c_dec = sd * (terms[0] + terms[1]).sum(0), sd * terms[2].sum(0), sd * terms[3].sum(0)
    vt = float(np.nanpercentile(tot_obs[cm_], 99))
    vc = float(np.nanmax(np.abs(np.stack([c_obs, c_rea, c_dec])[:, cm_]))) * 0.9
    kx0, kw_, kh = 33.5, 85.0, 12.9
    ky = [64.0, 47.5, 31.0, 14.5]
    txt(ax, kx0, hy, "Lead-stacked residual fusion", N.TITLE, ha="left", va="baseline")
    cards = [
        ("clim", "Climatology", r"$\boldsymbol{\mu}$", "harmonic, per cell", (1, 64), tot_clim, "tot"),
        ("obs", "Observation term", r"$f_{\mathrm{obs}}$", "persistence and teleconnection, ridge", (1, 64), c_obs, "con"),
        ("rea", "Reanalysis term", r"$f_{\mathrm{rea}}$", "convolutional network", (1, 7), c_rea, "con"),
        ("nwp", "Forecast decoder", r"$f_{\mathrm{nwp}}$", "perceptron shared by all cells", (1, 15), c_dec, "con"),
    ]
    lead_x0, lead_w = kx0 + 51.0, 16.5

    def lead_pos(k):
        return lead_x0 + (np.log(k) / np.log(64)) * lead_w

    for (key, name, sym, sub, (k0, k1), field, kind), y in zip(cards, ky):
        ax.add_patch(FancyBboxPatch((kx0, y), kw_, kh, boxstyle="round,pad=0,rounding_size=1.4", facecolor=TERM_L[key],
                                    edgecolor=TERM_COL[key], linewidth=0.8, zorder=3))
        txt(ax, kx0 + 2.0, y + kh - 3.0, f"{name} {sym}", N.TEXT, ha="left")
        txt(ax, kx0 + 2.0, y + kh - 6.4, sub, LAB, ha="left", color=N.INK2)
        gx, gy, gw, gh = kx0 + 2.4, y + 0.9, 9.5, 3.3
        if key == "clim":
            glyph_harmonic(ax, gx, gy, gw, gh, N.INK2)
        elif key == "obs":
            glyph_ridge(ax, gx, gy, gw, gh, TERM_COL[key])
        elif key == "rea":
            glyph_cnn(ax, gx, gy, gw, gh, "#D3EEE4", "#00694C")
        else:
            glyph_mlp(ax, gx, gy, gw, gh, "#9A6A00")
        fit_note = {"clim": "fit sample: every day of the fit span", "obs": "fit sample: own daily record",
                    "rea": "fit sample: own daily record", "nwp": "fit sample: forecast-model starts"}[key]
        txt(ax, kx0 + 15.0, y + 3.0, fit_note, LAB, ha="left", color=N.INK2)
        ly = y + (3.9 if key == "nwp" else 3.1)
        ax.plot([lead_x0, lead_x0 + lead_w], [ly, ly], color="#CFCFCF", lw=1.7, solid_capstyle="butt", zorder=4)
        ax.plot([lead_pos(k0), lead_pos(k1)], [ly, ly], color=TERM_FILL[key] if key != "clim" else "#7F7F7F", lw=1.7,
                solid_capstyle="butt", zorder=5)
        txt(ax, lead_x0 + lead_w / 2, ly + 2.3, f"leads {k0}–{k1}", LAB, color=N.INK2)
        if key == "nwp":
            for k in (1, 7, 15, 64):
                ax.plot([lead_pos(k)] * 2, [ly - 1.3, ly - 0.95], color=N.INK3, lw=0.4, zorder=5)
                txt(ax, lead_pos(k), ly - 2.45, f"{k}", LAB, color=N.INK2)
        fxx, fyy, fw_, fh_ = kx0 + kw_ - 14.2, y + 1.3, 12.8, kh - 2.6
        a = np.where(cm_, field, np.nan)
        if kind == "tot":
            img(ax, fxx, fyy, fw_, fh_, a, TOT, 0, vt)
        else:
            img(ax, fxx, fyy, fw_, fh_, a, CON, norm=TwoSlopeNorm(0, -vc, vc))
    txt(ax, kx0 + kw_ - 7.8, ky[0] + kh + 1.5, "3-day rain, one case", LAB, color=N.INK2)
    for i in range(3):
        y0, y1 = ky[i], ky[i + 1] + kh
        N.arrow(ax, (kx0 + 6.0, y0 - 0.2), (kx0 + 6.0, y1 + 0.2), lw=0.6, head=3.0)
        txt(ax, kx0 + 7.4, (y0 + y1) / 2 - 0.2, rf"out-of-fold residual $\mathbf{{e}}^{{({i + 1})}}$", LAB, ha="left")
    # modality feeds into the stack (bus lines)
    feeds = [(S.C["gauge"], rows[0], [ky[0], ky[1], ky[2], ky[3]]), (S.C["reanalysis"], rows[1], [ky[1], ky[2]]),
             (S.C["nwp"], rows[2], [ky[3]]), (S.C["terrain"], rows[3], [ky[3]])]
    for i, (col, yr, targets) in enumerate(feeds):
        bx = 25.0 + i * 1.7
        ysrc = yr + th / 2
        tys = [t + kh / 2 + (1.5 - i) * 1.3 for t in targets]
        ax.plot([tx + tw + 0.3, bx], [ysrc, ysrc], color=col, lw=0.7, zorder=4)
        ax.plot([bx, bx], [min(tys + [ysrc]), max(tys + [ysrc])], color=col, lw=0.7, zorder=4)
        for t in tys:
            N.arrow(ax, (bx, t), (kx0 - 0.2, t), color=col, lw=0.7, head=2.8)

    # ---------------------------------------------------------------- exact sum and outputs
    sx, sy = 125.0, 44.0
    ax.add_patch(Circle((sx, sy), 3.1, facecolor="white", edgecolor=N.INK, linewidth=0.8, zorder=6))
    txt(ax, sx, sy, r"$\Sigma$", N.LABEL)
    for y in ky:
        N.arrow(ax, (kx0 + kw_ + 0.3, y + kh / 2), (sx - 2.5, sy + (y + kh / 2 - sy) * 0.13), lw=0.6, head=3.0)
    ox, ow, oh = 135.5, 20.2, 12.0
    txt(ax, ox, hy, "Outputs", N.TITLE, ha="left", va="baseline")
    img(ax, ox, 62.6, ow, oh, np.where(cm_, tot_fc, np.nan), TOT, 0, vt)
    txt(ax, ox, 62.6 + oh + 1.5, r"Forecast $\hat{\mathbf{y}}$", N.SMALL, ha="left")
    img(ax, ox + ow + 2.6, 62.6, ow, oh, np.where(cm_, tot_obs, np.nan), TOT, 0, vt)
    txt(ax, ox + ow + 2.6, 62.6 + oh + 1.5, "Observed", N.SMALL, ha="left")
    N.arrow(ax, (sx + 1.9, sy + 2.5), (ox - 0.3, 66.0), lw=0.6, head=3.0)
    f = lambda a: float(np.nansum(np.where(cm_, a, 0)) / cm_.sum())      # noqa: E731
    parts = [("clim", f(tot_clim)), ("obs", f(c_obs)), ("rea", f(c_rea)), ("nwp", f(c_dec))]
    by, bh, scale = 45.6, 3.0, 0.36
    txt(ax, ox, 53.4, "Share of each term (mm, grid mean)", N.SMALL, ha="left")
    x = ox
    for key, v in parts:
        wv = max(v, 0) * scale
        ax.add_patch(Rectangle((x, by), wv, bh, facecolor=TERM_FILL[key], edgecolor="white", linewidth=0.4, zorder=5))
        if wv > 4.0:
            txt(ax, x + wv / 2, by + bh / 2, f"{v:.0f}", LAB, color="white" if key in ("obs", "rea") else N.INK)
        x += wv
    xo = ox + f(tot_obs) * scale
    ax.plot([xo, xo], [by - 0.9, by + bh + 0.9], color=N.INK, lw=0.8, zorder=6)
    txt(ax, xo, by + bh + 2.1, f"observed {f(tot_obs):.0f}", LAB, color=N.INK2)
    txt(ax, ox, by - 2.0, "0", LAB, ha="left", color=N.INK2)
    txt(ax, ox + 12.0 * scale, by - 2.0, "clim.", LAB, color=N.INK2)
    N.arrow(ax, (sx + 3.2, sy), (ox - 0.3, by + bh / 2), lw=0.6, head=3.0)
    # streamflow network and a Baihe forecast
    zf = np.load(os.path.join(S.TEST4, "FLOW_test_baihe_pred.npz"))
    yl, fc = zf["y_log"], zf["log_gefs"]
    i = int(np.argmax(yl.max(1)))
    ax.add_patch(FancyBboxPatch((ox, 25.0), 27.0, 7.4, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#EEEEEE",
                                edgecolor=N.INK, linewidth=0.6, zorder=4))
    txt(ax, ox + 13.5, 28.7, "Streamflow network", N.SMALL)
    N.arrow(ax, (sx + 1.2, sy - 3.0), (ox + 4.0, 32.6), lw=0.6, head=3.0)
    txt(ax, ox + 9.5, 36.6, "basin forcing", LAB, ha="left", color=N.INK2)
    hx, hy0, hw, hh = ox, 7.0, 44.0, 11.5
    vmin, vmax = float(min(yl[i].min(), fc[i].min())), float(max(yl[i].max(), fc[i].max()))
    xs = hx + np.linspace(0, hw, yl.shape[1])
    ax.fill_between(xs, hy0, hy0 + (yl[i] - vmin) / (vmax - vmin) * hh, color="#E6E6E6", lw=0, zorder=4)
    ax.plot(xs, hy0 + (yl[i] - vmin) / (vmax - vmin) * hh, color="#8C8C8C", lw=0.5, zorder=5)
    ax.plot(xs, hy0 + (fc[i] - vmin) / (vmax - vmin) * hh, color=N.INK, lw=0.9, zorder=6)
    ax.plot([hx, hx + hw], [hy0, hy0], color=N.INK3, lw=0.4, zorder=5)
    N.arrow(ax, (ox + 13.5, 24.8), (ox + 13.5, hy0 + hh + 0.8), lw=0.6, head=3.0)
    txt(ax, hx + hw, hy0 - 1.7, "Baihe log flow, leads 1–64", LAB, ha="right", color=N.INK2)
    ax.plot([hx + 27.0, hx + 29.6], [hy0 + hh + 2.0] * 2, color=N.INK, lw=0.9, zorder=6)
    txt(ax, hx + 30.2, hy0 + hh + 2.0, "forecast", LAB, ha="left")
    ax.add_patch(Rectangle((hx + 27.0, hy0 + hh - 0.2), 2.6, 1.0, facecolor="#E6E6E6", edgecolor="#8C8C8C", linewidth=0.4,
                           zorder=6))
    txt(ax, hx + 30.2, hy0 + hh + 0.3, "observed", LAB, ha="left")
    S.save(fig, "fig_system")


if __name__ == "__main__":
    main()
