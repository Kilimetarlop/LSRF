"""What the reanalysis term responds to before heavy rain (validation): gradient x input attribution of the
grid-mean day-1 precipitation output to three reanalysis fields at t0-1, composited over the starts whose observed
day-1 precipitation is in the top 10%; contours: the composite input anomaly (solid positive, dashed negative);
rectangle: the target grid. Nature map style (Hydro Skills H-1): Natural Earth 10 m coastline and the national
boundary of China in the Chinese worldview (Natural Earth 10 m admin-0, China point of view, with the maritime
boundary indicator where it enters a panel; author review H-2), bold panel letters, one colour bar per row with its
scale in the label."""
import os

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from shapely.geometry import box
from shapely.ops import unary_union

import nature_style as N
import style as S

DATA = os.path.join(os.path.dirname(S.HERE), "figs_data", "interp")
ROWS = ["hjbasin", "huaihe", "xijiang", "songhua"]
FIELDS = [("z500", "500-hPa geopotential height"), ("q850", "850-hPa specific humidity"),
          ("v850", "850-hPa meridional wind")]
CMAP = plt.get_cmap("BrBG")
PC = ccrs.PlateCarree()
WMM = S.COL2 / S.MM
LEFT, RIGHT, GAPX, GAPY, TOP, BOT = 13.0, 15.5, 2.6, 6.5, 5.0, 4.2
_COAST = None


def coast(ax, ext):
    global _COAST
    if _COAST is None:
        _COAST = [r.geometry for r in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).records()]
    for g in _COAST:
        b = g.bounds
        if b[2] < ext[0] or b[0] > ext[1] or b[3] < ext[2] or b[1] > ext[3]:
            continue
        ax.add_geometries([g], PC, facecolor="none", edgecolor="#4D4D4D", linewidth=0.35, zorder=3)


_BORDER = None
NE_CHN = os.path.join(S.DATA, "ne_chn")


def border(ax, ext):
    """National boundary of China (China point of view, as in the study-area map) and the maritime indicator,
    clipped to the panel so that each panel carries only its own part of the outline."""
    global _BORDER
    if _BORDER is None:
        rd = shpreader.Reader(os.path.join(NE_CHN, "ne_10m_admin_0_countries_chn", "ne_10m_admin_0_countries_chn.shp"))
        china = unary_union([r.geometry for r in rd.records() if r.attributes.get("ADM0_A3") in ("CHN", "HKG", "MAC")])
        rd = shpreader.Reader(os.path.join(NE_CHN, "ne_10m_admin_0_boundary_lines_maritime_indicator_chn",
                                           "ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"))
        _BORDER = (china.boundary, unary_union([r.geometry for r in rd.records()]))
    win = box(ext[0] - 0.5, ext[2] - 0.5, ext[1] + 0.5, ext[3] + 0.5)
    line, dashes = (g.intersection(win) for g in _BORDER)
    if not line.is_empty:
        ax.add_geometries([line], PC, facecolor="none", edgecolor="#262626", linewidth=0.45, zorder=3)
    if not dashes.is_empty:
        ax.add_geometries([dashes], PC, facecolor="none", edgecolor="#262626", linewidth=0.6, zorder=3)


def main():
    S.setup()
    rows = [g for g in ROWS if os.path.exists(os.path.join(DATA, f"S_{g}.npz"))]
    data = [np.load(os.path.join(DATA, f"S_{g}.npz")) for g in rows]
    exts = []
    for z in data:
        blat, blon = z["box_lat"], z["box_lon"]
        exts.append([blon.min() - 0.75, blon.max() + 0.75, blat.min() - 0.75, blat.max() + 0.75])
    pw = (WMM - LEFT - RIGHT - 2 * GAPX) / 3
    phs = [pw * (e[3] - e[2]) / (e[1] - e[0]) for e in exts]
    HMM = TOP + sum(phs) + GAPY * (len(rows) - 1) + BOT
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    fx = lambda mm: mm / WMM            # noqa: E731
    fy = lambda mm: mm / HMM            # noqa: E731
    ytop = HMM - TOP
    k = 0
    for r, (gname, z, ext, ph) in enumerate(zip(rows, data, exts, phs)):
        names = list(z["variables"])
        blat, blon = z["box_lat"], z["box_lon"]
        att = z["gxi_heavy"][0]
        vmax = float(np.nanmax(np.abs(att[[names.index(f) for f, _ in FIELDS]]))) * 0.85
        expo = int(np.floor(np.log10(vmax)))
        scale = 10.0 ** -expo
        y0 = ytop - ph
        Yg, Xg = np.meshgrid(blat, blon, indexing="ij")
        for c, (f, lab) in enumerate(FIELDS):
            ax = fig.add_axes([fx(LEFT + c * (pw + GAPX)), fy(y0), fx(pw), fy(ph)], projection=PC)
            ax.set_extent(ext, crs=PC)
            i = names.index(f)
            im = ax.imshow(att[i] * scale, cmap=CMAP, norm=TwoSlopeNorm(0, -vmax * scale, vmax * scale), extent=ext,
                           origin="upper", interpolation="bilinear", transform=PC, zorder=1)
            ax.contour(Xg, Yg, z["input_heavy"][i], levels=[-1.0, -0.5, 0.5, 1.0], colors=N.INK, linewidths=0.45,
                       linestyles=["--", "--", "-", "-"], transform=PC, zorder=4)
            coast(ax, ext)
            border(ax, ext)
            gl_, gn = z["grid_lat"], z["grid_lon"]
            x0r, y0r = gn.min() - 0.125, gl_.min() - 0.125
            wr, hr = gn.max() - gn.min() + 0.25, gl_.max() - gl_.min() + 0.25
            for lw, col in ((1.8, "white"), (0.8, N.INK)):
                ax.add_patch(plt.Rectangle((x0r, y0r), wr, hr, fill=False, ec=col, lw=lw, transform=PC, zorder=5))
            gl = ax.gridlines(crs=PC, draw_labels=True, linewidth=0, xlocs=np.arange(-180, 181, 10),
                              ylocs=np.arange(-90, 91, 10), x_inline=False, y_inline=False)
            gl.top_labels = gl.right_labels = False
            gl.left_labels = c == 0
            gl.bottom_labels = True
            gl.xlabel_style = gl.ylabel_style = {"size": N.SMALL, "color": N.INK}
            gl.xpadding = gl.ypadding = 2
            ax.spines["geo"].set_linewidth(0.5)
            N.panel_label(ax, "abcdefghijkl"[k], None, dx=-2.0, dy=1.5)
            k += 1
            if r == 0:
                fig.text(fx(LEFT + c * (pw + GAPX) + pw / 2), fy(ytop + 2.6), lab, ha="center", va="bottom",
                         fontsize=N.TEXT)
        fig.text(fx(2.0), fy(y0 + ph / 2), S.GRID_NAMES[gname], rotation=90, ha="center", va="center",
                 fontsize=N.TEXT)
        cax = fig.add_axes([fx(WMM - RIGHT + 2.2), fy(y0 + ph * 0.08), fx(1.6), fy(ph * 0.84)])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=N.SMALL, length=1.5, width=0.4, pad=1)
        cb.outline.set_linewidth(0.4)
        cb.set_label(rf"Attribution ($\times10^{{{expo}}}$)", fontsize=N.SMALL, labelpad=2)
        ytop = y0 - GAPY
    S.save(fig, "fig_saliency")


if __name__ == "__main__":
    main()
