"""Study area (Nature map style, Hydro Skills; author requests 2026-11-17: national boundaries, Taiwan, correct basins).

a  China with national boundaries in the Chinese worldview (Natural Earth 10 m admin-0, China point of view; Taiwan,
   Hong Kong, and Macao drawn as part of China; neighbouring countries veiled), the South China Sea islands inset with
   the maritime indicator line of the same dataset, ETOPO1 relief, Natural Earth rivers and lakes, the eight grids,
   the Danjiangkou and Huai River basins, and the four gauges.
b  The Danjiangkou and Huai River basins: Danjiangkou basin above the dam and the Baihe catchment from HydroSHEDS 15"
   masks (HydroFM), Huai gauge catchments delineated from HydroSHEDS 15" flow directions (figs_data/catchments), Huai
   River basin as the union of HydroBASINS level-5 units (main system above Hongze Lake, Yishu-Si, and Lixiahe).
Downloaded data are read only; run with python -I.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cartopy.crs as ccrs                      # noqa: E402
import cartopy.io.shapereader as shpreader      # noqa: E402
import matplotlib.patches as mpatches           # noqa: E402
import matplotlib.pyplot as plt                 # noqa: E402
import numpy as np                              # noqa: E402
from scipy.io import netcdf_file                # noqa: E402
from shapely.ops import unary_union             # noqa: E402

import nature_style as N                        # noqa: E402
import style as S                               # noqa: E402

HFM = os.path.abspath(os.path.join(S.ROOT, "..", "HydroFM"))
PC = ccrs.PlateCarree()
LCC = ccrs.LambertConformal(central_longitude=105, central_latitude=35, standard_parallels=(25, 47))
NE_CHN = os.path.join(S.DATA, "ne_chn")
REGIONS = {"hanjiang": (34.25, 106.0), "huaihe": (34.75, 113.0), "huaiup": (33.75, 111.75), "xijiang": (25.25, 106.0),
           "loess": (37.75, 106.0), "minjiang": (31.25, 102.5), "songhua": (47.75, 124.0)}
GAUGES = {"Baihe": (32.82, 110.10), "Wangjiaba": (32.433, 115.600), "Bantai": (32.717, 115.067), "Lutaizi": (32.567, 116.633)}
LABELS = {"songhua": (126.9, 48.55, "center", None), "loess": (104.9, 36.6, "right", None),
          "hanjiang": (100.4, 33.6, "right", (105.9, 33.1)), "minjiang": (101.7, 29.6, "right", None),
          "xijiang": (105.3, 23.9, "right", None), "huaihe": (121.3, 35.6, "left", (118.9, 34.5)),
          "huaiup": (121.3, 29.6, "left", (117.6, 31.1))}
HUAI_EXTRA = (4050009170, 4050009280)          # Yishu-Si and Lixiahe units added to the main system
ZOOM = (105.6, 121.4, 30.2, 36.7)
DJK, HUAI = "#2E7DB5", "#1F4E79"               # basin outline colours (gauge blue family)


def load_relief():
    f = netcdf_file(os.path.join(S.DATA, "basemap_etopo", "etopo1_asia_2min.nc"), "r", mmap=False)
    lat = f.variables["latitude"][:].astype(float)
    lon = f.variables["longitude"][:].astype(float)
    z = f.variables["altitude"][:].astype(float)
    f.close()
    if lat[0] < lat[-1]:
        lat, z = lat[::-1], z[::-1]
    return lat, lon, z


def rect_xy(lat_top, lon_left, n=40):
    x0, x1, y0, y1 = lon_left - 0.125, lon_left + 5.875, lat_top - 2.875, lat_top + 0.125
    xs = np.r_[np.linspace(x0, x1, n), np.full(n, x1), np.linspace(x1, x0, n), np.full(n, x0)]
    ys = np.r_[np.full(n, y0), np.linspace(y0, y1, n), np.full(n, y1), np.linspace(y1, y0, n)]
    return xs, ys


def ne_phys(name, bounds, rank=None):
    out = []
    for r in shpreader.Reader(shpreader.natural_earth("10m", "physical", name)).records():
        b = r.geometry.bounds
        if b[2] < bounds[0] or b[0] > bounds[1] or b[3] < bounds[2] or b[1] > bounds[3]:
            continue
        sr = r.attributes.get("scalerank")
        if rank is not None and (sr is None or sr > rank):
            continue
        out.append((r.geometry, sr))
    return out


def countries():
    rd = shpreader.Reader(os.path.join(NE_CHN, "ne_10m_admin_0_countries_chn", "ne_10m_admin_0_countries_chn.shp"))
    china, others = [], []
    for r in rd.records():
        (china if r.attributes.get("ADM0_A3") in ("CHN", "HKG", "MAC") else others).append(r.geometry)
    return unary_union(china), others


def dash_line():
    rd = shpreader.Reader(os.path.join(NE_CHN, "ne_10m_admin_0_boundary_lines_maritime_indicator_chn",
                                       "ne_10m_admin_0_boundary_lines_maritime_indicator_chn.shp"))
    return [r.geometry for r in rd.records()]


def huai_basin():
    p = os.path.join(S.DATA, "hydrobasins", "hybas_as_lev05_v1c")
    rd = shpreader.Reader(os.path.join(p, [f for f in os.listdir(p) if f.endswith(".shp")][0]))
    keep = set(np.load(os.path.join(S.DATA, "catchments", "huai_catchments_15s.npz"))["huai_units"].tolist()) | set(HUAI_EXTRA)
    geoms, area = [], 0.0
    for r in rd.records():
        if int(r.attributes["HYBAS_ID"]) in keep:
            geoms.append(r.geometry)
            area += float(r.attributes["SUB_AREA"])
    return unary_union(geoms).buffer(0), area


def river_basins():
    """River basins from HydroBASINS level 5 (prep_river_basins.py: every unit draining to the official outlet). The
    Huai River basin joins the Huai system, the Yishusi system, and the coastal plain that drains to the Yellow Sea,
    clipped at the Rutai canal (32.25 N) where the plain meets the Yangtze delta; its area is geodesic."""
    import json
    from pyproj import Geod
    from shapely.geometry import box
    p = os.path.join(S.DATA, "hydrobasins", "hybas_as_lev05_v1c")
    rd = shpreader.Reader(os.path.join(p, [f for f in os.listdir(p) if f.endswith(".shp")][0]))
    G = {int(r.attributes["HYBAS_ID"]): r.geometry for r in rd.records()}
    spec = json.load(open(os.path.join(S.DATA, "catchments", "river_basins_lev05.json")))
    out = {}
    for name in ("Songhua", "Yellow River", "Hanjiang", "Minjiang", "Xijiang", "Huai"):
        g = unary_union([G[k] for k in spec[name]["units"] if k in G]).buffer(0)
        if name == "Huai":
            g = g.difference(box(120.4, 30.0, 123.5, 32.25))
        out[name] = g
    return out, abs(Geod(ellps="WGS84").geometry_area_perimeter(out["Huai"])[0]) / 1e6


def base(ax, lat, lon, rgb, bounds, river_rank, regrid=None, river_scale=1.0):
    h = 1 / 60
    kw = dict(origin="upper", extent=[lon.min() - h, lon.max() + h, lat.min() - h, lat.max() + h], transform=PC,
              interpolation="bilinear", zorder=0)
    if regrid:
        kw["regrid_shape"] = regrid
    ax.imshow(rgb, **kw)
    for g, _ in ne_phys("lakes", bounds):
        ax.add_geometries([g], PC, facecolor=N.LAKE, edgecolor="none", zorder=2)
    for g, r in ne_phys("rivers_lake_centerlines", bounds, river_rank):
        lw = {0: 0.8, 1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5, 5: 0.45, 6: 0.4}.get(r, 0.32) * river_scale
        ax.add_geometries([g], PC, facecolor="none", edgecolor=N.RIVER, linewidth=lw, zorder=2)


def frame_poly(ax, ext, **kw):
    x0, x1, y0, y1 = ext
    xs = np.r_[np.linspace(x0, x1, 30), np.full(30, x1), np.linspace(x1, x0, 30), np.full(30, x0)]
    ys = np.r_[np.full(30, y0), np.linspace(y0, y1, 30), np.full(30, y1), np.linspace(y1, y0, 30)]
    ax.plot(xs, ys, transform=PC, **kw)


def main():
    S.setup()
    WMM, HMM = S.COL2 / S.MM, 92.0
    fig = plt.figure(figsize=(S.COL2, HMM * S.MM))
    fx = lambda mm: mm / WMM            # noqa: E731
    fy = lambda mm: mm / HMM            # noqa: E731
    lat, lon, z = load_relief()
    rgb = N.relief_rgb(z, dx=3100.0, dy=3711.0, vmax=5600.0, vert_exag=0.05)
    china, others = countries()
    dashes = dash_line()
    basins, huai_km2 = river_basins()
    huai = basins["Huai"]
    b = np.load(os.path.join(HFM, "data", "runoff_hanjiang", "basins_hydrosheds.npz"))
    cat = np.load(os.path.join(S.DATA, "catchments", "huai_catchments_15s.npz"))

    # ---------------------------------------------------------------- a: China
    ax = fig.add_axes([fx(1.0), fy(12.0), fx(96.0), fy(74.0)], projection=LCC)
    ax.set_extent([72.0, 136.0, 15.5, 54.8], crs=PC)
    ax.set_anchor("NW")
    ax.apply_aspect()
    bb = ax.get_position()
    base(ax, lat, lon, rgb, (55, 160, 5, 65), river_rank=6, regrid=2000)
    ax.add_geometries(others, PC, facecolor="white", edgecolor="none", alpha=0.45, zorder=1)
    ax.add_geometries(others, PC, facecolor="none", edgecolor="#9A9A9A", linewidth=0.3, zorder=3)
    ax.add_geometries([china], PC, facecolor="none", edgecolor="#3A3A3A", linewidth=0.65, zorder=4)
    ax.add_geometries(dashes, PC, facecolor="none", edgecolor="#3A3A3A", linewidth=0.8, zorder=4)
    gl = ax.gridlines(crs=PC, draw_labels=True, x_inline=False, y_inline=False, linewidth=0.3, color="#CFCFCF",
                      xlocs=[80, 90, 100, 110, 120, 130], ylocs=[20, 30, 40, 50], zorder=1)
    gl.top_labels = gl.right_labels = False
    gl.rotate_labels = False
    gl.xpadding = gl.ypadding = 2
    gl.xlabel_style = gl.ylabel_style = {"size": N.SMALL, "color": N.INK}
    for name in ("Songhua", "Yellow River", "Hanjiang", "Minjiang", "Xijiang"):   # river basins of the grids
        ax.add_geometries([basins[name]], PC, facecolor=HUAI, edgecolor="none", alpha=0.07, zorder=3)
        ax.add_geometries([basins[name]], PC, facecolor="none", edgecolor=HUAI, linewidth=0.55, zorder=5)
    ax.text(108.6, 40.3, "Yellow River\nbasin", transform=PC, ha="center", va="center", fontsize=N.SMALL,
            style="italic", linespacing=1.0, path_effects=N.halo(1.4), zorder=9)
    ax.add_geometries([huai], PC, facecolor=HUAI, edgecolor="none", alpha=0.16, zorder=4)
    ax.add_geometries([huai], PC, facecolor="none", edgecolor=HUAI, linewidth=0.7, zorder=5)
    ax.contourf(b["lon"], b["lat"], b["mask_danjiangkou"].astype(float), levels=[0.5, 1.5], colors=[DJK], alpha=0.3,
                transform=PC, zorder=4)
    ax.contour(b["lon"], b["lat"], b["mask_danjiangkou"].astype(float), levels=[0.5], colors=[DJK], linewidths=0.7,
               transform=PC, zorder=5)
    for k, (lt, ln) in REGIONS.items():
        xs, ys = rect_xy(lt, ln)
        ax.plot(xs, ys, color="white", lw=1.7, transform=PC, zorder=6, solid_joinstyle="miter")
        ax.plot(xs, ys, color=N.INK, lw=0.7, transform=PC, zorder=7, ls="-" if k != "huaiup" else (0, (2.4, 1.2)),
                solid_joinstyle="miter")
    for k, (tx, ty, ha, lead) in LABELS.items():
        ax.text(tx, ty, S.GRID_NAMES[k], transform=PC, ha=ha, va="center", fontsize=N.TEXT, path_effects=N.halo(1.8),
                zorder=9)
        if lead is not None:
            ax.plot([tx + (-0.35 if ha == "left" else 0.35), lead[0]], [ty, lead[1]], color=N.INK, lw=0.4, transform=PC,
                    zorder=8)
    for la_, lo_ in GAUGES.values():
        ax.plot(lo_, la_, marker="^", ms=3.3, mfc=S.C["gauge"], mec="white", mew=0.45, transform=PC, zorder=10)
    frame_poly(ax, ZOOM, color=N.INK2, lw=0.5, zorder=8)
    ax.text(ZOOM[0] + 0.3, ZOOM[3] + 0.4, "b", transform=PC, fontsize=N.SMALL, fontweight="bold", zorder=9,
            path_effects=N.halo(1.4))
    N.scale_bar(ax, 1000, 0.04, 0.045, segments=2)
    ax.spines["geo"].set_linewidth(0.6)
    # South China Sea islands inset (lower right, over the sea)
    iw, ih = 15.0, 20.5
    ins = fig.add_axes([bb.x1 - fx(iw + 0.6), bb.y0 + fy(0.6), fx(iw), fy(ih)], projection=PC)
    ins.set_extent([105.5, 122.5, 2.5, 24.5], crs=PC)
    ins.add_geometries(others, PC, facecolor="#F0F0F0", edgecolor="#9A9A9A", linewidth=0.25, zorder=1)
    ins.add_geometries([china], PC, facecolor="#E9E3D3", edgecolor="#3A3A3A", linewidth=0.5, zorder=2)
    ins.add_geometries(dashes, PC, facecolor="none", edgecolor="#3A3A3A", linewidth=0.8, zorder=3)
    ins.set_facecolor(N.SEA)
    ins.spines["geo"].set_linewidth(0.6)
    ins.text(0.5, 0.03, "South China Sea", transform=ins.transAxes, ha="center", va="bottom", fontsize=N.SMALL - 0.6,
             path_effects=N.halo(1.2), zorder=5)

    # ---------------------------------------------------------------- b: basins
    bx0 = bb.x1 + fx(6.5)
    bw = 1.0 - fx(1.0) - bx0
    asp = (ZOOM[1] - ZOOM[0]) * np.cos(np.radians(33.5)) / (ZOOM[3] - ZOOM[2])
    bh = bw * (WMM / HMM) / asp
    axb = fig.add_axes([bx0, bb.y1 - bh, bw, bh], projection=PC)
    axb.set_extent(ZOOM, crs=PC)
    sel = (lat <= ZOOM[3] + 0.5) & (lat >= ZOOM[2] - 0.5)
    selx = (lon >= ZOOM[0] - 0.5) & (lon <= ZOOM[1] + 0.5)
    sub = N.relief_rgb(z[np.ix_(sel, selx)], dx=3100.0, dy=3711.0, vmax=2600.0, vert_exag=0.1)
    base(axb, lat[sel], lon[selx], sub, (ZOOM[0] - 1, ZOOM[1] + 1, ZOOM[2] - 1, ZOOM[3] + 1), river_rank=9, river_scale=1.25)
    for g, _ in ne_phys("coastline", ZOOM):
        axb.add_geometries([g], PC, facecolor="none", edgecolor="#6E6E6E", linewidth=0.35, zorder=3)
    axb.add_geometries([huai], PC, facecolor=HUAI, edgecolor="none", alpha=0.14, zorder=3)
    axb.add_geometries([huai], PC, facecolor="none", edgecolor=HUAI, linewidth=0.8, zorder=6)
    for key, alpha in (("mask_danjiangkou", 0.25), ("mask_baihe", 0.3)):
        axb.contourf(b["lon"], b["lat"], b[key].astype(float), levels=[0.5, 1.5], colors=[DJK], alpha=alpha, transform=PC,
                     zorder=4)
    axb.contour(b["lon"], b["lat"], b["mask_danjiangkou"].astype(float), levels=[0.5], colors=[DJK], linewidths=0.8,
                transform=PC, zorder=6)
    axb.contour(b["lon"], b["lat"], b["mask_baihe"].astype(float), levels=[0.5], colors=[DJK], linewidths=0.5,
                linestyles=[(0, (2.0, 1.0))], transform=PC, zorder=6)
    for key, alpha, lsty in (("mask_lutaizi", 0.22, "-"), ("mask_wangjiaba", 0.3, (0, (2.0, 1.0))),
                             ("mask_bantai", 0.3, (0, (2.0, 1.0)))):
        axb.contourf(cat["lon"], cat["lat"], cat[key].astype(float), levels=[0.5, 1.5], colors=[HUAI], alpha=alpha,
                     transform=PC, zorder=4)
        axb.contour(cat["lon"], cat["lat"], cat[key].astype(float), levels=[0.5], colors=[HUAI], linewidths=0.5,
                    linestyles=[lsty], transform=PC, zorder=6)
    for k in ("hanjiang", "huaihe", "huaiup"):
        xs, ys = rect_xy(*REGIONS[k])
        axb.plot(xs, ys, color=N.INK, lw=0.5, transform=PC, zorder=7, ls="-" if k != "huaiup" else (0, (2.4, 1.2)))
    axb.plot(111.51, 32.55, marker="s", ms=3.0, mfc="white", mec=N.INK, mew=0.6, transform=PC, zorder=9)
    axb.text(111.2, 31.95, "Danjiangkou\ndam", transform=PC, fontsize=N.SMALL - 0.4, ha="right", va="top",
             path_effects=N.halo(1.4), zorder=10, linespacing=1.0)
    lead = {"Baihe": (109.0, 31.25), "Bantai": (113.9, 35.4), "Wangjiaba": (113.55, 31.55), "Lutaizi": (117.6, 35.4)}
    for nm, (la_, lo_) in GAUGES.items():
        axb.plot(lo_, la_, marker="^", ms=3.8, mfc=S.C["gauge"], mec="white", mew=0.5, transform=PC, zorder=10)
        tx, ty = lead[nm]
        axb.plot([lo_, tx], [la_, ty + (-0.2 if ty > la_ else 0.2)], color=N.INK, lw=0.4, transform=PC, zorder=9)
        axb.text(tx, ty, nm, transform=PC, ha="center", va="center", fontsize=N.SMALL, path_effects=N.halo(1.5),
                 zorder=10)
    axb.text(108.0, 34.0, "Danjiangkou\nbasin", transform=PC, ha="center", va="center", fontsize=N.TEXT, color=DJK,
             fontweight="bold", path_effects=N.halo(1.6), zorder=10, linespacing=1.0)
    axb.text(119.4, 34.95, "Huai River\nbasin", transform=PC, ha="center", va="center", fontsize=N.TEXT, color=HUAI,
             fontweight="bold", path_effects=N.halo(1.6), zorder=10, linespacing=1.0)
    for txt, lo_, la_ in (("Han", 110.6, 32.95), ("Huai", 116.0, 32.15), ("Yangtze", 114.3, 30.45)):
        axb.text(lo_, la_, txt, transform=PC, fontsize=N.SMALL - 0.4, style="italic", color="#1F5F96",
                 path_effects=N.halo(1.4), zorder=10)
    glb = axb.gridlines(crs=PC, draw_labels=True, linewidth=0, xlocs=[106, 110, 114, 118], ylocs=[31, 33, 35],
                        x_inline=False, y_inline=False)
    glb.top_labels = glb.left_labels = False
    glb.xlabel_style = glb.ylabel_style = {"size": N.SMALL, "color": N.INK}
    axb.spines["geo"].set_linewidth(0.6)

    # key under panel b
    hs = [mpatches.Patch(fc="none", ec=N.INK, lw=0.7, label="Grid, 12 × 24 cells of 0.25°"),
          mpatches.Patch(fc=DJK, alpha=0.35, ec=DJK, lw=0.7, label="Danjiangkou basin"),
          mpatches.Patch(fc=HUAI, alpha=0.2, ec=HUAI, lw=0.7, label=f"Huai River basin ({huai_km2 / 1e3:.0f} × 10³ km²)"),
          mpatches.Patch(fc="#EEF1F5", ec=HUAI, lw=0.55, label="Other river basin"),
          mpatches.Patch(fc="none", ec=HUAI, lw=0.5, ls=(0, (2.0, 1.0)), label="Gauged catchment"),
          plt.Line2D([], [], marker="^", ms=3.6, mfc=S.C["gauge"], mec="white", mew=0.5, ls="", label="Gauge"),
          plt.Line2D([], [], color=N.RIVER, lw=0.8, label="River"),
          plt.Line2D([], [], color="#3A3A3A", lw=0.65, label="National boundary")]
    lg = fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(bx0, bb.y1 - bh - fy(3.0)), ncol=2, frameon=False,
                    fontsize=N.SMALL, handlelength=1.4, columnspacing=1.2, labelspacing=0.45)
    S.subcap_row(fig, [([ax], "a", "Grids, basins, and gauges in China"),
                       ([axb, lg], "b", "Danjiangkou and Huai River basins")])
    S.save(fig, "fig_study_area")
    print("Huai River basin area (km2):", round(huai_km2))


if __name__ == "__main__":
    main()
