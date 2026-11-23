"""Data of the step-by-step Fig. 2 of paper A (fig_system_v6.py), for the Upper Huaihe grid and the start t0 = 2 June 2000.
Everything is taken from the pipeline as it was run (scripts/build_climatology.py, build_teleconnection_prior.py,
build_era5_cnn_prior.py, build_gefs_cell_expert.py), and written to figs_data/system_ledger_huaiup_20000602.npz:
  doy_raw, doy_clim   grid-mean rain of each calendar day over the fit span, raw and with the +-15-day circular mean
                      that defines the climatology (mm/d)
  phi_daily, phi_means  the persistence inputs of the observation term at this start: the grid-mean anomaly of each of
                      the last 14 days and the mean anomaly of the last 30, 90, 180, and 400 days (mm/d)
  gefs_lead           GEFS grid-mean rain of leads 1-15 of the run of 00 UTC on day t0-1, bilinear to the cells (mm/d)
  u850, v850          ERA5 850-hPa wind at 00 UTC of day t0-1 on the regional box of the reanalysis term (m/s)
  years, n_clim, n_obs, n_rea, n_nwp   fit starts per calendar year of each term
  rea_blocks          the five held-out blocks of the reanalysis term (decimal years)
  gain                error removed at leads 1-15 for precipitation, validation mean of this grid (standardized MSE):
                      observation, reanalysis, decoder (figs_data/interp/D_huaiup.npz, cum_mse)
The climatology and the anomalies are checked against the stored forecast case before anything is written.
Downloaded data: run with python -I."""
import datetime as dt
import json
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "figs_data")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CN = os.path.abspath(os.path.join(ROOT, "..", "HydroFM", "data", "cn05_national"))
RAW = os.environ.get("HYDRO_RAW", os.path.join(ROOT, "data", "raw"))
ERA = os.path.join(RAW, "ERA5_WB2_1p5deg_00UTC_1960-2015")
GEFS = os.path.join(RAW, "gefs_job", "out", "2000", "gefs_20000601.npz")
DATES = os.path.join(RAW, "gefs_handoff", "gefs_dates_all.txt")
D0 = dt.date(1961, 1, 1)
T_CACHE, T_FIT, SMOOTH = 20088, int(20088 * 0.7), 15
L, P_LEADS, Q_REA, K_NWP = 400, 64, 7, 15
START = dt.date(2000, 6, 2)
WINDOWS = (30, 90, 180, 400)


def doy_index(date):
    d = date.timetuple().tm_yday - 1
    leap = (date.year % 4 == 0 and date.year % 100 != 0) or date.year % 400 == 0
    return d - 1 if (leap and d >= 59) else d


def decimal_year(t):
    d = D0 + dt.timedelta(days=int(t))
    return d.year + (d.timetuple().tm_yday - 1) / (366.0 if (d.year % 4 == 0) else 365.0)


def per_year(ts):
    y = np.array([(D0 + dt.timedelta(days=int(t))).year for t in ts])
    return np.array([(y == k).sum() for k in range(1961, 2000)])


def main():
    case = np.load(os.path.join(DATA, "interp", "D_huaiup.npz"))
    assert str(case["case2_start"]) == START.isoformat()
    lat, lon = case["lat"].astype(float), case["lon"].astype(float)
    mask = case["mask"].astype(bool)
    mu, sd = float(case["mean"][0]), float(case["std"][0])
    man = json.load(open(os.path.join(CN, "manifest.json")))
    X = np.memmap(os.path.join(CN, "X_cells.dat"), dtype=np.float32, mode="r", shape=(man["T"], man["C"], man["N_cells"]))
    c = np.load(os.path.join(CN, "cells.npz"))
    key = {(round(float(a), 3), round(float(b), 3)): k for k, (a, b) in enumerate(zip(c["lat"], c["lon"]))}
    idx = np.array([[key[(round(float(a), 3), round(float(b), 3))] for b in lon] for a in lat])
    t0 = (START - D0).days
    n_read = t0 + 7
    Pr = np.empty((n_read, 12, 24), dtype=np.float64)
    for a in range(0, n_read, 1000):
        b = min(a + 1000, n_read)
        Pr[a:b] = np.asarray(X[a:b, 0])[:, idx]
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(n_read)])

    s, n = np.zeros((365, 12, 24)), np.zeros(365)                 # climatology exactly as build_climatology.py
    np.add.at(s, doy[:T_FIT], Pr[:T_FIT])
    np.add.at(n, doy[:T_FIT], 1.0)
    w = (np.arange(365)[:, None] + np.arange(-SMOOTH, SMOOTH + 1)[None, :]) % 365
    clim = s[w].sum(axis=1) / n[w].sum(axis=1)[:, None, None]
    raw = s / n[:, None, None]
    A = Pr - clim[doy]
    chk_c = np.abs(clim[doy[t0:t0 + 7]][:, mask] - (mu + sd * case["case2_clim"][:, 0][:, mask])).max()
    chk_a = np.abs(A[t0:t0 + 7][:, mask] / sd - case["case2_obs"][:, 0][:, mask]).max()
    print(f"check against the stored case: climatology max |diff| {chk_c:.4f} mm, anomaly max |diff| {chk_a:.5f} sd")
    assert chk_c < 0.02 and chk_a < 0.01

    phi_daily = A[t0 - 14:t0][:, mask].mean(1)
    phi_means = np.array([A[t0 - m:t0][:, mask].mean() for m in WINDOWS])

    zg = np.load(GEFS)
    assert list(zg["channels"])[0] == "precip" and str(zg["init"]) == "2000-06-01"
    glat, glon = zg["lat"].astype(float), zg["lon"].astype(float)
    clat, clon = np.broadcast_to(lat[:, None], (12, 24))[mask], np.broadcast_to(lon[None, :], (12, 24))[mask]
    ry, rx = (glat[0] - clat) / (glat[0] - glat[1]), (clon - glon[0]) / (glon[1] - glon[0])     # as the decoder
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    f = zg["x"][0].astype(float)
    cell = ((1 - wy) * (1 - wx) * f[:, r0, c0] + (1 - wy) * wx * f[:, r0, c0 + 1] + wy * (1 - wx) * f[:, r0 + 1, c0]
            + wy * wx * f[:, r0 + 1, c0 + 1])
    gefs_lead = cell.mean(1)

    smp = np.load(os.path.join(DATA, "system_sample_huaiup_20000602.npz"))
    rlat, rlon = smp["rea_lat"].astype(float), smp["rea_lon"].astype(float)
    with h5py.File(os.path.join(ERA, "ERA5_WB2_1p5deg_00UTC_2000.nc"), "r") as h:
        la, lo, tt = h["latitude"][:].astype(float), h["longitude"][:].astype(float), h["time"][:].astype(int)
        i_t = int(np.where(tt == (dt.date(2000, 6, 1) - dt.date(1960, 1, 1)).days)[0][0])
        rows = [int(np.argmin(np.abs(la - v))) for v in rlat]
        cols = [int(np.argmin(np.abs(lo - v))) for v in rlon]
        assert np.allclose(la[rows], rlat) and np.allclose(lo[cols], rlon)
        u850 = h["u_component_of_wind_850"][i_t][rows][:, cols].astype(np.float32)
        v850 = h["v_component_of_wind_850"][i_t][rows][:, cols].astype(np.float32)

    t_clim = np.arange(T_FIT)
    t_obs = np.arange(0, T_FIT - L - P_LEADS + 1, 5) + L                 # build_climatology / build_teleconnection_prior
    t_rea = np.arange(L, T_FIT - Q_REA + 1)                              # build_era5_cnn_prior
    ini = [dt.date.fromisoformat(ln.split(",")[0].strip()) for ln in open(DATES, encoding="utf-8") if ln.strip()]
    t_g = np.array(sorted((d - D0).days + 1 for d in ini))
    t_nwp = t_g[(t_g + K_NWP - 1 < T_FIT) & (t_g - 14 >= 0)]              # build_gefs_cell_expert
    print("fit starts:", len(t_clim), len(t_obs), len(t_rea), len(t_nwp))
    assert (len(t_obs), len(t_rea), len(t_nwp)) == (2720, 13655, 1771)
    blocks = np.array([[decimal_year(b[0]), decimal_year(b[-1] + 1)] for b in np.array_split(t_rea, 5)])

    cum = case["cum_mse"][:5, :, 0]                                      # climatology, +pers, +tele, +rea, +decoder
    gain = np.stack([cum[0] - cum[2], cum[2] - cum[3], cum[3] - cum[4]])

    out = dict(doy_raw=raw[:, mask].mean(1), doy_clim=clim[:, mask].mean(1), phi_daily=phi_daily, phi_means=phi_means,
               windows=np.array(WINDOWS), gefs_lead=gefs_lead, u850=u850, v850=v850, years=np.arange(1961, 2000),
               n_clim=per_year(t_clim), n_obs=per_year(t_obs), n_rea=per_year(t_rea), n_nwp=per_year(t_nwp),
               counts=np.array([len(t_clim), len(t_obs), len(t_rea), len(t_nwp)]), rea_blocks=blocks,
               span=np.array([decimal_year(0), decimal_year(T_FIT)]), gain=gain)
    np.savez_compressed(os.path.join(DATA, "system_ledger_huaiup_20000602.npz"), **out)
    print("phi daily", np.round(phi_daily, 1).tolist())
    print("phi means", np.round(phi_means, 2).tolist())
    print("GEFS by lead", np.round(gefs_lead, 1).tolist())
    print("gain d1:", np.round(gain[:, 0], 3).tolist(), " blocks", np.round(blocks, 2).tolist())
    print("written figs_data/system_ledger_huaiup_20000602.npz")


if __name__ == "__main__":
    sys.exit(main())
