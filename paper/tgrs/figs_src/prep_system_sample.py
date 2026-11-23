"""Inputs of the running example of Fig. 2: Upper Huaihe grid, start t0 = 2000-06-02, the wettest validation start of
the grid (case 2 of figs_data/interp/D_huaiup.npz). Written to figs_data/system_sample_huaiup_20000602.npz:
  gauge      CN05.1 precipitation, temperature, wind of gauge day t0-1 on the 12 x 24 grid (HydroFM national corpus)
  rea_q850   ERA5 850-hPa specific humidity at 00 UTC of day t0-1 as the standardized anomaly the reanalysis term reads,
             on the regional box 18-48 N, 87-135 E (1.5 deg), replicating scripts/build_era5_context.py: day-of-year
             climatology over the first 70% of the 1961-2015 cache (14 061 days), smoothed over +-15 days, divided by
             the train-span root mean square
  nwp_pr     GEFS reforecast v2 ensemble-mean precipitation of the run initialized at 00 UTC of day t0-1, lead 1
             (gauge day t0), from the local copy of the server files (H: gefs_job/out), MD5-checked against the
             transfer manifest
Every extraction is first checked on the start 2007-06-29, whose fields came from the server caches
(figs_data/P1_samples_huaiup.npz). Downloaded data: run with python -I."""
import datetime as dt
import hashlib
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
GEFS = os.path.join(RAW, "gefs_job", "out")
MANIFEST = os.path.join(RAW, "gefs_r2_incoming", "gefs_r2_manifest.txt")
D0, T_CACHE, SMOOTH = dt.date(1961, 1, 1), 20088, 15      # 1961-01-01 .. 2015-12-31
T_TRAIN = int(T_CACHE * 0.7)


def doy_index(date):
    d = date.timetuple().tm_yday - 1
    leap = (date.year % 4 == 0 and date.year % 100 != 0) or date.year % 400 == 0
    return d - 1 if (leap and d >= 59) else d


class Gauge:
    def __init__(self, lat, lon):
        man = json.load(open(os.path.join(CN, "manifest.json")))
        self.X = np.memmap(os.path.join(CN, "X_cells.dat"), dtype=np.float32, mode="r",
                           shape=(man["T"], man["C"], man["N_cells"]))
        c = np.load(os.path.join(CN, "cells.npz"))
        key = {(round(float(a), 3), round(float(b), 3)): k for k, (a, b) in enumerate(zip(c["lat"], c["lon"]))}
        self.idx = np.array([[key.get((round(float(a), 3), round(float(b), 3)), -1) for b in lon] for a in lat])

    def field(self, day):
        t = (day - D0).days
        out = np.full((3,) + self.idx.shape, np.nan, dtype=np.float32)
        ok = self.idx >= 0
        out[:, ok] = np.asarray(self.X[t])[:, self.idx[ok]]
        return out


class Q850:
    """Standardized anomaly of ERA5 q850 on the regional box, as the caches hold it."""

    def __init__(self, box_lat, box_lon):
        ref = dt.date(1960, 1, 1)
        rows, F = None, []
        doy = []
        for year in range(1961, 2016):
            with h5py.File(os.path.join(ERA, f"ERA5_WB2_1p5deg_00UTC_{year}.nc"), "r") as f:
                la, lo = f["latitude"][:].astype(float), f["longitude"][:].astype(float)
                if rows is None:
                    rows = [int(np.argmin(np.abs(la - v))) for v in box_lat]
                    cols = [int(np.argmin(np.abs(lo - v))) for v in box_lon]
                    assert np.allclose(la[rows], box_lat) and np.allclose(lo[cols], box_lon)
                t = f["time"][:].astype(int)
                q = f["specific_humidity_850"][:][:, rows][:, :, cols].astype(np.float64)
            days = [ref + dt.timedelta(days=int(k)) for k in t]
            F.append(q)
            doy += [doy_index(d) for d in days]
            if year == 1961:
                self.first = days[0]
        self.F, self.doy = np.concatenate(F), np.array(doy)
        assert self.first == D0 and len(self.F) == T_CACHE
        x, n_tr = self.F, T_TRAIN
        s = np.zeros((365,) + x.shape[1:])
        n = np.zeros(365)
        np.add.at(s, self.doy[:n_tr], x[:n_tr])
        np.add.at(n, self.doy[:n_tr], 1.0)
        s_sm, n_sm = np.zeros_like(s), np.zeros_like(n)
        for o in range(-SMOOTH, SMOOTH + 1):
            s_sm += np.roll(s, -o, axis=0)
            n_sm += np.roll(n, -o)
        self.clim = s_sm / n_sm[:, None, None]
        a = x[:n_tr] - self.clim[self.doy[:n_tr]]
        self.sd = np.sqrt((a ** 2).mean(axis=0))

    def anomaly(self, day):
        t = (day - D0).days
        return ((self.F[t] - self.clim[self.doy[t]]) / self.sd).astype(np.float32), self.F[t].astype(np.float32)


def gefs(init):
    rel = f"out/{init.year}/gefs_{init:%Y%m%d}.npz"
    want = {ln.split()[2]: ln.split()[0] for ln in open(MANIFEST, encoding="utf-8") if len(ln.split()) >= 3}
    p = os.path.join(GEFS, str(init.year), f"gefs_{init:%Y%m%d}.npz")
    md5 = hashlib.md5(open(p, "rb").read()).hexdigest()
    assert want.get(rel) == md5, (rel, md5, want.get(rel))
    z = np.load(p)
    assert list(z["channels"])[0] == "precip" and str(z["init"]) == f"{init:%Y-%m-%d}"
    return z["x"][0, 0].astype(np.float32), z["lat"].astype(float), z["lon"].astype(float)


def main():
    p1 = np.load(os.path.join(DATA, "P1_samples_huaiup.npz"))
    lat, lon, mask = p1["lat"].astype(float), p1["lon"].astype(float), p1["mask"].astype(bool)
    G = Gauge(lat, lon)
    Q = Q850(p1["rea_lat"].astype(float), p1["rea_lon"].astype(float))
    check = dt.date(2007, 6, 28)                                  # day t0-1 of the server sample
    g = G.field(check)
    dg = np.nanmax(np.abs(g[0][mask] - p1["gauge_last"][0][mask]))
    qa, _ = Q.anomaly(check)
    dq = np.nanmax(np.abs(qa - p1["rea_box"][3].astype(np.float32)))
    pr, la_g, lo_g = gefs(check)
    dp = np.nanmax(np.abs(pr - p1["nwp_box"][0].astype(np.float32)))
    print(f"check 2007-06-28: gauge max |diff| {dg:.4f} mm, q850 anomaly max |diff| {dq:.4f}, GEFS precip max |diff| {dp:.4f}")
    assert dg < 1e-3 and dq < 0.02 and dp < 0.1
    day = dt.date(2000, 6, 1)                                     # day t0-1 of the running example
    g = G.field(day)
    qa, qraw = Q.anomaly(day)
    pr, la_g, lo_g = gefs(day)
    out = dict(start="2000-06-02", issue_day="2000-06-01", lat=lat, lon=lon, mask=mask, gauge=g,
               rea_lat=p1["rea_lat"], rea_lon=p1["rea_lon"], rea_q850=qa, rea_q850_raw=qraw,
               nwp_lat=la_g, nwp_lon=lo_g, nwp_pr=pr, terrain=p1["terrain"][0], basin_wangjiaba=p1["basin_wangjiaba"])
    np.savez_compressed(os.path.join(DATA, "system_sample_huaiup_20000602.npz"), **out)
    print("gauge P grid mean %.1f mm, max %.1f; q850 anomaly %.2f..%.2f; GEFS lead-1 precip max %.1f mm"
          % (np.nanmean(g[0][mask]), np.nanmax(g[0][mask]), qa.min(), qa.max(), np.nanmax(pr)))
    print("written figs_data/system_sample_huaiup_20000602.npz")


if __name__ == "__main__":
    sys.exit(main())
