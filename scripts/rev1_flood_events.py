"""Revision R3/R4 (paper A review): flood events and warnings from the per-start flow forecasts of flow_lstm.py.

Input: <out>_pred.npz of flow_lstm.py (t0, y_log [N, P] observed log flow of each start's window, log_<source> [N, P])
and the gauge's flow dataset (--flow_dir, for the warning threshold on the fit span only).
  events    independent floods of the daily observed series of the evaluated span: peaks above the warning flow,
            at least --sep days apart, largest first, with forecasts issued 1..11 days before the peak
  per event and source, for every start issued 0..10 days before the peak (the peak then lies at lead 1..11):
            peak ratio = largest forecast flow within [peak-5, peak+10] / observed peak
            timing     = day of that forecast maximum - day of the observed peak (days; negative = early)
            volume     = forecast / observed flow volume over the same days - 1
            (one trajectory per start: curves are never stitched across starts)
  warnings  warning flow = the --q_pct percentile of daily flow over the fit span (no official warning level is used);
            per lead group: POD, FAR, CSI of exceedance over all evaluated start-days; per event: the earliest issue,
            in days before the first observed exceedance, of a start whose forecast exceeds the warning flow within +-2 d
Starts lie three days apart, so lead times are resolved to three days.

  python -I scripts/rev1_flood_events.py --pred FLOW_test_bantai_pred.npz --flow_dir runoff_bantai --fit_end 1999-06-30 \
      --sources gefs,nogefs,obs --out EVENTS_test_bantai.json
"""
import argparse
import datetime as dt
import json
import os

import numpy as np

D0 = dt.date(1961, 1, 1)
GROUPS = {"d1": (1, 1), "d2-3": (2, 3), "d4-7": (4, 7), "d8-15": (8, 15)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--flow_dir", required=True)
    ap.add_argument("--fit_end", default="1999-06-30", help="last day of the fit span (warning flow from days before it)")
    ap.add_argument("--sources", default="gefs,nogefs,obs")
    ap.add_argument("--q_pct", type=float, default=99.0)
    ap.add_argument("--sep", type=int, default=15)
    ap.add_argument("--max_events", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = np.load(a.pred)
    t0, ylog = p["t0"].astype(int), p["y_log"]
    N, P = ylog.shape
    srcs = [s for s in a.sources.split(",") if f"log_{s}" in p.files]
    fc = {s: np.exp(p[f"log_{s}"]) for s in srcs}
    # daily observed flow over the evaluated span, from the windows of all starts
    d0, d1 = int(t0.min()), int(t0.max()) + P
    qobs = np.full(d1 - d0, np.nan)
    for i, t in enumerate(t0):
        qobs[t - d0:t - d0 + P] = np.exp(ylog[i])
    # warning flow from the fit span of the gauge record
    man = json.load(open(os.path.join(a.flow_dir, "manifest.json"), encoding="utf-8"))
    TF = int(man["T"])
    F = np.memmap(os.path.join(a.flow_dir, "X_cells.dat"), mode="r", dtype=np.float32,
                  shape=(TF, int(man["C"]), int(man["N_cells"])))
    lq = np.asarray(F[:, man["variables"].index("logq_m3s"), 0], dtype=np.float64)
    off = (dt.date.fromisoformat(man["time_start"]) - D0).days
    fit_end = (dt.date.fromisoformat(a.fit_end) - D0).days
    qfit = np.exp(lq[: max(0, fit_end - off + 1)])
    qfit = qfit[np.isfinite(qfit)]
    qwarn = float(np.percentile(qfit, a.q_pct))
    pos = {int(t): i for i, t in enumerate(t0)}

    # ---- contingency of warning-flow exceedance by lead group, every start and lead day
    cont = {}
    obs_ex = np.stack([qobs[t - d0:t - d0 + P] > qwarn for t in t0])
    for s in srcs:
        fex = fc[s] > qwarn
        cont[s] = {}
        for g, (k0, k1) in GROUPS.items():
            o, f = obs_ex[:, k0 - 1:k1], fex[:, k0 - 1:k1]
            hit, miss, fa = int((o & f).sum()), int((o & ~f).sum()), int((~o & f).sum())
            cont[s][g] = {"obs_exceed_days": hit + miss, "pod": round(hit / max(hit + miss, 1), 3),
                          "far": round(fa / max(hit + fa, 1), 3), "csi": round(hit / max(hit + miss + fa, 1), 3)}

    # ---- independent flood events
    order = np.argsort(-np.nan_to_num(qobs, nan=-1))
    events = []
    for j in order:
        if not np.isfinite(qobs[j]) or qobs[j] <= qwarn or len(events) >= a.max_events:
            break
        day = d0 + int(j)
        if any(abs(day - e) < a.sep for e in events):
            continue
        if not np.isfinite(qobs[j - 1:j + 2]).all() or qobs[j] < np.nanmax(qobs[max(0, j - 3):j + 4]):
            continue
        if not any(1 <= day - t + 1 <= 11 for t in t0):
            continue
        events.append(day)
    ev_out = []
    agg = {s: {"1-3": [], "4-7": [], "8-11": []} for s in srcs}
    for day in events:
        j = day - d0
        on = j
        while on - 1 >= 0 and np.isfinite(qobs[on - 1]) and qobs[on - 1] > qwarn:
            on -= 1                                                            # first day above the warning flow
        rec = {"peak_date": (D0 + dt.timedelta(days=day)).isoformat(), "obs_peak": round(float(qobs[j]), 1),
               "onset_date": (D0 + dt.timedelta(days=d0 + on)).isoformat(), "by_start": {}, "earliest_warning": {}}
        for s in srcs:
            rows = []
            for t in t0[(t0 <= day) & (t0 >= day - 10)]:
                i = pos[int(t)]
                w = np.arange(max(day - 5, t), min(day + 10, t + P - 1) + 1)
                f_, o_ = fc[s][i, w - t], qobs[w - d0]
                k = int(np.argmax(f_))
                lead = day - int(t) + 1
                r = {"start": (D0 + dt.timedelta(days=int(t))).isoformat(), "peak_lead": lead,
                     "peak_ratio": round(float(f_[k] / qobs[j]), 3), "timing_days": int(w[k] - day),
                     "volume_err": round(float(f_.sum() / o_.sum() - 1), 3)}
                rows.append(r)
                cls = "1-3" if lead <= 3 else ("4-7" if lead <= 7 else "8-11")
                agg[s][cls].append(r)
            rec["by_start"][s] = rows
            onset = d0 + on
            warn = None
            for t in sorted(t0[(t0 <= onset) & (t0 >= onset - 15)]):
                i = pos[int(t)]
                w = np.arange(max(onset - 2, t), min(onset + 2, t + P - 1) + 1)
                if (fc[s][i, w - t] > qwarn).any():
                    warn = onset - int(t) + 1
                    break
            rec["earliest_warning"][s] = warn                                 # lead of the onset day; None = missed
        ev_out.append(rec)
    summary = {}
    for s in srcs:
        summary[s] = {}
        for cls, rows in agg[s].items():
            if not rows:
                continue
            pr = np.array([r["peak_ratio"] for r in rows])
            tm = np.array([r["timing_days"] for r in rows])
            vo = np.array([r["volume_err"] for r in rows])
            summary[s][cls] = {"n": len(rows), "peak_ratio_median": round(float(np.median(pr)), 3),
                               "abs_peak_err_median": round(float(np.median(np.abs(pr - 1))), 3),
                               "timing_median": round(float(np.median(tm)), 1),
                               "abs_timing_median": round(float(np.median(np.abs(tm))), 1),
                               "volume_err_median": round(float(np.median(vo)), 3),
                               "abs_volume_err_median": round(float(np.median(np.abs(vo))), 3)}
        warns = [e["earliest_warning"][s] for e in ev_out]
        summary[s]["warnings"] = {"events": len(warns), "missed": int(sum(w is None for w in warns)),
                                  "earliest_lead_median": (float(np.median([w for w in warns if w is not None]))
                                                           if any(w is not None for w in warns) else None)}
    res = {"pred": os.path.basename(a.pred), "warning_flow_m3s": round(qwarn, 1), "q_pct": a.q_pct, "threshold_before": a.fit_end,
           "span": [(D0 + dt.timedelta(days=d0)).isoformat(), (D0 + dt.timedelta(days=d1 - 1)).isoformat()],
           "contingency": cont, "summary": summary, "events": ev_out}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{os.path.basename(a.pred)}: warning flow {qwarn:.0f} m3/s ({a.q_pct:g}th pct of the fit span); {len(ev_out)} events")
    for s in srcs:
        line = " | ".join(f"{c}: peak {v['peak_ratio_median']:.2f} t {v['timing_median']:+.0f}d vol {v['volume_err_median']:+.2f}"
                          for c, v in summary[s].items() if c != "warnings")
        w = summary[s]["warnings"]
        print(f"  {s:7s} {line} | warn missed {w['missed']}/{w['events']}, earliest {w['earliest_lead_median']} d | CSI "
              + " ".join(f"{g} {cont[s][g]['csi']:.2f}" for g in GROUPS))


if __name__ == "__main__":
    main()
