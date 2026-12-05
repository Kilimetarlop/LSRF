"""Supplementary tables and the key numbers of the paper-A revision, read from the result files (validation span; the
test-period flood events are the descriptive fifth look). Missing results are skipped, so this runs as results arrive.
  results/  ORDER_<g>.json, ORDERn_<g>.json, EA3_<g>.npz, EA3n_<g>.npz, DENSE_val_<g>.json, FLOW_val_<st>.json,
            EVENTS_val_<st>.json, EVENTS_test_<st>.json      (copied from the server, or computed locally)
Writes paper/tgrs/supplement/tab_*.tex (one value per cell, LSRF and each best value in bold) and
results/rev1/key_numbers.json with the numbers quoted in the main text."""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "results", "rev1")
OUT = os.path.join(ROOT, "paper", "tgrs", "supplement")
PUB = os.path.join(ROOT, "paper", "tgrs", "figs_data", "fusion")
os.makedirs(OUT, exist_ok=True)
GRIDS = ["hjbasin", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
NAMES = {"hjbasin": "Danjiangkou basin", "hanjiang": "Hanjiang", "huaihe": "Huaihe", "huaiup": "Upper Huaihe",
         "xijiang": "Xijiang", "loess": "Loess Plateau", "minjiang": "Minjiang", "songhua": "Songhua"}
STATIONS = [("baihe", "Baihe"), ("wangjiaba", "Wangjiaba"), ("bantai", "Bantai"), ("lutaizi", "Lutaizi")]
FORC = [("gefs", "\\textbf{LSRF}"), ("smos", "Stacked MOS"), ("bc", "Bias-corrected GEFS"), ("raw", "Raw GEFS"),
        ("nogefs", "No forecast model")]
LEADS = [("d1", "Day 1"), ("d2-3", "Days 2--3"), ("d4-7", "Days 4--7"), ("d8-15", "Days 8--15")]
KEY = {}


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    return np.load(p) if p.endswith(".npz") else json.load(open(p, encoding="utf-8"))


def num(x, nd=1, plus=False):
    """Number with a typeset minus (and plus) sign."""
    s = f"{abs(x):.{nd}f}"
    if float(s) == 0:
        return s
    return ("$-$" if x < 0 else "$+$" if plus else "") + s


def bold_best(cells, vals, better):
    """Bold every cell whose value ties the best one; better(v) gives the score to minimize; None values are skipped."""
    ok = [better(v) for v in vals if v is not None]
    if not ok:
        return cells
    b = min(ok)
    return [f"\\textbf{{{c}}}" if v is not None and abs(better(v) - b) < 1e-9 else c for c, v in zip(cells, vals)]


def table(path, caption, label, head, rows, align, note="", wide=False):
    """head: list of header rows; each row is a list of str or (text, span); spans get a cmidrule underneath."""
    env = "table*" if wide else "table"
    n = len(align.replace("@{}", ""))
    lines = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\footnotesize",
             "\\setlength{\\tabcolsep}{3.5pt}", f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", "\\toprule"]
    for hr in head:
        cells, rules, col = [], [], 1
        for c in hr:
            text, span = (c, 1) if isinstance(c, str) else c
            cells.append(text if span == 1 else f"\\multicolumn{{{span}}}{{c}}{{{text}}}")
            if span > 1:
                rules.append(f"\\cmidrule(lr){{{col}-{col + span - 1}}}")
            col += span
        lines.append(" & ".join(cells) + " \\\\" + (" " + " ".join(rules) if rules else ""))
    lines.append("\\midrule")
    for r in rows:
        if isinstance(r, str) and r.startswith("\\"):
            lines.append(r)
        elif isinstance(r, str):  # group header row
            lines.append(f"\\multicolumn{{{n}}}{{@{{}}l}}{{\\textit{{{r}}}}} \\\\")
        else:
            lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if note:
        w = "0.95\\textwidth" if wide else "0.95\\columnwidth"
        lines += [f"\\par\\smallskip\\parbox{{{w}}}{{\\scriptsize {note}}}"]
    lines += [f"\\end{{{env}}}", ""]
    open(os.path.join(OUT, path), "w", encoding="utf-8").write("\n".join(lines))


def shares(Z, key, s0, s1):
    v = np.clip(np.array([z[key][:, s0:s1].mean(axis=(1, 2)) for z in Z]), 0, None)
    return (v / v.sum(1, keepdims=True)).mean(0)


# ---- reproduction of the published validation scores
rows, diffs = [], []
for g in GRIDS:
    d, pub = load(f"DENSE_val_{g}.json"), os.path.join(PUB, f"DENSE_val_{g}.json")
    if d is None or not os.path.exists(pub):
        continue
    a = d["results"]["simple_terrain.npz"]["mse"]
    b = json.load(open(pub))["results"]["simple_terrain.npz"]["mse"]
    rows.append([NAMES[g], f"{b['d1']:.4f}", f"{a['d1']:.4f}", f"{b['d1-15']:.4f}", f"{a['d1-15']:.4f}",
                 num(1e3 * (a["d1-15"] - b["d1-15"]), 1, plus=True)])
    diffs.append(a["d1-15"] - b["d1-15"])
if rows:
    table("tab_repro.tex", "Published and Rebuilt Validation MSE of LSRF", "tab:repro",
          [["", ("Day 1", 2), ("Days 1--15", 3)], ["Grid", "Paper", "Rebuilt", "Paper", "Rebuilt", "Change ($10^{-3}$)"]],
          rows, "lrrrrr",
          note="MSE of the standardized variables. The rebuilt stack repeats every step from the archived data and code on "
               "a new server; the tolerance set before rebuilding is 0.002 over days 1 to 15.")
    KEY["repro_max_abs_d1-15"] = round(max(abs(x) for x in diffs), 5)
    KEY["repro_n"] = len(diffs)

# ---- R1 latency and R6 horizon of the reanalysis term
rows_l, rows_k, lead_gain, ret, ret_term, k15d, k15_kept_d1, lat_full = [], [], [], [], [], [], [], []
for g in GRIDS:
    o = load(f"ORDER_{g}.json")
    if o is None:
        continue
    r = o["results"]
    cells = [NAMES[g]]
    for grp in ("d1", "d2-3"):          # gain (5) of the reanalysis term over the observation term, timely and late
        t, l_ = r["base_re"]["contrib_re"][grp], r["lag5_re"]["contrib_re"][grp]
        kept = l_ / t if t > 1e-4 else None
        cells += [num(1e3 * t), num(1e3 * l_), "--" if kept is None else num(100 * kept, 0)]
        ret.append((g, grp, kept))
        if grp == "d1":
            ret_term.append(kept)
    vr = r["lag5"]["vs_ref"]["d1"]       # LSRF built on the late term, decoder refitted, minus LSRF
    cells += [num(1e3 * vr["diff"], 1, plus=True), f"[{num(1e3 * vr['ci95'][0], 1)}, {num(1e3 * vr['ci95'][1], 1)}]"]
    lat_full.append(vr)
    rows_l.append(cells)
    kr = r["k15_re"]["contrib_re_lead"]
    tb = r["base_re"]["contrib_re"]["d1"]
    lead_gain.append(kr)
    k15_kept_d1.append(kr[0] / tb if tb > 1e-4 else None)
    vr = r["k15"]["vs_ref"]["d8-15"]
    k15d.append(vr)
    rows_k.append([NAMES[g]] + [num(1e3 * kr[k], 2) for k in (0, 1, 2, 4, 6, 7, 9, 11, 14)]
                  + [num(1e3 * vr["diff"], 2, plus=True), f"[{num(1e3 * vr['ci95'][0], 2)}, {num(1e3 * vr['ci95'][1], 2)}]"])
if rows_l:
    table("tab_latency.tex", "Reanalysis Term Fed ERA5 Five Days Late", "tab:latency",
          [["", ("Gain of the term on day 1", 3), ("Gain of the term on days 2--3", 3), ("LSRF on day 1", 2)],
           ["Grid"] + ["Timely", "Late", "Kept (\\%)"] * 2 + ["Change", "95\\% interval"]], rows_l, "l" + "r" * 8,
          wide=True,
          note="Gain (5) in MSE ($10^{-3}$): MSE of the climatology and observation term minus that with the "
               "reanalysis term added, the term fitted on ERA5 of the issue time (timely) or five days earlier (late). "
               "Kept: late gain as a share of the timely one, shown where the timely gain exceeds $10^{-4}$. Change: MSE "
               "of LSRF built on the late term, decoder refitted, minus that of LSRF ($10^{-3}$), with its moving-block "
               "bootstrap interval.")
    k1 = [x[2] for x in ret if x[1] == "d1" and x[2] is not None]
    k23 = [x[2] for x in ret if x[1] == "d2-3" and x[2] is not None]
    KEY["latency_kept_d1_range"] = [round(100 * min(k1), 1), round(100 * max(k1), 1)]
    KEY["latency_kept_d1_mean"] = round(100 * float(np.mean(k1)), 1)
    if k23:
        KEY["latency_kept_d23_range"] = [round(100 * min(k23), 1), round(100 * max(k23), 1)]
    kt = [x for x in ret_term if x is not None]
    KEY["latency_term_kept_d1_range"] = [round(100 * min(kt), 1), round(100 * max(kt), 1)]
    KEY["latency_lsrf_d1_change_e3"] = [round(1e3 * v["diff"], 2) for v in lat_full]
    KEY["latency_lsrf_d1_worse_beyond_ci"] = sum(v["ci95"][0] > 0 for v in lat_full)
    table("tab_horizon.tex", "Reanalysis Term With 15 Leads", "tab:horizon",
          [["", ("Gain over the observation term at lead $k$ ($10^{-3}$)", 9), ("LSRF on days 8--15", 2)],
           ["Grid", "1", "2", "3", "5", "7", "8", "10", "12", "15", "Change", "95\\% interval"]],
          rows_k, "l" + "r" * 11, wide=True,
          note="Gain: MSE of the observation term minus that of the observation and 15-lead reanalysis terms. Change: MSE "
               "of LSRF built on the 15-lead term, decoder refitted, minus that of LSRF ($10^{-3}$), with its "
               "moving-block bootstrap interval.")
    lg = np.array(lead_gain)
    KEY["k15_gain_mean_by_lead_e3"] = [round(1e3 * x, 3) for x in lg.mean(0)]
    KEY["k15_gain_max_beyond7_e3"] = round(1e3 * float(lg[:, 7:].max()), 3)
    KEY["k15_gain_d1_mean_e3"] = round(1e3 * float(lg[:, 0].mean()), 3)
    KEY["k15_d8-15_diff_e3"] = [round(1e3 * v["diff"], 3) for v in k15d]
    KEY["k15_d8-15_significant_better"] = sum(v["ci95"][1] < 0 for v in k15d)
    kk = [x for x in k15_kept_d1 if x is not None]
    if kk:
        KEY["k15_d1_kept_range"] = [round(100 * min(kk), 1), round(100 * max(kk), 1)]
        KEY["k15_d1_kept_mean"] = round(100 * float(np.mean(kk)), 1)

# ---- R5: attribution in the stacking order with the post hoc groups, and the refit without ERA5 components
Z = [load(f"EA3_{g}.npz") for g in GRIDS]
Zn = [load(f"EA3n_{g}.npz") for g in GRIDS]
if all(z is not None for z in Z):
    rows = []
    groups = [("ERA5 components counted as observations", Z, "", (("seq", "Stacking order"),)),
              ("ERA5 components counted as reanalysis", Z, "",
               (("seq_g", "Stacking order"), ("pi", "Permutation importance"), ("shap", "Shapley values")))]
    if all(z is not None for z in Zn):
        groups.append(("Refitted without the ERA5 components", Zn, "noPC_",
                       (("seq", "Stacking order"), ("pi", "Permutation importance"), ("shap", "Shapley values"))))
    for head, ZZ, pre, items in groups:
        rows.append(head)
        for key, lab in items:
            s1, s8 = shares(ZZ, key, 0, 1), shares(ZZ, key, 7, 15)
            rows.append([lab] + [num(100 * x, 0) for x in s1] + [num(100 * x, 0) for x in s8])
            KEY[f"{pre}share_{key}_d1"] = [round(100 * x, 3) for x in s1]
            KEY[f"{pre}share_{key}_d8-15"] = [round(100 * x, 3) for x in s8]
    table("tab_attr.tex", "Shares of the Gain Over Climatology (\\%), Mean of Eight Grids", "tab:attr",
          [["", ("Day 1", 3), ("Days 8--15", 3)],
           ["Attribution", "Obs.", "Rea.", "Model", "Obs.", "Rea.", "Model"]], rows, "lrrrrrr",
          note="Obs.: gauge observations; Rea.: reanalysis; Model: forecast model. The observation term reads principal "
               "components of national gauge anomalies and of ERA5 fields; the paper counts the ERA5 components as "
               "observations, as the stacking order fits them, and the post hoc methods count them as reanalysis, as "
               "their input groups hold them. Each grid's shares are clipped at zero and normalized before the mean.")

# ---- R6 trust and skill at a fixed lead group (local)
ts = json.load(open(os.path.join(ROOT, "paper", "tgrs", "figs_data", "analysis", "trust_vs_skill_fixed_lead.json")))
rows = []
for g, gn in LEADS + [("within_lead", "Pooled")]:
    cells = [gn]
    for v in ("P", "T", "W"):
        rho, p = ts[f"{v}_{g}"][:2]
        cells += [num(rho, 2, plus=True), "$<$0.001" if p < 0.001 else f"{p:.3f}"]
    rows.append(cells)
table("tab_trust.tex", "Trust Against Skill Across the Eight Grids Within a Lead Group", "tab:trust",
      [["", ("Precipitation", 2), ("Temperature", 2), ("Wind speed", 2)],
       ["Lead group", "$\\rho$", "$p$", "$\\rho$", "$p$", "$\\rho$", "$p$"]], rows, "lrrrrrr",
      note="$\\rho$: Spearman correlation over the eight grids between the decoder trust $\\gamma_{k,v}$ and the TCC of "
           "model-only MOS, both averaged over the lead group. Pooled: the four lead groups after removing each group's "
           "mean, 32 points.")

# ---- R4 streamflow with the same LSTM under each forcing (validation)
rows_f, rows_n, flow_key = [], [], {}
for st, nm in STATIONS:
    fl = load(f"FLOW_val_{st}.json")
    if fl is None:
        continue
    rows_f.append(nm)
    rows_n.append(nm)
    fz = load(f"FLOW_val_{st}_forcing.npz")        # basin-mean forcing of every start: (starts, leads, precip/temp)
    sd_key = {}
    for g, gn in LEADS:
        vals = [fl["forcing"][s][g]["precip"]["rmse"] for s, _ in FORC]
        cells = [gn] + bold_best([f"{v:.2f}" for v in vals], [round(v, 2) for v in vals], lambda v: v)
        if fz is not None:                         # rain variability kept: SD over starts and leads / observed SD
            k0, k1 = {"d1": (0, 1), "d2-3": (1, 3), "d4-7": (3, 7), "d8-15": (7, 15)}[g]
            o = fz["obs"][:, k0:k1, 0].ravel()
            sd = [float(fz[f"f_{s}"][:, k0:k1, 0].ravel().std() / o.std()) for s, _ in FORC]
            cells += bold_best([num(100 * v, 0) for v in sd], [round(100 * v) for v in sd], lambda v: abs(v - 100))
            sd_key[g] = {s: round(100 * v, 1) for (s, _), v in zip(FORC, sd)}
        else:
            cells += ["--"] * len(FORC)
        rows_f.append(cells)
    for g, gn in LEADS + [("d16-30", "Days 16--30")]:
        vals = [fl["results"][s][g]["nse"] for s, _ in FORC]
        b = fl["bootstrap"]
        p_s = b.get("gefs - smos", {}).get(g, {}).get("p_not_better")
        p_r = b.get("gefs - raw", {}).get(g, {}).get("p_not_better")
        rows_n.append([gn, f"{fl['results']['obs'][g]['nse']:.3f}"]
                      + bold_best([num(v, 3) for v in vals], [round(v, 3) for v in vals], lambda v: -v)
                      + ["--" if p_s is None else f"{p_s:.3f}", "--" if p_r is None else f"{p_r:.3f}"])
    flow_key[st] = {g: {s: fl["results"][s][g]["nse"] for s in ("obs", "gefs", "smos", "bc", "raw", "nogefs")}
                    for g in ("d1", "d2-3", "d4-7", "d8-15", "d16-30")}
    flow_key[st]["p_gefs_vs_smos_d4-7"] = fl["bootstrap"].get("gefs - smos", {}).get("d4-7", {}).get("p_not_better")
    flow_key[st]["p_gefs_vs_raw_d4-7"] = fl["bootstrap"].get("gefs - raw", {}).get("d4-7", {}).get("p_not_better")
    flow_key[st]["rain_rmse"] = {g: {s: fl["forcing"][s][g]["precip"]["rmse"] for s, _ in FORC} for g, _ in LEADS}
    flow_key[st]["rain_sd_pct"] = sd_key
if rows_f:
    short = {"gefs": "\\textbf{LSRF}", "smos": "MOS", "bc": "BC", "raw": "Raw", "nogefs": "No GEFS"}
    table("tab_forcing.tex", "Basin Precipitation of Each Forcing", "tab:forcing",
          [["", ("RMSE (mm d$^{-1}$)", 5), ("Standard deviation (\\% of observed)", 5)],
           ["Lead"] + [short[s] for s, _ in FORC] * 2], rows_f, "l" + "r" * 10, wide=True,
          note="Basin-mean daily precipitation of each forcing against CN05.1 over each gauge's catchment. RMSE is averaged "
               "over the leads of the group; the standard deviation is taken over the starts and leads of the group. MOS: "
               "stacked MOS; BC: bias-corrected GEFS; Raw: raw GEFS; No GEFS: the forcing without the forecast model. Raw and "
               "bias-corrected GEFS are the forecast itself over leads 1 to 15; stacked MOS and LSRF add their corrections "
               "to the climatology, observation term, and reanalysis term, which alone form the forcing without the "
               "forecast model. Beyond lead 15 every forcing is the climatology plus the observation term.")
    table("tab_flownse.tex", "NSE of Daily Flow From the Same LSTM Under Each Forcing", "tab:flownse",
          [["", "", ("Forecast forcing", 5), ("$p$ of no gain over", 2)],
           ["Lead", "Observed"] + [n for _, n in FORC] + ["Stacked MOS", "Raw GEFS"]], rows_n, "lrrrrrrrr", wide=True,
          note="One perfect-prognosis LSTM, six seeds, the same starts and flow history; only the forcing changes. "
               "Observed forcing bounds the skill. $p$: one-sided moving-block bootstrap of the flow MSE difference.")
    KEY["flow_val"] = flow_key

# ---- R3 flood events: test (descriptive fifth look) and validation
for split in ("test", "val"):
    rows, ev_key = [], {}
    for st, nm in STATIONS:
        e = load(f"EVENTS_{split}_{st}.json")
        if e is None or not e["events"]:
            continue
        srcs = [s for s in ("gefs", "smos", "bc", "raw", "nogefs") if s in e["summary"]]
        rows.append(f"{nm} ({len(e['events'])} floods)")
        cols = {s: [] for s in srcs + ["obs"]}
        vals = {s: [] for s in srcs + ["obs"]}
        for s in cols:
            if s not in e["summary"]:
                continue
            sm = e["summary"][s]
            for c in ("1-3", "4-7"):
                x = sm.get(c)
                if x:
                    v3 = [100 * x["peak_ratio_median"], x["timing_median"], 100 * x["volume_err_median"]]
                    cols[s] += [num(v3[0], 0), num(v3[1], 0, plus=True), num(v3[2], 0, plus=True)]
                    vals[s] += v3
                else:
                    cols[s] += ["--"] * 3
                    vals[s] += [None] * 3
            w = sm["warnings"]
            cols[s] += [f"{w['missed']}/{w['events']}",
                        "--" if w["earliest_lead_median"] is None else num(w["earliest_lead_median"], 0)]
            vals[s] += [w["missed"], w["earliest_lead_median"]]
            for g in ("d2-3", "d4-7"):                     # exceedance skill over every start and lead day of the group
                c = e["contingency"][s][g]
                cols[s].append("--" if c["obs_exceed_days"] == 0 else f"{c['csi']:.2f}")
                vals[s].append(None if c["obs_exceed_days"] == 0 else c["csi"])
        crit = [lambda v: abs(v - 100), abs, abs] * 2 + [lambda v: v, lambda v: -v, lambda v: -v, lambda v: -v]
        for j in range(10):  # bold the best forecast forcing per column; observed forcing is the bound, not a rival
            cj = bold_best([cols[s][j] for s in srcs], [vals[s][j] for s in srcs], crit[j])
            for s, c in zip(srcs, cj):
                cols[s][j] = c
        for s in srcs:
            rows.append([dict(FORC)[s]] + cols[s])
        if "obs" in e["summary"]:
            rows.append(["Observed forcing"] + cols["obs"])
        ev_key[st] = {s: e["summary"][s] for s in e["summary"]}
    none = [nm for st, nm in STATIONS
            if load(f"EVENTS_{split}_{st}.json") is not None and not load(f"EVENTS_{split}_{st}.json")["events"]]
    if rows:
        table(f"tab_events_{split}.tex", ("Test-Period" if split == "test" else "Validation")
              + " Flood Events Above the Warning Flow",
              f"tab:events_{split}",
              [["", ("Peak at lead 1--3", 3), ("Peak at lead 4--7", 3), ("Warning", 4)],
               ["Forcing", "Peak (\\%)", "Timing (d)", "Volume (\\%)", "Peak (\\%)", "Timing (d)", "Volume (\\%)",
                "Missed", "Earliest (d)", "CSI 2--3", "CSI 4--7"]], rows, "l" + "r" * 10, wide=True,
              note="Floods: independent daily peaks above the warning flow, the 99th percentile of daily flow before the "
                   "evaluated period, at least 15 days apart. For each start whose lead 1 to 7 holds a peak, one forecast "
                   "trajectory is read: peak, its largest flow within five days before to ten days after the observed "
                   "peak, as a share of that peak; timing, the day of that maximum minus the day of the peak; volume, the "
                   "relative error of the flow volume over those days; medians over starts and floods. Missed: floods "
                   "that no start warns of before the first exceedance; earliest: median days of the earliest warning; "
                   "CSI: critical success index of warning-flow exceedance over every start and lead day of days 2 to 3 "
                   "or 4 to 7, which counts false alarms. Starts lie three days apart."
                   + (f" No {' or '.join(none)} flood exceeded its warning flow." if none else ""))
        KEY[f"events_{split}"] = ev_key
json.dump(KEY, open(os.path.join(RES, "key_numbers.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in KEY.items() if not k.startswith(("events_", "flow_val"))}, indent=1))
print("tables:", sorted(os.path.basename(p) for p in glob.glob(os.path.join(OUT, "tab_*.tex"))))
