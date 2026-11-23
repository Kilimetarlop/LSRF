"""LaTeX tables (booktabs, three rules, one value per cell) generated from the result files.
Run: python make_tables.py  -> paper/tgrs/tables/*.tex"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TGRS = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TGRS, "..", ".."))
OUT = os.path.join(TGRS, "tables")
TEST4 = os.path.join(ROOT, "exp_record", "test4")
SAT = os.path.join(ROOT, "exp_record", "sat")
INTERP = os.path.join(TGRS, "figs_data", "interp")
FUSION = os.path.join(TGRS, "figs_data", "fusion")
G = ["hjbasin", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
GN = {"hjbasin": "Danjiangkou basin", "hanjiang": "Hanjiang", "huaihe": "Huaihe", "huaiup": "Upper Huaihe",
      "xijiang": "Xijiang", "loess": "Loess Plateau", "minjiang": "Minjiang", "songhua": "Songhua"}
GS = {"hjbasin": "HB", "hanjiang": "HJ", "huaihe": "HH", "huaiup": "UH", "xijiang": "XJ", "loess": "LP", "minjiang": "MJ",
      "songhua": "SH"}


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8").write(body)
    print("wrote", name)


def t_datasets():
    # fit starts of the term built on each modality, as run (figs_src/prep_system_ledger.py; identical for every grid)
    rows = [
        ("Gauge grid", "CN05.1", "stations", r"0.25\textdegree", "day ending 12 UTC", "1961--2015", "2\\,720",
         "observation term"),
        ("Reanalysis", "ERA5", "assimilation", r"1.5\textdegree", "00 UTC", "1961--2015", "13\\,655", "reanalysis term"),
        ("Forecast model", "GEFS reforecast", "ensemble mean", r"1\textdegree", "00 UTC runs", "1985--2015", "1\\,771",
         "forecast decoder"),
        ("Terrain", "GLO-90", "radar interferometry", r"3$''$", "static", "--", "--", "forecast decoder"),
    ]
    b = [r"\begin{table*}[!t]", r"\centering", r"\caption{Modalities, Grids, and Gauges}", r"\label{tab:data}",
         r"\footnotesize", r"\setlength{\tabcolsep}{2.8pt}", r"\begin{tabular}{llllllrl}", r"\toprule",
         r"Modality & Product & Sensing & Grid & Time base & Years & Fit starts & Role \\", r"\midrule"]
    b += [" & ".join(r) + r" \\" for r in rows]
    b += [r"\midrule", r"Grid & North edge & West edge & Cells & Elevation (m) & Climate & Test starts & Test end \\",
          r"\midrule"]
    grids = [("Danjiangkou basin", r"34.25\textdegree N", r"106.00\textdegree E", "167", "1014", "subtropical monsoon", "1004", "2015-12"),
             ("Hanjiang", r"34.25\textdegree N", r"106.00\textdegree E", "288", "969", "subtropical monsoon", "400", "2010-12"),
             ("Huaihe", r"34.75\textdegree N", r"113.00\textdegree E", "288", "70", "temperate--subtropical", "400", "2010-12"),
             ("Upper Huaihe", r"33.75\textdegree N", r"111.75\textdegree E", "288", "147", "temperate--subtropical", "400", "2010-12"),
             ("Xijiang", r"25.25\textdegree N", r"106.00\textdegree E", "279", "397", "south subtropical", "400", "2010-12"),
             ("Loess Plateau", r"37.75\textdegree N", r"106.00\textdegree E", "288", "1258", "semi-arid", "400", "2010-12"),
             ("Minjiang", r"31.25\textdegree N", r"102.50\textdegree E", "288", "873", "plateau edge", "400", "2010-12"),
             ("Songhua", r"47.75\textdegree N", r"124.00\textdegree E", "288", "233", "cold temperate", "400", "2010-12")]
    b += [" & ".join(r) + r" \\" for r in grids]
    b += [r"\midrule", r"Gauge & Area (km$^2$) & Area error & Share in grid & Grid & Record & Test starts & Regulation \\",
          r"\midrule"]
    gauges = [("Baihe", "59\\,115", r"$-1.6\%$", r"96.7\%", "Danjiangkou basin", "1982--2012", "631", "two reservoirs"),
              ("Wangjiaba", "30\\,630", r"$+1.9\%$", r"100\%", "Upper Huaihe", "1961--2010", "383", "--"),
              ("Bantai", "11\\,280", r"$+9.3\%$", r"100\%", "Upper Huaihe", "1961--2010", "383", "--"),
              ("Lutaizi", "88\\,630", r"$+2.2\%$", r"82\%", "Upper Huaihe", "1961--2010", "383", "--")]
    b += [" & ".join(r) + r" \\" for r in gauges]
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    write("tab_data", "\n".join(b))


def t_test():
    meth = [("none", "No forecast model"), ("pp_bc.npz", "Bias correction"), ("pp_qm.npz", "Quantile mapping"), ("pp_anen.npz", "Analog ensemble"),
            ("gonly_rb_all.npz", "Model-only MOS"), ("gefs_mos_all.npz", "Stacked MOS"), ("pp_late.npz", "Forecast blend"),
            ("unet_early_all.npz", "U-Net early"), ("unet_stack_all.npz", "U-Net stack")]
    Z = {g: json.load(open(os.path.join(TEST4, f"DENSE_test_{g}.json"))) for g in G}
    b = [r"\begin{table*}[!t]", r"\centering", r"\caption{Test-Period Comparison}",
         r"\label{tab:test}", r"\footnotesize", r"\begin{tabular}{l" + "r" * len(G) + "}", r"\toprule",
         "Leads 1--15 & " + " & ".join(GN[g] + (r"$^\dagger$" if g == "hjbasin" else "") for g in G) + r" \\", r"\midrule",
         "Starts & " + " & ".join(str(Z[g]["starts"]) for g in G) + r" \\",
         "LSRF MSE & " + " & ".join(f"{Z[g]['results']['final_all.npz']['mse']['d1-15']:.4f}" for g in G) + r" \\", r"\midrule"]
    for k, lab in meth:
        cells = []
        for g in G:
            d = Z[g]["bootstrap_vs_ref"][k]["d1-15"]
            ok = (1 - d["p_not_better"]) < 0.05 and d["diff"] > 0 and (not k.startswith("unet") or d["diff"] > 0.0018)
            cells.append(f"{d['diff']:+.4f}" if ok else r"\textit{" + f"{d['diff']:+.4f}" + "}")
        b.append(lab + " & " + " & ".join(cells) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    write("tab_test", "\n".join(b))


def t_horizons():
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Error After Each Term}", r"\label{tab:horizon}",
         r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"\multirow{2}{*}{Stack} & \multicolumn{5}{c}{Validation MSE, mean of eight grids, by days} \\", r"\cmidrule(l){2-6}",
         r" & 1 & 2--3 & 4--7 & 8--15 & 1--15 \\", r"\midrule"]
    D = [np.load(os.path.join(INTERP, f"D_{g}.npz")) for g in G]
    labs = ["Climatology", "+ persistence", "+ teleconnection", "+ reanalysis term", "+ forecast decoder"]
    sl = [(0, 1), (1, 3), (3, 7), (7, 15), (0, 15)]
    for j, lab in enumerate(labs):
        v = [np.mean([d["cum_mse"][j, a:c].mean() for d in D]) for a, c in sl]
        b.append(lab + " & " + " & ".join(f"{x:.4f}" for x in v) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_horizon", "\n".join(b))


def t_satellite():
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Satellite Inputs and Retraining Noise}",
         r"\label{tab:satellite}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"\multirow{3}{*}{Grid} & \multicolumn{6}{c}{Validation MSE difference ($\times10^{-3}$)} \\", r"\cmidrule(l){2-7}", r" & \multicolumn{2}{c}{Day 1} & \multicolumn{3}{c}{Leads 1--15, lag 1} & Leads 1--15 \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-7}",
         r" & Lag 0 & Lag 1 & Both & Moisture & Rain & New seeds \\", r"\midrule"]
    for g in G:
        s0 = json.load(open(os.path.join(SAT, f"DENSE_sat_{g}.json")))["bootstrap_vs_ref"]
        s1 = json.load(open(os.path.join(SAT, f"DENSE_sat1_{g}.json")))["bootstrap_vs_ref"]
        rp = json.load(open(os.path.join(SAT, f"DENSE_rep_{g}.json")))["bootstrap_vs_ref"]["simple_terrain.npz"]["d1-15"]["diff"]
        v = [1e3 * s0["simple_terrain_sat.npz"]["d1"]["diff"], 1e3 * s1["simple_terrain_sat1.npz"]["d1"]["diff"],
             1e3 * s1["simple_terrain_sat1.npz"]["d1-15"]["diff"], 1e3 * s1["simple_terrain_satsm1.npz"]["d1-15"]["diff"],
             1e3 * s1["simple_terrain_satpr1.npz"]["d1-15"]["diff"], -1e3 * rp]
        b.append(GN[g] + " & " + " & ".join(f"{x:+.2f}" for x in v) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_satellite", "\n".join(b))


def t_staging():
    """R15 EA1: day-1 MSE change against LSRF and the day-1 gain of the reanalysis term in each fitting variant"""
    r15 = os.path.join(ROOT, "exp_record", "r15")
    var = [("O0", "None"), ("O1g", "Synchr."), ("O4g", "Swapped"), ("O5g", "Joint")]
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Fitting Variants of the Stack}", r"\label{tab:staging}",
         r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"\multirow{2}{*}{Grid} & \multicolumn{4}{c}{Day-1 MSE minus LSRF} & "
         r"\multicolumn{2}{c}{Reanalysis gain} \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
         r" & " + " & ".join(v[1] for v in var) + r" & LSRF & Synchr. \\", r"\midrule"]
    for g in G:
        r = json.load(open(os.path.join(r15, f"EA1_{g}.json")))["results"]
        cells = [f"{1e3 * r[k]['vs_ref']['d1']['diff']:+.1f}" for k, _ in var]
        cells += [f"{1e3 * r['O1']['contrib_re']['d1']:.1f}", f"{1e3 * r['O1g']['contrib_re']['d1']:.1f}"]
        b.append(GN[g] + " & " + " & ".join(cells) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_staging", "\n".join(b))


def t_flow():
    st =[("baihe", "Baihe"), ("wangjiaba", "Wangjiaba"), ("bantai", "Bantai"), ("lutaizi", "Lutaizi")]
    grp = [("d2-3", "Days 2--3"), ("d4-7", "Days 4--7"), ("d8-15", "Days 8--15")]
    b = [r"\begin{table}[!t]", r"\centering", r"\caption{Test-Period Streamflow Skill}", r"\label{tab:flow}",
         r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"\multirow{2}{*}{Gauge} & \multirow{2}{*}{Days} & \multicolumn{3}{c}{NSE} & \multicolumn{2}{c}{KGE} & \multirow{2}{*}{$p$} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
         r" & & No model & LSRF & Observed & No model & LSRF & \\", r"\midrule"]
    grp = [(gk, gl.replace("Days ", "")) for gk, gl in grp]
    for k, (s, nm) in enumerate(st):
        z = json.load(open(os.path.join(TEST4, f"FLOW_test_{s}.json")))
        r, bt = z["results"], z["bootstrap"]["gefs - nogefs"]
        for i, (gk, gl) in enumerate(grp):
            p = bt[gk]["p_not_better"]
            ps = "$<$0.001" if p < 0.001 else f"{p:.3f}"
            b.append((nm if i == 0 else "") + f" & {gl} & {r['nogefs'][gk]['nse']:.3f} & {r['gefs'][gk]['nse']:.3f} & "
                     f"{r['obs'][gk]['nse']:.3f} & {r['nogefs'][gk]['kge']:.3f} & {r['gefs'][gk]['kge']:.3f} & {ps}" + r" \\")
        if k < len(st) - 1:
            b.append(r"\midrule")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_flow", "\n".join(b))


def t_fusion():
    files = {os.path.basename(f)[len("DENSE_val_"):-5]: f for f in glob.glob(os.path.join(FUSION, "DENSE_val_*.json"))}
    grids = [g for g in G if g in files]
    if not grids:
        return
    meth = [("fusion_early.npz", "Early"), ("fusion_middle.npz", "Middle"), ("fusion_late.npz", "Late"),
            ("fusion_gated.npz", "Gated"), ("fusion_cross.npz", "Cross-attention"), ("unet_stack_full.npz", "U-Net stack")]
    b = [r"\begin{table*}[!t]", r"\centering", r"\caption{Fusion Structures With Identical Inputs}",
         r"\label{tab:fusion}", r"\footnotesize", r"\begin{tabular}{l" + "r" * len(grids) + "}", r"\toprule",
         "Leads 1--15 & " + " & ".join(GN[g] for g in grids) + r" \\", r"\midrule"]
    Z = {g: json.load(open(files[g])) for g in grids}
    b.append("LSRF MSE & " + " & ".join(f"{Z[g]['results']['simple_terrain.npz']['mse']['d1-15']:.4f}" for g in grids) + r" \\")
    b.append(r"\midrule")
    for k, lab in meth:
        cells = []
        for g in grids:
            d = Z[g]["bootstrap_vs_ref"][k]["d1-15"]
            ok = (1 - d["p_not_better"]) < 0.05 and d["diff"] > 0.0026
            cells.append(f"{d['diff']:+.4f}" if ok else r"\textit{" + f"{d['diff']:+.4f}" + "}")
        b.append(lab + " & " + " & ".join(cells) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    write("tab_fusion", "\n".join(b))


if __name__ == "__main__":
    t_datasets()
    t_test()
    t_horizons()
    t_staging()
    t_flow()
    t_fusion()
