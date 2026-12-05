"""Server queue for the paper-A revision (reviewer comments 1-6), validation span only; no test start is read.
Writes r15/rev1_queue.txt for job_daemon.py (one job per line:
<name> [@mem=GB] [@after=a,b] [@gpu=cpu] [@done=path] <command>).

  base  the published configuration rebuilt on all eight grids (reproduction check against the paper's DENSE_val
        tables), with the decoder ensemble saved for attribution; nore = decoder fitted without the reanalysis term
  R1    reanalysis term fed ERA5 five days late (ERA5T latency); decoder refitted on it
  R4    streamflow with the same perfect-prognosis LSTM forced by raw GEFS, bias-corrected GEFS, stacked MOS, LSRF
  R5    exact gains with the post hoc groups (seq_g, no refit), and the stack refitted without the ERA5 PCs
  R6    reanalysis term with 15 output leads; daily out-of-sample errors and gains by lead
"""
import os

BASE = "/root/autodl-tmp/TimeDART"
PY = "/root/miniconda3/bin/python"
R, F, G, RES = f"{BASE}/data/regions", f"{BASE}/data/flows", "/root/autodl-tmp/gefs_r2", f"{BASE}/results/rev1"
GRIDS = ["hjbasin", "hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]
REGIONS = {"hanjiang": (34.25, 106.0), "huaihe": (34.75, 113.0), "huaiup": (33.75, 111.75), "xijiang": (25.25, 106.0),
           "loess": (37.75, 106.0), "minjiang": (31.25, 102.5), "songhua": (47.75, 124.0)}
SEEDS10 = "0,1,2,3,4,5,6,7,8,9"
lines = [f"# paper-A revision queue (validation only). Results in {RES}"]


def job(name, cmd, after=(), cpu=False, mem=3, done=""):
    tags = [name] + ([f"@gpu=cpu"] if cpu else [f"@mem={mem}"])
    if after:
        tags.append("@after=" + ",".join(after))
    if done:
        tags.append(f"@done={done}")
    lines.append(" ".join(tags) + f" cd {BASE}/code && mkdir -p {RES} && " + cmd)


def py(script, args, isolated=True):
    return f"{PY} {'-I ' if isolated else ''}scripts/{script} {args}"


# ---- setup: shared contexts linked into every grid, ERA5 boxes cut again (checksums against the local copies)
setup = [f"cd {R} && for g in {' '.join(GRIDS)}; do for f in ctx_era5.npy ctx_era5_meta.json ctx_national.npy "
         f"ctx_national_meta.json; do ln -sf {BASE}/data/shared/$f $g/$f; done; done && cd {BASE}/code"]
for g, (la, lo) in REGIONS.items():
    setup.append(py("build_region_cache.py", f"--era5_only 1 --corpus none --lat_top {la} --lon_left {lo} "
                                             f"--era5_ctx {BASE}/data/shared/ctx_era5.npy --out {R}/{g}"))
setup.append(py("crop_era5_boxes.py", f"--cache_dir {R}/hjbasin"))
setup.append(f"md5sum {R}/huaiup/ctx_era5_box.npy {R}/hjbasin/ctx_era5_box.npy > {BASE}/data/box_md5.txt && "
             f"touch {BASE}/data/setup.ok")
lines.append(f"setup @gpu=cpu @done={BASE}/data/setup.ok " + " && ".join(setup))
# GEFS starts lost with the released server (585 fit-span starts, 30 validation windows): download them again with the
# original script (PSL anonymous FTP); every job reading GEFS waits for it through the MOS job
lines.append(f"gefs_dl @gpu=cpu @done={G}/COMPLETE {PY.replace('python', 'pip')} install -q pygrib && cd {BASE}/code/gefs && "
             f"{PY} -I download_gefs_r2.py --dates_file gefs_dates_missing.txt --out_dir {G} --tmp_dir {G}_tmp --workers 6 && "
             f"test $(find {G} -name 'gefs_*.npz' | wc -l) -ge 2779 && touch {G}/COMPLETE")


def e5_jobs(g, tag, extra, clim="clim_norm_tele3.npz", after=()):
    """reanalysis term (and, for the Danjiangkou basin, its 3-degree two-branch model for leads 4-7 and the merge)"""
    out = f"{tag}.npz"
    job(f"{g}_e5{tag}", py("build_era5_cnn_prior.py", f"--cache_dir {R}/{g} --clim_file {clim} --width 64 --dropout 0.3 "
                                                       f"--days 1 --seeds {SEEDS10} {extra} --out {out}", False),
        after=after, done=f"{R}/{g}/{out}")
    if g != "hjbasin":
        return out, f"{out}.models.pt:0:{15 if '--leads 15' in extra else 7}", [f"{g}_e5{tag}"]
    wide = f"{tag}_wide.npz"
    job(f"{g}_e5w{tag}", py("build_era5_cnn_prior.py", f"--cache_dir {R}/{g} --clim_file {clim} --width 64 --dropout 0.3 "
                                                        f"--days 1 --seeds {SEEDS10} --nat_box ctx_era5_wide_pool2.npy {extra} "
                                                        f"--out {wide}", False), after=after, done=f"{R}/{g}/{wide}")
    mix = f"{tag}_mix.npz"
    job(f"{g}_mix{tag}", py("merge_era5_cnn_tables.py", f"--cache_dir {R}/{g} --a {out} --b {wide} --split 3 --out {mix}"),
        after=(f"{g}_e5{tag}", f"{g}_e5w{tag}"), cpu=True, done=f"{R}/{g}/{mix}")
    k1 = 15 if "--leads 15" in extra else 7
    return mix, f"{out}.models.pt:0:3,{wide}.models.pt:3:{k1}", [f"{g}_mix{tag}"]


DEC = "--fit_ratio 0.7 --gefs_dir {G} --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1 --seeds 0,1,2"
for g in GRIDS:
    job(f"{g}_clim", py("build_climatology.py", f"--cache_dir {R}/{g} --train_ratio 0.7 --persist_means 30,90,180,400 "
                                                f"--out clim_norm_ms.npz"), after=("setup",), cpu=True,
        done=f"{R}/{g}/clim_norm_ms.npz")
    job(f"{g}_tele", py("build_teleconnection_prior.py", f"--cache_dir {R}/{g} --clim_file clim_norm_ms.npz --ctx national,era5 "
                                                         f"--short_leads 1,2,3,5,7 --out clim_norm_tele3.npz"),
        after=(f"{g}_clim",), cpu=True, done=f"{R}/{g}/clim_norm_tele3.npz")
    job(f"{g}_p14", py("zero_prior_leads.py", f"--cache_dir {R}/{g} --clim_file clim_norm_tele3.npz --var 0 --from_lead 15 "
                                              f"--out clim_norm_tele3_p14.npz"), after=(f"{g}_tele",), cpu=True,
        done=f"{R}/{g}/clim_norm_tele3_p14.npz")
    # ---- base (published configuration); hjbasin reuses the paper's table names
    if g == "hjbasin":
        e5, spec, e5done = e5_jobs(g, "era5cnn_tele3", "", after=(f"{g}_p14",))
        job(f"{g}_mixbase", f"cd {R}/{g} && cp era5cnn_tele3_mix.npz era5cnn_tele3_mix.npz.chk && rm era5cnn_tele3_mix.npz.chk",
            after=tuple(e5done), cpu=True)
    else:
        e5, spec, e5done = e5_jobs(g, "era5cnn_tele3", "", after=(f"{g}_p14",))
    job(f"{g}_mos", py("build_gefs_expert.py", f"--cache_dir {R}/{g} --fit_ratio 0.7 --gefs_dir {G} --era5_table {e5} "
                                               f"--out gefs_mos_full.npz"), after=tuple(e5done) + ("gefs_dl",), cpu=True,
        done=f"{R}/{g}/gefs_mos_full.npz")
    job(f"{g}_dec", py("build_gefs_cell_expert.py", f"--cache_dir {R}/{g} --era5_table {e5} {DEC.format(G=G)} "
                                                    f"--save_models {R}/{g}/simple_terrain.models.pt --out simple_terrain.npz"),
        after=(f"{g}_mos",), done=f"{R}/{g}/simple_terrain.npz")
    job(f"{g}_nore", py("build_gefs_cell_expert.py", f"--cache_dir {R}/{g} --era5_table '' {DEC.format(G=G)} "
                                                     f"--out rev1_dec_nore.npz"), after=(f"{g}_mos",),
        done=f"{R}/{g}/rev1_dec_nore.npz")
    job(f"{g}_score", py("score_dense_val.py", f"--cache_dir {R}/{g} --era5_table {e5} --tables simple_terrain.npz,"
                                               f"gefs_mos_full.npz,none --ref simple_terrain.npz --out {RES}/DENSE_val_{g}.json"),
        after=(f"{g}_dec",), cpu=True, done=f"{RES}/DENSE_val_{g}.json")
    job(f"{g}_ea3", f"{PY} -I scripts/r15/posthoc_vs_exact.py --cache_dir {R}/{g} --gefs_dir {G} --era5 {spec} "
                    f"--era5_table {e5} --table simple_terrain.npz --models {R}/{g}/simple_terrain.models.pt "
                    f"--out {RES}/EA3_{g}.npz", after=(f"{g}_dec",), done=f"{RES}/EA3_{g}.npz")
    GRID_E5 = {g: e5}
    # ---- R4 streamflow (validation): raw and bias-corrected GEFS from the post-processing script
    if g in ("hjbasin", "huaiup"):
        job(f"{g}_pp", py("pp_stat_baselines.py", f"--cache_dir {R}/{g} --era5_table {e5} --gefs_dir {G} --methods raw,bc "
                                                   f"--out_prefix pp_"), after=(f"{g}_dec",), cpu=True,
            done=f"{R}/{g}/pp_raw.npz")
        stations = [("baihe", "runoff_hanjiang", "basin_baihe_weights.npz")] if g == "hjbasin" else \
            [(s, f"runoff_{s}", f"basin_{s}_weights.npz") for s in ("wangjiaba", "bantai", "lutaizi")]
        for st, fd, wf in stations:
            job(f"flow_{st}", py("flow_lstm.py", f"--cache_dir {R}/{g} --flow_dir {F}/{fd} --weights {wf} --era5_table {e5} "
                                                 f"--gefs_table simple_terrain.npz --extra_tables raw=pp_raw.npz,bc=pp_bc.npz,"
                                                 f"smos=gefs_mos_full.npz --sources obs,clim,nogefs,gefs,raw,bc,smos "
                                                 f"--loss logq --pretrain_obs 1 --perfect_prog 1 --seeds 0,1,2,3,4,5 "
                                                 f"--eval_split val --out {RES}/FLOW_val_{st}.json"),
                after=(f"{g}_pp",), mem=3, done=f"{RES}/FLOW_val_{st}.json")
    # ---- R1 latency and R6 horizon
    lag, _, lagdone = e5_jobs(g, "rev1_lag5", "--era5_lag 5", after=(f"{g}_p14",))
    job(f"{g}_declag", py("build_gefs_cell_expert.py", f"--cache_dir {R}/{g} --era5_table {lag} {DEC.format(G=G)} "
                                                       f"--out rev1_dec_lag5.npz"), after=tuple(lagdone) + (f"{g}_mos",),
        done=f"{R}/{g}/rev1_dec_lag5.npz")
    k15, _, k15done = e5_jobs(g, "rev1_k15", "--leads 15", after=(f"{g}_p14",))
    job(f"{g}_deck15", py("build_gefs_cell_expert.py", f"--cache_dir {R}/{g} --era5_table {k15} {DEC.format(G=G)} "
                                                       f"--out rev1_dec_k15.npz"), after=tuple(k15done) + (f"{g}_mos",),
        done=f"{R}/{g}/rev1_dec_k15.npz")
    job(f"{g}_order", f"{PY} -I scripts/r15/order_score.py --cache_dir {R}/{g} --variants base={e5}:simple_terrain.npz,"
                      f"nore=none:rev1_dec_nore.npz,lag5={lag}:rev1_dec_lag5.npz,k15={k15}:rev1_dec_k15.npz,"
                      f"base_re={e5}:none,lag5_re={lag}:none,k15_re={k15}:none --ref base --out {RES}/ORDER_{g}.json",
        after=(f"{g}_dec", f"{g}_nore", f"{g}_declag", f"{g}_deck15"), cpu=True, done=f"{RES}/ORDER_{g}.json")
    # ---- R5 refit without the ERA5 principal components in the observation term
    job(f"{g}_telen", py("build_teleconnection_prior.py", f"--cache_dir {R}/{g} --clim_file clim_norm_ms.npz --ctx national "
                                                          f"--short_leads 1,2,3,5,7 --out clim_norm_tele3n.npz"),
        after=(f"{g}_clim",), cpu=True, done=f"{R}/{g}/clim_norm_tele3n.npz")
    job(f"{g}_p14n", py("zero_prior_leads.py", f"--cache_dir {R}/{g} --clim_file clim_norm_tele3n.npz --var 0 --from_lead 15 "
                                               f"--out clim_norm_tele3n_p14.npz"), after=(f"{g}_telen",), cpu=True,
        done=f"{R}/{g}/clim_norm_tele3n_p14.npz")
    en, nspec, ndone = e5_jobs(g, "rev1_n", "", clim="clim_norm_tele3n.npz", after=(f"{g}_p14n",))
    job(f"{g}_decn", py("build_gefs_cell_expert.py", f"--cache_dir {R}/{g} --clim_file clim_norm_tele3n_p14.npz --era5_table {en} "
                                                     f"{DEC.format(G=G)} --save_models {R}/{g}/rev1_dec_n.models.pt "
                                                     f"--out rev1_dec_n.npz"), after=tuple(ndone) + (f"{g}_mos",),
        done=f"{R}/{g}/rev1_dec_n.npz")
    job(f"{g}_ea3n", f"{PY} -I scripts/r15/posthoc_vs_exact.py --cache_dir {R}/{g} --gefs_dir {G} --clim_file "
                     f"clim_norm_tele3n_p14.npz --era5 {nspec} --era5_table {en} --table rev1_dec_n.npz --models "
                     f"{R}/{g}/rev1_dec_n.models.pt --out {RES}/EA3n_{g}.npz", after=(f"{g}_decn",), done=f"{RES}/EA3n_{g}.npz")
    job(f"{g}_ordern", f"{PY} -I scripts/r15/order_score.py --cache_dir {R}/{g} --clim_file clim_norm_tele3n_p14.npz "
                       f"--variants noPC={en}:rev1_dec_n.npz,noPC_re={en}:none --ref noPC --out {RES}/ORDERn_{g}.json",
        after=(f"{g}_decn",), cpu=True, done=f"{RES}/ORDERn_{g}.json")

# drop the no-op check job (kept the table names identical to the paper's)
lines = [l for l in lines if not l.startswith("hjbasin_mixbase ")]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rev1_queue.txt")
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print(len(lines) - 1, "jobs ->", out)
