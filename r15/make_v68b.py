# v68b (R15 EA2, paper A): out-of-fold vs in-sample hand-off from the reanalysis CNN to the forecast decoder.
# Same final ensembles, same seeds (0,1,2) as simple_terrain.npz; only the fit-span entries of the reanalysis table
# change (in-sample forecasts of the saved final ensemble). Validation only.
import os

ROOT = "/root/autodl-tmp/TimeDART"
PY = "/root/miniconda3/bin/python"
G = "/root/autodl-tmp/gefs_r2"
RES = f"{ROOT}/results/r15"
LOG = f"{ROOT}/logs/r15"
GRIDS = {"hjbasin": (f"{ROOT}/data/grid_cache_finetune", "era5cnn_tele3_mix.npz")}
GRIDS.update({g: (f"{ROOT}/data/regions/{g}", "era5cnn_tele3.npz")
              for g in ["hanjiang", "huaihe", "huaiup", "xijiang", "loess", "minjiang", "songhua"]})
lines = ["# v68b R15 EA2: in-sample vs out-of-fold residual hand-off (paper-A grids); validation only"]


def q(name, cmd, done, mem=None, gpu=None, after=()):
    s = name
    if mem:
        s += f" @mem={mem}"
    if gpu:
        s += f" @gpu={gpu}"
    if after:
        s += " @after=" + ",".join(after)
    s += f" @done={done} cd code && {cmd}"
    lines.append(s)


for g, (R, E5) in GRIDS.items():
    p = f"A2_{g}_"
    if g == "hjbasin":
        q(p + "ins_a", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} --insample_from era5cnn_tele3.npz.models.pt "
          f"--out era5cnn_tele3_ins.npz", f"{R}/era5cnn_tele3_ins.npz", mem=4)
        q(p + "ins_b", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} --insample_from era5cnn_tele3_wide.npz.models.pt "
          f"--out era5cnn_tele3_wide_ins.npz", f"{R}/era5cnn_tele3_wide_ins.npz", mem=4)
        q(p + "ins", f"{PY} -I scripts/merge_era5_cnn_tables.py --cache_dir {R} --a era5cnn_tele3_ins.npz --b era5cnn_tele3_wide_ins.npz "
          f"--split 3 --out era5cnn_tele3_mix_ins.npz && {PY} -I r15/check_tables.py --cache_dir {R} --a {E5} --b era5cnn_tele3_mix_ins.npz",
          f"{R}/era5cnn_tele3_mix_ins.npz", gpu="cpu", after=(p + "ins_a", p + "ins_b"))
        INS = "era5cnn_tele3_mix_ins.npz"
    else:
        INS = "era5cnn_tele3_ins.npz"
        q(p + "ins", f"{PY} scripts/build_era5_cnn_prior.py --cache_dir {R} --insample_from {E5}.models.pt --out {INS} && "
          f"{PY} -I r15/check_tables.py --cache_dir {R} --a {E5} --b {INS}", f"{R}/{INS}", mem=4)
    q(p + "dec", f"mkdir -p {R}/r15 && {PY} -I scripts/build_gefs_cell_expert.py --cache_dir {R} --fit_ratio 0.7 --gefs_dir {G} "
      f"--era5_table {INS} --mos gefs_mos_full.npz --static terrain --no_ctx 1 --mos_zero 1 --seeds 0,1,2 --out r15/ea2_ins.npz",
      f"{R}/r15/ea2_ins.npz", mem=4, after=(p + "ins",))
    q(p + "score", f"{PY} -I scripts/score_dense_val.py --cache_dir {R} --era5_table {E5} --tables simple_terrain.npz,r15/ea2_ins.npz "
      f"--ref simple_terrain.npz --out {RES}/EA2_{g}.json > {LOG}/EA2_{g}.log 2>&1", f"{RES}/EA2_{g}.json", gpu="cpu",
      after=(p + "dec",))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v68b_ea2.txt")
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
print(out, len(lines) - 1, "jobs")
