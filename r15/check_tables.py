"""R15 EA2 check: two ERA5-CNN tables must agree on every origin from the end of the fit span on (the validation
forecasts) and may differ only on the fit-span origins (in-sample vs out-of-fold). Exit 1 otherwise.
  python -I check_tables.py --cache_dir D --a era5cnn_tele3_mix.npz --b era5cnn_tele3_mix_ins.npz"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cache_dir", required=True)
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--train_ratio", type=float, default=0.7)
a = ap.parse_args()
meta = np.load(os.path.join(a.cache_dir, "meta.npy"), allow_pickle=True).item()
t_train = int(int(meta["T"]) * a.train_ratio)
za, zb = np.load(os.path.join(a.cache_dir, a.a)), np.load(os.path.join(a.cache_dir, a.b))
ta, tb = za["table"], zb["table"]
if ta.shape != tb.shape or int(za["filled_until"]) != int(zb["filled_until"]):
    raise SystemExit(f"shape/fill mismatch {ta.shape} {tb.shape}")
late = float(np.abs(ta[t_train:].astype(np.float32) - tb[t_train:].astype(np.float32)).max())
early = float(np.abs(ta[:t_train].astype(np.float32) - tb[:t_train].astype(np.float32)).mean())
print(f"[check] {a.a} vs {a.b}: later origins max |diff| {late:.2e}; fit-span origins mean |diff| {early:.4f}")
if late > 2e-3 or early == 0.0:
    raise SystemExit(1)
