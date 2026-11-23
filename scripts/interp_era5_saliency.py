"""
Saliency of the reanalysis term (ERA5-CNN of build_era5_cnn_prior.py) on the validation starts of a development
cache: gradient of the grid-mean output at lead 1 (each variable) with respect to the regional reanalysis box at
t0-1, averaged over the seed ensemble.
Composites [C_out, 7 reanalysis variables, he, we]:
  grad_mean      mean gradient over all starts (signed sensitivity)
  gxi_mean       mean gradient x input over all starts (signed attribution)
  gxi_heavy      mean gradient x input over the starts whose observed grid-mean precipitation at lead 1 is in the
                 top 10% (heavy-precipitation composite), with the mean input anomaly of those starts
Box latitude/longitude follow the crop of build_region_cache.py (or ctx_era5_box_meta.json).

  python -I scripts/interp_era5_saliency.py --cache_dir data/regions/huaihe --out ../results/interp/S_huaihe.npz
"""
import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_era5_cnn import Probe   # noqa: E402

D0 = dt.date(1961, 1, 1)


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--models", default="era5cnn_tele3.npz.models.pt")
    ap.add_argument("--box", default="ctx_era5_box.npy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cd = a.cache_dir
    ck = torch.load(os.path.join(cd, a.models), map_location="cpu")
    cfg = ck["cfg"]
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_train = int(cfg["t_train"]) if "t_train" in cfg else int(T * cfg.get("train_ratio", 0.7))   # older configs store t_train
    t_end = int(T * 0.85)
    Q, D = int(cfg["leads"]), int(cfg["days"])
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    nc = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    clim = np.load(os.path.join(cd, cfg["clim_file"]))["clim"]
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(t_end)])
    xs = (np.asarray(X[:t_end], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None]
    A = np.nan_to_num((xs - clim[doy])[:, :, mask]).astype(np.float32)
    del xs
    box = np.nan_to_num(np.load(os.path.join(cd, a.box), mmap_mode="r")[:t_end].astype(np.float32))
    he, we = box.shape[2], box.shape[3]
    grid = np.zeros((t_end, C, H, W), np.float32)
    grid[:, :, mask] = A
    ang = 2 * np.pi * doy / 365.0
    cal = np.stack([np.sin(ang), np.cos(ang)], 1).astype(np.float32)
    models = []
    for st in ck["states"]:
        m = Probe(D * box.shape[1], H, W, he, we, Q * C * nc, cfg["width"], cfg["dropout"], 0, 0, 0,
                  decoder=cfg.get("decoder", "dense"), mask=mask, q=Q).to(dev)
        m.load_state_dict(st)
        m.eval()
        models.append(m)
    o_va = np.arange(t_train, t_end - Q + 1, 3)                                    # every third validation start
    acc_g = np.zeros((C, D * box.shape[1], he, we))
    acc_x = np.zeros_like(acc_g)
    heavy_obs = A[o_va, 0].mean(1)                                                  # observed grid-mean precip anomaly, lead 1
    thr = np.quantile(heavy_obs, 0.9)
    acc_h = np.zeros_like(acc_g)
    inp_h = np.zeros((D * box.shape[1], he, we))
    nh = 0
    for i0 in range(0, len(o_va), 256):
        t = o_va[i0:i0 + 256]
        e = torch.from_numpy(np.concatenate([box[t - d] for d in range(1, D + 1)], 1)).to(dev).requires_grad_(True)
        l_ = torch.from_numpy(grid[t - 1]).to(dev)
        c_ = torch.from_numpy(cal[t]).to(dev)
        out = sum(m(e, l_, c_) for m in models) / len(models)                      # [B, Q*C*nc]
        out = out.view(len(t), Q, C, nc)
        hv = torch.as_tensor(heavy_obs[i0:i0 + 256] >= thr, device=dev)
        for v in range(C):
            g = torch.autograd.grad(out[:, 0, v].mean(1).sum(), e, retain_graph=v < C - 1)[0]
            acc_g[v] += g.sum(0).cpu().numpy()
            gx = (g * e.detach())
            acc_x[v] += gx.sum(0).cpu().numpy()
            acc_h[v] += gx[hv].sum(0).cpu().numpy()
        inp_h += e.detach()[hv].sum(0).cpu().numpy()
        nh += int(hv.sum())
    rm = os.path.join(cd, "region_meta.json")
    bm = os.path.join(cd, "ctx_era5_box_meta.json")
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")), np.load(os.path.join(cd, "lon_vals.npy"))
    if os.path.exists(bm) and not os.path.exists(rm):
        j = json.load(open(bm))
        blat = np.linspace(j["lat_north"], j["lat_south"], he)
        blon = np.linspace(j["lon_west"], j["lon_east"], we)
    else:
        clat_c, clon_c = float(np.mean(lat_v)), float(np.mean(lon_v))
        r0 = int(round((60 - (clat_c + 15)) / 1.5))
        c0 = int(round(((clon_c - 27.875) - 60) / 1.5))
        blat = 60 - 1.5 * (r0 + np.arange(he))
        blon = 60 + 1.5 * (c0 + np.arange(we))
    np.savez(a.out, grad_mean=acc_g / len(o_va), gxi_mean=acc_x / len(o_va), gxi_heavy=acc_h / max(nh, 1),
             input_heavy=inp_h / max(nh, 1), n_heavy=np.int64(nh), starts=np.int64(len(o_va)), box_lat=blat, box_lon=blon,
             grid_lat=lat_v, grid_lon=lon_v, mask=mask,
             variables=np.array(["z500", "mslp", "t850", "q850", "u850", "v850", "sst"][:box.shape[1]]))
    print(f"[saliency] {len(o_va)} validation starts ({nh} heavy-precipitation starts), box {he}x{we} "
          f"lat {blat[0]:.1f}..{blat[-1]:.1f} lon {blon[0]:.1f}..{blon[-1]:.1f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
