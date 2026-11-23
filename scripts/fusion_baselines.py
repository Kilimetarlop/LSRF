"""
Single-stage fusion family for the fusion-structure comparison: every network receives the same information as
lead-stacked residual fusion (LSRF) and predicts the observed anomaly at leads 1..15 directly, so the comparison
isolates the fusion structure.

Modalities (identical tensors in every mode):
  nwp          GEFS anomaly fields of leads k-1..k+1 bilinearly regridded to the target grid (18 planes) and the GEFS
               box of the same leads (context encoder)
  reanalysis   ERA5 regional box at t0-1 (7 variables, context encoder)
  observation  the last 14 daily anomaly grids and the 30/90/180/400-day mean anomaly grids (54 planes) and the
               large-scale anomaly principal components at t0 (teleconnection vector, MLP)
  terrain      per-cell terrain statistics and normalised latitude/longitude (planes)
  calendar     season (2 planes) and a lead embedding; the cell mask is one more plane
Modes (fusion stage; after the early/middle/late/cross taxonomy of Hong et al., IEEE TGRS 2021, plus a gated
mixture of experts as in context-aware blending):
  early   all planes at the input of one U-Net; context vectors modulate the bottleneck (FiLM)
  middle  one encoder per gridded modality (nwp, observation, terrain), concatenated at every scale, shared decoder
  late    two complete U-Nets (nwp stream; observation + reanalysis stream), outputs combined by learned softmax
          weights per lead and variable, trained end to end
  gated   the two streams of 'late' combined per cell, lead and variable by a gate network reading terrain, season
          and lead (context-dependent mixture of experts)
  cross   nwp and observation streams exchange information by bidirectional cross-attention at the bottleneck,
          then one shared decoder
Fitting on the fit span (early stopping on its last 10% of starts), seed ensemble; the table holds
(forecast anomaly - base forecast) for the starts after the fit span, as scripts/unet_baselines.py, so
score_dense_val.py scores it with the same climatology and base terms.
--interp_out: permutation importance of each modality group by lead and variable on those starts (post hoc
attribution of the black-box fusion; terrain is permuted across cells, the other groups across starts).

  python -I scripts/fusion_baselines.py --cache_dir data/regions/huaihe --gefs_dir /root/autodl-tmp/gefs_r2 \
      --era5_table era5cnn_tele3.npz --mode middle --out fusion_middle.npz --interp_out ../results/fusion/I_huaihe_middle.npz
"""
import argparse
import datetime as dt
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D0 = dt.date(1961, 1, 1)
NLEAD = 15
GROUPS = ("nwp", "reanalysis", "observation", "terrain", "calendar")


def doy_index(d):
    k = d.timetuple().tm_yday - 1
    leap = (d.year % 4 == 0 and d.year % 100 != 0) or d.year % 400 == 0
    return k - 1 if (leap and k >= 59) else k


def harmonics(doy, k=3):
    a = 2 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0
    return np.stack([np.ones_like(a)] + [g(h * a) for h in range(1, k + 1) for g in (np.cos, np.sin)], -1)


def block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GELU(), nn.Conv2d(co, co, 3, padding=1), nn.GELU())


class CtxEnc(nn.Module):
    """field context (GEFS box or ERA5 box) -> 64-vector"""
    def __init__(self, cin):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, stride=2, padding=1),
                                 nn.GELU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d((3, 3)),
                                 nn.Flatten(), nn.Linear(64 * 9, 64), nn.GELU())

    def forward(self, x):
        return self.net(x)


class Context(nn.Module):
    """context vectors (field encoders, teleconnection MLP, lead embedding) -> FiLM shift of a bottleneck"""
    def __init__(self, box_ch, ntele, nout):
        super().__init__()
        self.encs = nn.ModuleList([CtxEnc(c) for c in box_ch])
        self.tele = nn.Sequential(nn.Linear(ntele, 64), nn.GELU()) if ntele else None
        self.lead = nn.Embedding(NLEAD, 16)
        self.film = nn.Linear(64 * len(box_ch) + (64 if ntele else 0) + 16, nout)

    def forward(self, boxes, tele, lead):
        parts = [e(b) for e, b in zip(self.encs, boxes)]
        if self.tele is not None:
            parts.append(self.tele(tele))
        parts.append(self.lead(lead))
        return self.film(torch.cat(parts, 1))[:, :, None, None]


class Enc(nn.Module):
    def __init__(self, cin, w):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)

    def forward(self, x):
        h1 = self.e1(x)
        h2 = self.e2(F.max_pool2d(h1, 2))
        return h1, h2, self.e3(F.max_pool2d(h2, 2))


class Dec(nn.Module):
    def __init__(self, c1, c2, c3, w, nout, dropout):
        super().__init__()
        self.d2, self.d1 = block(c3 + c2, 2 * w), block(2 * w + c1, w)
        self.drop = nn.Dropout2d(dropout)
        self.out = nn.Conv2d(w, nout, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h1, h2, h3):
        u2 = self.d2(torch.cat([F.interpolate(h3, scale_factor=2), h2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2), h1], 1))
        return self.out(self.drop(u1))


class Stream(nn.Module):
    """one complete U-Net on a subset of planes with its own contexts"""
    def __init__(self, cin, box_ch, ntele, nout, w, dropout):
        super().__init__()
        self.enc = Enc(cin, w)
        self.ctx = Context(box_ch, ntele, 4 * w)
        self.dec = Dec(w, 2 * w, 4 * w, w, nout, dropout)

    def features(self, x, boxes, tele, lead):
        h1, h2, h3 = self.enc(x)
        return h1, h2, h3 + self.ctx(boxes, tele, lead)

    def forward(self, x, boxes, tele, lead):
        return self.dec(*self.features(x, boxes, tele, lead))


class FusionNet(nn.Module):
    def __init__(self, mode, ch, gbox_ch, ebox_ch, ntele, nvar=3, w=32, dropout=0.2):
        """ch: planes per modality {'nwp', 'obs', 'ter', 'aux'} (aux = season + mask, given to every stream)"""
        super().__init__()
        self.mode, self.nvar = mode, nvar
        cN, cO, cT, cA = ch["nwp"], ch["obs"], ch["ter"], ch["aux"]
        if mode == "early":
            self.net = Stream(cN + cO + cT + cA, [gbox_ch, ebox_ch], ntele, nvar, w, dropout)
        elif mode == "middle":
            wn, wo, wt = w // 2, w // 2, w // 4
            self.eN, self.eO, self.eT = Enc(cN + cA, wn), Enc(cO + cA, wo), Enc(cT + cA, wt)
            s = wn + wo + wt
            self.ctx = Context([gbox_ch, ebox_ch], ntele, 4 * s)
            self.dec = Dec(s, 2 * s, 4 * s, w, nvar, dropout)
        elif mode in ("late", "gated"):
            self.sN = Stream(cN + cT + cA, [gbox_ch], 0, nvar, w, dropout)
            self.sO = Stream(cO + cT + cA, [ebox_ch], ntele, nvar, w, dropout)
            if mode == "late":
                self.logit = nn.Parameter(torch.zeros(NLEAD, nvar, 2))
            else:
                self.lead = nn.Embedding(NLEAD, 8)
                self.gate = nn.Sequential(nn.Conv2d(cT + cA + 8, 32, 3, padding=1), nn.GELU(),
                                          nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 2 * nvar, 1))
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)
        elif mode == "cross":
            self.eN, self.eO = Enc(cN + cT + cA, w), Enc(cO + cT + cA, w)
            self.cN, self.cO = Context([gbox_ch], 0, 4 * w), Context([ebox_ch], ntele, 4 * w)
            self.attN = nn.MultiheadAttention(4 * w, 4, batch_first=True)
            self.attO = nn.MultiheadAttention(4 * w, 4, batch_first=True)
            self.nN, self.nO = nn.LayerNorm(4 * w), nn.LayerNorm(4 * w)
            self.dec = Dec(2 * w, 4 * w, 8 * w, w, nvar, dropout)
        else:
            raise ValueError(mode)

    def forward(self, x):
        """x: dict of nwp [B, cN, H, W], obs, ter, aux planes, gbox, ebox, tele, lead"""
        N_, O_, T_, A_ = x["nwp"], x["obs"], x["ter"], x["aux"]
        if self.mode == "early":
            return self.net(torch.cat([N_, O_, T_, A_], 1), [x["gbox"], x["ebox"]], x["tele"], x["lead"])
        if self.mode == "middle":
            fN, fO, fT = self.eN(torch.cat([N_, A_], 1)), self.eO(torch.cat([O_, A_], 1)), self.eT(torch.cat([T_, A_], 1))
            h1, h2, h3 = [torch.cat([a, b, c], 1) for a, b, c in zip(fN, fO, fT)]
            return self.dec(h1, h2, h3 + self.ctx([x["gbox"], x["ebox"]], x["tele"], x["lead"]))
        if self.mode in ("late", "gated"):
            yN = self.sN(torch.cat([N_, T_, A_], 1), [x["gbox"]], None, x["lead"])
            yO = self.sO(torch.cat([O_, T_, A_], 1), [x["ebox"]], x["tele"], x["lead"])
            if self.mode == "late":
                w_ = torch.softmax(self.logit[x["lead"]], -1)                                   # [B, V, 2]
                return w_[..., 0, None, None] * yN + w_[..., 1, None, None] * yO
            B, _, H, W = N_.shape
            le = self.lead(x["lead"])[:, :, None, None].expand(-1, -1, H, W)
            g = self.gate(torch.cat([T_, A_, le], 1)).view(B, self.nvar, 2, H, W)
            g = torch.softmax(g, 2)
            return g[:, :, 0] * yN + g[:, :, 1] * yO
        # cross
        n1, n2, n3 = self.eN(torch.cat([N_, T_, A_], 1))
        o1, o2, o3 = self.eO(torch.cat([O_, T_, A_], 1))
        n3 = n3 + self.cN([x["gbox"]], None, x["lead"])
        o3 = o3 + self.cO([x["ebox"]], x["tele"], x["lead"])
        B, Cb, h, w = n3.shape
        tn, to = n3.flatten(2).transpose(1, 2), o3.flatten(2).transpose(1, 2)                  # [B, h*w, Cb]
        tn2 = self.nN(tn + self.attN(tn, to, to, need_weights=False)[0])
        to2 = self.nO(to + self.attO(to, tn, tn, need_weights=False)[0])
        f3 = torch.cat([tn2, to2], 2).transpose(1, 2).reshape(B, 2 * Cb, h, w)
        return self.dec(torch.cat([n1, o1], 1), torch.cat([n2, o2], 1), f3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--gefs_dir", required=True)
    ap.add_argument("--mode", choices=["early", "middle", "late", "gated", "cross"], required=True)
    ap.add_argument("--fit_ratio", type=float, default=0.7)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--clim_file", default="clim_norm_tele3_p14.npz")
    ap.add_argument("--era5_table", default="era5cnn_tele3.npz", help="only used to rebuild the base forecast of the table")
    ap.add_argument("--era5_box", default="ctx_era5_box.npy")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--max_starts", type=int, default=0, help="smoke test: keep only this many starts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interp_out", default="")
    ap.add_argument("--perm_repeats", type=int, default=2)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    cd, P = a.cache_dir, 64
    meta = np.load(os.path.join(cd, "meta.npy"), allow_pickle=True).item()
    T, C, H, W = int(meta["T"]), int(meta["C"]), int(meta["H"]), int(meta["W"])
    t_fit, t_end = int(T * a.fit_ratio), int(T * (a.fit_ratio + a.val_ratio))
    z = np.load(os.path.join(cd, "dyn_norm.npz"))
    mean, std = z["mean"].astype(np.float64), z["std"].astype(np.float64)
    mask = np.load(os.path.join(cd, "mask.npy")).astype(bool)
    n = int(mask.sum())
    X = np.memmap(os.path.join(cd, "X_dyn.dat"), mode="r", dtype=np.float32, shape=(T, C, H, W))
    xs = np.nan_to_num(((np.asarray(X[:t_end], dtype=np.float64) - mean[None, :, None, None]) / std[None, :, None, None])[:, :, mask])
    cz = np.load(os.path.join(cd, a.clim_file))
    clim = cz["clim"][:, :, mask].astype(np.float64)
    doy = np.array([doy_index(D0 + dt.timedelta(days=i)) for i in range(t_end)])
    A = xs - clim[doy]
    csA = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    K0, pm = int(cz["persist_k"]), [int(v) for v in cz["persist_means"]]
    pw, pb = cz["persist_w"][:, :NLEAD], cz["persist_b"][:, :NLEAD]
    tw, tb, tp = cz["tele_w"][:, :NLEAD][:, :, :, mask], cz["tele_b"][:, :NLEAD][:, :, mask], cz["tele_pcs"]
    e5 = np.load(os.path.join(cd, a.era5_table))["table"] if a.era5_table else None

    def base_anom(t):
        Fx = np.concatenate([A[t - K0:t]] + [((csA[t] - csA[t - m]) / m)[None] for m in pm], 0)
        b = np.einsum("fcn,cpf->pcn", Fx, pw) + pb.T[:, :, None] + np.einsum("k,cpkn->pcn", tp[t], tw) + tb.transpose(1, 0, 2)
        if e5 is not None:
            b[:e5.shape[1]] += e5[t][:, :, mask].astype(np.float64)
        return b

    files = sorted(glob.glob(os.path.join(a.gefs_dir, "*", "gefs_*.npz")))
    t0g, fld = [], []
    for f in files:
        zg = np.load(f)
        x = zg["x"].astype(np.float32)
        t = (dt.date.fromisoformat(str(zg["init"])) - D0).days + 1
        if not np.isfinite(x).all() or t + P > t_end or t - max(K0, max(pm)) < 0:
            continue
        x[0] = np.sqrt(np.maximum(x[0], 0.0))
        t0g.append(t)
        fld.append(x.transpose(1, 0, 2, 3))
    glat, glon = np.load(files[0])["lat"].astype(np.float64), np.load(files[0])["lon"].astype(np.float64)
    t0g = np.array(t0g)
    o = np.argsort(t0g)
    t0g, fld = t0g[o], np.stack(fld)[o]                                                 # [N, 15, 6, hg, wg]
    if a.max_starts:
        keep = np.sort(np.concatenate([np.where(t0g < t_fit)[0][-a.max_starts:], np.where(t0g >= t_fit)[0][:a.max_starts // 4]]))
        t0g, fld = t0g[keep], fld[keep]
    N, _, CG, hg, wg = fld.shape
    fit = t0g + NLEAD - 1 < t_fit
    tday = t0g[:, None] + np.arange(NLEAD)[None]
    tdoy = doy[tday]
    for k in range(NLEAD):
        Hk = harmonics(tdoy[:, k])
        Y = fld[:, k].reshape(N, -1).astype(np.float64)
        beta = np.linalg.lstsq(Hk[fit], Y[fit], rcond=None)[0]
        fld[:, k] = (Y - Hk @ beta).reshape(N, CG, hg, wg).astype(np.float32)
    fld = fld / (fld[fit].std(axis=(0, 1, 3, 4), keepdims=True) + 1e-6)
    lat_v, lon_v = np.load(os.path.join(cd, "lat_vals.npy")).astype(np.float64), np.load(os.path.join(cd, "lon_vals.npy")).astype(np.float64)
    gy, gx = np.meshgrid(lat_v, lon_v, indexing="ij")
    ry, rx = (glat[0] - gy) / (glat[0] - glat[1]), (gx - glon[0]) / (glon[1] - glon[0])
    r0, c0 = np.floor(ry).astype(int), np.floor(rx).astype(int)
    wy, wx = ry - r0, rx - c0
    ggrid = ((1 - wy) * (1 - wx) * fld[..., r0, c0] + (1 - wy) * wx * fld[..., r0, c0 + 1]
             + wy * (1 - wx) * fld[..., r0 + 1, c0] + wy * wx * fld[..., r0 + 1, c0 + 1]).astype(np.float32)   # [N, 15, 6, H, W]

    base = np.stack([base_anom(int(t)) for t in t0g])                                   # [N, 15, C, n]
    Ya = A[tday]

    def grid(Z):
        out = np.zeros(Z.shape[:-1] + (H, W), np.float32)
        out[..., mask] = Z
        return out
    dv = lambda z_: torch.from_numpy(np.ascontiguousarray(z_)).to(dev)
    GG = dv(np.concatenate([np.zeros_like(ggrid[:, :1]), ggrid, np.zeros_like(ggrid[:, :1])], 1).astype(np.float16))
    Gb = dv(np.concatenate([np.zeros_like(fld[:, :1]), fld, np.zeros_like(fld[:, :1])], 1).astype(np.float16))
    Yt = dv(grid(Ya).astype(np.float32))                                                 # [N, 15, C, H, W]
    Mk = dv(mask.astype(np.float32))
    ang = 2 * np.pi * tdoy / 365.0
    Cal = dv(np.stack([np.sin(ang), np.cos(ang)], -1).astype(np.float32))               # [N, 15, 2]
    obs = np.stack([np.concatenate([A[t - K0:t].reshape(K0 * C, n)] +
                                   [((csA[t] - csA[t - m]) / m) for m in pm], 0) for t in t0g])      # [N, K0*C + 4C, n]
    OB = dv(grid(obs).astype(np.float16))
    TP = dv(tp[t0g].astype(np.float32))                                                  # [N, ntele]
    ter = np.load(os.path.join(cd, "terrain_stats.npy")).astype(np.float64)
    ter = np.concatenate([ter, np.broadcast_to(gy[None], (1, H, W)), np.broadcast_to(gx[None], (1, H, W))], 0)
    tm, ts = np.nanmean(ter[:, mask], 1), np.nanstd(ter[:, mask], 1) + 1e-9
    ter = np.nan_to_num((ter - tm[:, None, None]) / ts[:, None, None]) * mask
    TER = dv(ter.astype(np.float32))                                                     # [nt, H, W]
    box = np.load(os.path.join(cd, a.era5_box), mmap_mode="r")
    E5 = dv(np.nan_to_num(np.stack([np.asarray(box[t - 1], dtype=np.float32) for t in t0g])).astype(np.float16))   # [N, 7, he, we]
    ch = {"nwp": 3 * CG, "obs": OB.shape[1], "ter": TER.shape[0], "aux": 3}
    cells = torch.as_tensor(np.flatnonzero(mask.ravel()), device=dev)

    def inputs(ii, kk, group=None, ip=None, cperm=None):
        """ip: permuted start indices for 'group'; cperm: permuted cell order for terrain"""
        src = {g: (ip if g == group else ii) for g in ("nwp", "reanalysis", "observation", "calendar")}
        jn, je, jo, jc = src["nwp"], src["reanalysis"], src["observation"], src["calendar"]
        B = ii.shape[0]
        ter_ = TER
        if group == "terrain" and cperm is not None:
            flat = TER.flatten(1).clone()
            flat[:, cells] = flat[:, cells[cperm]]
            ter_ = flat.view_as(TER)
        aux = torch.cat([Cal[jc, kk][:, :, None, None].expand(-1, -1, H, W), Mk[None, None].expand(B, 1, H, W)], 1)
        return {"nwp": torch.cat([GG[jn, kk], GG[jn, kk + 1], GG[jn, kk + 2]], 1).float(),
                "gbox": torch.cat([Gb[jn, kk], Gb[jn, kk + 1], Gb[jn, kk + 2]], 1).float(),
                "ebox": E5[je].float(), "obs": OB[jo].float(), "tele": TP[jo],
                "ter": ter_[None].expand(B, -1, -1, -1), "aux": aux, "lead": kk}

    def predict(nets, idx, group=None, ip=None, cperm=None):
        out = torch.zeros(len(idx), NLEAD, C, H, W, device=dev)
        for net in nets:
            net.eval()
        with torch.no_grad():
            for i0 in range(0, len(idx), 128):
                ii = torch.as_tensor(idx[i0:i0 + 128], device=dev)
                jp = None if ip is None else torch.as_tensor(ip[i0:i0 + 128], device=dev)
                for k in range(NLEAD):
                    kk = torch.full_like(ii, k)
                    x = inputs(ii, kk, group, jp, cperm)
                    out[i0:i0 + 128, k] = sum(net(x) for net in nets) / len(nets)
        return out

    def mse_by_lead_var(p, idx):
        ii = torch.as_tensor(idx, device=dev)
        e = ((p - Yt[ii]) ** 2) * Mk
        return (e.sum(dim=(0, 3, 4)) / (Mk.sum() * len(idx))).cpu().numpy()          # [15, C]

    fit_idx = np.where(fit)[0]
    n_stop = max(len(fit_idx) // 10, 1)
    stop_i, fit_i = fit_idx[-n_stop:], fit_idx[:-n_stop]
    fit_i = fit_i[t0g[fit_i] < t0g[stop_i[0]] - NLEAD - 15]
    later = np.where(~fit)[0]
    nets, log = [], []
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        net = FusionNet(a.mode, ch, 3 * CG, E5.shape[1], TP.shape[1], C, a.width).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        pairs = np.stack(np.meshgrid(fit_i, np.arange(NLEAD), indexing="ij"), -1).reshape(-1, 2)
        best, state, bad = float("inf"), None, 0
        for ep in range(a.epochs):
            net.train()
            perm = np.random.permutation(len(pairs))
            for i0 in range(0, len(perm), a.batch):
                pr = torch.as_tensor(pairs[perm[i0:i0 + a.batch]], device=dev)
                ii, kk = pr[:, 0], pr[:, 1]
                loss = (((net(inputs(ii, kk)) - Yt[ii, kk]) ** 2) * Mk).sum() / (Mk.sum() * len(ii) * C)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            vl = float(mse_by_lead_var(predict([net], stop_i), stop_i).mean())
            if vl < best - 1e-6:
                best, bad, state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        net.load_state_dict(state)
        nets.append(net)
        npar = sum(p.numel() for p in net.parameters())
        log.append({"seed": seed, "stop_loss": round(best, 5), "epochs": ep + 1, "params": int(npar)})
        print(f"[fusion:{a.mode}] seed {seed}: stop-set loss {best:.5f}, {ep + 1} epochs, {npar} parameters, "
              f"{time.time() - t_start:.0f}s", flush=True)
    pv = predict(nets, later)
    pr = pv.cpu().numpy()[..., mask].astype(np.float64)                                   # [Nl, 15, C, n]
    tab = np.zeros((N, NLEAD, C, H, W), np.float16)
    full = np.zeros((len(later), NLEAD, C, H, W), np.float16)
    full[..., mask] = (pr - base[later]).astype(np.float16)
    tab[later] = full
    np.savez_compressed(os.path.join(cd, a.out), t0=t0g, table=tab, fit=fit, leads=np.arange(1, NLEAD + 1),
                        method=np.array(f"fusion_{a.mode}"), cfg=np.asarray(json.dumps(dict(vars(a), seeds_log=log))))
    mse0 = mse_by_lead_var(pv, later)
    print(f"[fusion:{a.mode}] {a.out}: {len(later)} later starts, anomaly MSE leads 1-15 {mse0.mean():.5f}; "
          f"{(time.time() - t_start) / 60:.1f} min", flush=True)

    if a.interp_out:
        rng = np.random.default_rng(0)
        imp = {}
        for g in GROUPS:
            reps = []
            for _ in range(a.perm_repeats):
                if g == "terrain":
                    cp = torch.as_tensor(rng.permutation(n), device=dev)
                    p = predict(nets, later, g, None, cp)
                else:
                    p = predict(nets, later, g, later[rng.permutation(len(later))])
                reps.append(mse_by_lead_var(p, later) - mse0)
            imp[g] = np.mean(reps, 0)
            print(f"[interp] {g:12s} MSE increase by lead group d1 {imp[g][0].mean():+.4f} | d2-3 {imp[g][1:3].mean():+.4f} | "
                  f"d4-7 {imp[g][3:7].mean():+.4f} | d8-15 {imp[g][7:].mean():+.4f}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.interp_out)), exist_ok=True)
        np.savez(a.interp_out, mse0=mse0, groups=np.array(GROUPS), importance=np.stack([imp[g] for g in GROUPS]),
                 mode=np.array(a.mode), starts=np.int64(len(later)))
        print(f"[interp] saved {a.interp_out}", flush=True)


if __name__ == "__main__":
    main()
