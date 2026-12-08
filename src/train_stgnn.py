"""Spatiotemporal graph neural network (ST-GNN) for PM2.5.

Architecture (per day d, node n):
  input sequence over days d-L+1..d of
     [PM2.5(s-1) scaled, PM-mask flag, ERA5 weather(s), sin/cos day-of-year
      and day-of-week, static geography]
  -> shared GRU (temporal encoder)  -> h_n
  -> K graph layers on a Gaussian geodesic-distance adjacency
     (GraphConv: h' = ReLU(W_s h + W_n A h), or a GAT variant with a
      distance-biased attention)  -> linear head -> PM2.5(d)
Node masking: during training the PM2.5 inputs of random nodes are hidden
(p = 0.25) so that the network learns to infer a node from its neighbours.
Held-out (LOCO) and unmonitored nodes are always masked and never enter the
loss, so their PM2.5 values are never seen.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import (ALL_CITY_COORDS, MONITORED_CITIES, PROCESSED_DIR, SEED,
                    STGNN_PARAMS, UNMONITORED_CITIES, haversine_km, rmse,
                    set_global_seed)
from features_multimodal import WEATHER_NOW, load_meta, load_panel, load_weather

# Raw coordinates are left out: they act as a node identifier that does not
# transfer to unseen locations (Phase 1 Flaw 5). Geography enters through
# elevation, coastal distance and the distance-based graph.
STATIC = ["elevation_m", "dist_to_coast_km"]
TEST_START, TEST_END = "2022-01-01", "2022-12-31"


def adjacency(nodes: list[str]) -> torch.Tensor:
    xy = np.array([ALL_CITY_COORDS[c] for c in nodes])
    d = haversine_km(xy[:, None, 0], xy[:, None, 1], xy[None, :, 0], xy[None, :, 1])
    sigma = np.median(d[np.triu_indices(len(nodes), 1)])
    a = np.exp(-(d / sigma) ** 2)
    np.fill_diagonal(a, 0.0)
    a = a / a.sum(1, keepdims=True)
    return torch.tensor(a, dtype=torch.float32), torch.tensor(d / sigma, dtype=torch.float32)


class GraphConv(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.self_lin, self.nb_lin = nn.Linear(h, h), nn.Linear(h, h, bias=False)

    def forward(self, x, a, dist):           # x [B, N, H]
        return torch.relu(self.self_lin(x) + self.nb_lin(torch.einsum("ij,bjh->bih", a, x)))


class GATLayer(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.lin = nn.Linear(h, h, bias=False)
        self.att_src, self.att_dst = nn.Linear(h, 1, bias=False), nn.Linear(h, 1, bias=False)
        self.dist_w = nn.Parameter(torch.tensor(1.0))
        self.self_lin = nn.Linear(h, h)

    def forward(self, x, a, dist):
        z = self.lin(x)
        e = self.att_dst(z) + self.att_src(z).transpose(1, 2)    # [B, N, N]
        e = torch.nn.functional.leaky_relu(e, 0.2) - self.dist_w.abs() * dist ** 2
        n = x.shape[1]
        e = e.masked_fill(torch.eye(n, dtype=torch.bool), float("-inf"))
        att = torch.softmax(e, dim=-1)
        return torch.relu(self.self_lin(x) + att @ z)


class STGNN(nn.Module):
    def __init__(self, n_in, n_static, hidden, layers, dropout, layer_type="gcn"):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.static = nn.Linear(n_static, hidden)
        Layer = GraphConv if layer_type == "gcn" else GATLayer
        self.gnn = nn.ModuleList([Layer(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, seq, stat, a, dist):    # seq [B, N, L, F], stat [N, S]
        b, n, l, f = seq.shape
        _, h = self.gru(seq.reshape(b * n, l, f))
        h = h[-1].reshape(b, n, -1) + self.static(stat)[None]
        h0 = h
        for g in self.gnn:
            h = self.drop(g(h, a, dist)) + h
        return self.head(torch.cat([h, h0], -1)).squeeze(-1)


class Data:
    """Dense day x node arrays for one graph."""

    def __init__(self, nodes, panel, weather, meta, start, end, train_end):
        self.nodes, self.dates = nodes, pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
        D, N = len(self.dates), len(nodes)
        p = panel.set_index(["Date", "City"])
        idx = pd.MultiIndex.from_product([self.dates, nodes])
        pr = p.reindex(idx)
        self.y = pr["pm25_obs_w"].values.reshape(D, N)            # target (winsorized)
        self.y_raw = pr["pm25_obs"].values.reshape(D, N)
        self.span = pr["in_span"].fillna(0).values.reshape(D, N).astype(bool)
        self.filled = pr["pm25_filled"].values.reshape(D, N)
        trmask = np.asarray(self.dates < train_end)
        self.trmask = trmask
        self.renorm([])
        # Inputs are scaled with statistics of the monitored stations and clipped
        # to their training range, so nodes outside that support (inland towns far
        # from any station) are not extrapolated linearly; trees behave the same way.
        mon = np.array([c in MONITORED_CITIES for c in nodes])
        w = weather.set_index(["Date", "City"]).reindex(idx)[WEATHER_NOW].values.reshape(D, N, -1)
        wtr = w[trmask][:, mon]
        wm, ws = np.nanmean(wtr, axis=(0, 1)), np.nanstd(wtr, axis=(0, 1)) + 1e-6
        lo, hi = (np.nanmin(wtr, axis=(0, 1)) - wm) / ws, (np.nanmax(wtr, axis=(0, 1)) - wm) / ws
        self.wx = np.clip(np.nan_to_num((w - wm) / ws), lo, hi)
        dt = pd.to_datetime(self.dates)
        cyc = np.stack([np.sin(2 * np.pi * dt.dayofyear / 365.25), np.cos(2 * np.pi * dt.dayofyear / 365.25),
                        np.sin(2 * np.pi * dt.dayofweek / 7), np.cos(2 * np.pi * dt.dayofweek / 7)], 1)
        self.cyc = np.repeat(cyc[:, None, :], N, 1)
        st = meta.set_index("City").loc[nodes, STATIC].values.astype(float)
        sm, ss = st[mon].mean(0), st[mon].std(0) + 1e-6
        st = np.clip((st - sm) / ss, (st[mon].min(0) - sm) / ss, (st[mon].max(0) - sm) / ss)
        self.stat = torch.tensor(st, dtype=torch.float32)
        self.a, self.dist = adjacency(nodes)

    def renorm(self, exclude):
        """PM2.5 scaling from training days of the nodes whose PM2.5 may be seen
        (held-out and unmonitored nodes are excluded, so their values never
        influence the model, not even through normalisation)."""
        N = len(self.nodes)
        keep = np.array([c not in exclude for c in self.nodes])
        yv = self.y[self.trmask][:, keep]
        self.mu, self.sd = float(np.nanmean(yv)), float(np.nanstd(yv))
        lag = np.vstack([np.full((1, N), np.nan), self.filled[:-1]])
        self.pm_in = np.nan_to_num((lag - self.mu) / self.sd)
        self.pm_avail = ~np.isnan(lag)

    def batch(self, day_idx, input_mask, L):
        """input_mask [B, N] True = hide PM2.5 input of that node (whole window)."""
        seqs = []
        for k in range(L - 1, -1, -1):
            di = np.clip(day_idx - k, 0, None)
            valid = (day_idx - k >= 0)[:, None]
            pm = np.where(input_mask | ~valid, 0.0, self.pm_in[di])
            avail = (~input_mask & valid & self.pm_avail[di]).astype(float)
            seqs.append(np.concatenate([pm[..., None], avail[..., None], self.wx[di], self.cyc[di]], -1))
        x = np.stack(seqs, 2)                                     # [B, N, L, F]
        return torch.tensor(x, dtype=torch.float32)


def to_conc(z: torch.Tensor, data: Data) -> torch.Tensor:
    """Network output (standardised scale) -> non-negative concentration."""
    return torch.nn.functional.softplus(z * data.sd + data.mu)


def train_stgnn(data: Data, train_idx, val_idx, always_masked, kriging: bool, layer="gcn", seed=SEED):
    P = STGNN_PARAMS
    set_global_seed(seed)
    rs = np.random.default_rng(seed)
    N = len(data.nodes)
    n_in = 2 + data.wx.shape[-1] + data.cyc.shape[-1]
    model = STGNN(n_in, data.stat.shape[1], P["hidden"], P["gnn_layers"], P["dropout"], layer)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
    data.renorm(always_masked)
    always = np.zeros(N, bool)
    always[[data.nodes.index(c) for c in always_masked]] = True
    loss_nodes = ~always
    yt = data.y

    def loss_on(idx, mask):
        xb = data.batch(idx, mask, P["window"])
        tgt = yt[idx]
        ok = ~np.isnan(tgt) & loss_nodes[None, :]
        if kriging:  # validation for spatial use: score only the masked nodes
            ok &= mask
        out = to_conc(model(xb, data.stat, data.a, data.dist), data)
        t = torch.tensor(np.nan_to_num(tgt), dtype=torch.float32)
        m = torch.tensor(ok, dtype=torch.float32)
        return (((out - t) / data.sd) ** 2 * m).sum() / m.sum().clamp(min=1)

    val_mask = np.tile(always, (len(val_idx), 1))
    if kriging:
        vr = np.random.default_rng(seed + 1)
        val_mask = val_mask | (vr.random((len(val_idx), N)) < 0.5)
    best, best_state, bad = np.inf, None, 0
    for ep in range(P["epochs"]):
        model.train()
        order = rs.permutation(train_idx)
        for s in range(0, len(order), P["batch_days"]):
            idx = order[s:s + P["batch_days"]]
            mask = np.tile(always, (len(idx), 1)) | (rs.random((len(idx), N)) < P["train_mask_prob"])
            opt.zero_grad()
            loss = loss_on(idx, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_on(val_idx, val_mask))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    model.epochs_run_ = ep + 1
    return model


def predict_days(model, data: Data, day_idx, input_mask):
    out = []
    with torch.no_grad():
        for s in range(0, len(day_idx), 128):
            idx = day_idx[s:s + 128]
            z = model(data.batch(idx, input_mask[s:s + 128], STGNN_PARAMS["window"]),
                      data.stat, data.a, data.dist)
            out.append(to_conc(z, data).numpy())
    return np.concatenate(out)


def frame(data, day_idx, pred, nodes_sel):
    rows = []
    for c in nodes_sel:
        j = data.nodes.index(c)
        rows.append(pd.DataFrame({"City": c, "Date": data.dates[day_idx], "pred": pred[:, j],
                                  "y_obs": data.y_raw[day_idx, j], "in_span": data.span[day_idx, j]}))
    return pd.concat(rows, ignore_index=True)


def split_idx(data, train_end):
    d = np.asarray(data.dates)
    tr = np.where(d < train_end)[0]
    tr = tr[tr >= STGNN_PARAMS["window"]]
    cut = (pd.Timestamp(train_end) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    return tr[d[tr] < cut], tr[d[tr] >= cut]


def run() -> None:
    set_global_seed()
    panel, weather, meta = load_panel(), load_weather(), load_meta()
    panel = panel[panel["Date"] <= TEST_END]
    t0 = time.time()
    res_t = []
    # --- temporal benchmark (all 12 nodes observed), test 2022
    data = Data(MONITORED_CITIES, panel, weather, meta, "2019-01-01", TEST_END, TEST_START)
    tr, va = split_idx(data, TEST_START)
    test_idx = np.where(np.asarray(data.dates) >= TEST_START)[0]
    for layer in ("gcn", "gat"):
        m = train_stgnn(data, tr, va, [], kriging=False, layer=layer)
        p = predict_days(m, data, test_idx, np.zeros((len(test_idx), 12), bool))
        f = frame(data, test_idx, p, MONITORED_CITIES)
        f["model"] = f"ST-GNN ({layer.upper()})"
        res_t.append(f)
        ok = f["y_obs"].notna()
        print(f"  temporal ST-GNN {layer}: RMSE obs={rmse(f.loc[ok,'y_obs'], f.loc[ok,'pred']):.3f} "
              f"epochs={m.epochs_run_} ({time.time()-t0:.0f}s)")
    pd.concat(res_t).to_pickle(PROCESSED_DIR / "preds_stgnn_temporal_2022.pkl")

    # --- LOCO: held-out node always masked, never in the loss
    res_l = []
    all_idx = np.arange(len(data.dates))
    tr_full, va_full = split_idx(data, "2023-01-01")
    for held in MONITORED_CITIES:
        m = train_stgnn(data, tr_full, va_full, [held], kriging=True)
        mask = np.zeros((len(all_idx), 12), bool)
        mask[:, MONITORED_CITIES.index(held)] = True
        f = frame(data, all_idx, predict_days(m, data, all_idx, mask), [held])
        f = f[f["in_span"]]
        f["model"] = "ST-GNN (GCN)"
        res_l.append(f)
        ok = f["y_obs"].notna()
        print(f"  LOCO ST-GNN {held:15s} RMSE obs={rmse(f.loc[ok,'y_obs'], f.loc[ok,'pred']):.3f} "
              f"epochs={m.epochs_run_} ({time.time()-t0:.0f}s)")
    pd.concat(res_l).to_pickle(PROCESSED_DIR / "preds_stgnn_loco.pkl")

    # --- unmonitored cities: 18-node graph, 6 nodes always masked
    nodes = MONITORED_CITIES + list(UNMONITORED_CITIES)
    data18 = Data(nodes, panel, weather, meta, "2019-01-01", TEST_END, "2023-01-01")
    tr18, va18 = split_idx(data18, "2023-01-01")
    m = train_stgnn(data18, tr18, va18, list(UNMONITORED_CITIES), kriging=True)
    idx22 = np.where(np.asarray(data18.dates) >= TEST_START)[0]
    mask = np.zeros((len(idx22), len(nodes)), bool)
    mask[:, len(MONITORED_CITIES):] = True
    f = frame(data18, idx22, predict_days(m, data18, idx22, mask), list(UNMONITORED_CITIES))
    f["model"] = "ST-GNN (GCN)"
    f.to_pickle(PROCESSED_DIR / "preds_stgnn_unmonitored_2022.pkl")
    print(f.groupby("City")["pred"].mean().round(2))
    print(f"ST-GNN total time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
