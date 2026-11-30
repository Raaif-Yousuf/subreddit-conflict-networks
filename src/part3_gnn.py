"""Part 3 / issue #23 (RQ4): GNN link predictors (GraphSAGE main, GCN optional) in PyTorch Geometric.

Input graph per split (part3_task.py): the split's links before its label window, as an undirected,
unweighted message-passing graph (all signs, or positive links only for the #24 ablation).
Node features: Part 1 node stats of the split's graph (log degrees and link counts, negative links,
negative ratios, log PageRank, log betweenness), z-scored within each split so the growing graph
does not shift their scale. We use these "degree features" rather than the SNAP 300-d subreddit
embeddings, which are not time-sliced, so they may include test-period activity.

Model: 2 graph-conv layers (SAGEConv mean aggregation, or GCNConv) -> node vectors h; a directed
pair (u, v) is scored by an MLP on [h_u, h_v, h_u * h_v] (the order makes it directional).
Supervision: the split's own labelled pairs (temporal supervision, not edge masking), trained with
binary cross-entropy, separately for random and hard negatives.

Protocol (same as the other Part 3 methods): train on train pairs; for each layer type (both are
reported), choose the hidden size and the number of epochs by val AP (seed 42); refit on train + val pairs (each pair uses its own
split's graph) for the chosen epochs; score test once. The refit and test are repeated for SEEDS,
and we report the mean and standard deviation.

Outputs: results/part3_gnn.csv (per seed, plus mean/sd rows), results/part3_gnn_tuning.csv
Run (from src/): python part3_gnn.py   (~25 min on CPU)
"""
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv

from part3_features import cached_node_stats
from part3_task import NEG_KINDS, RES, SEED, Split, build_splits, evaluate

SEEDS = (42, 0, 1)
CONVS = {"GraphSAGE": SAGEConv, "GCN": GCNConv}
HIDDEN = (32, 64)
LR = 0.01
WEIGHT_DECAY = 5e-4
DROPOUT = 0.2
MAX_EPOCHS = 200
EVAL_EVERY = 5
PATIENCE = 50
LOG_STATS = ["out_degree", "in_degree", "links_out", "links_in", "neg_out", "neg_in", "pagerank", "betweenness"]
RAW_STATS = ["neg_out_ratio", "neg_in_ratio"]
NEG_STATS = {"neg_out", "neg_in", "neg_out_ratio", "neg_in_ratio"}

class GraphData:
    """Tensors for one split: node features, undirected edge_index, labelled pairs per negative kind."""

    def __init__(self, split: Split, positive_only: bool = False, drop_sign_features: bool | None = None):
        if drop_sign_features is None:  # sign features are constant on a positive-only graph
            drop_sign_features = positive_only
        idx = pd.Series(np.arange(len(split.nodes)), index=split.nodes)
        st = cached_node_stats(split, positive_only)
        cols = [c for c in LOG_STATS + RAW_STATS if not (drop_sign_features and c in NEG_STATS)]
        X = np.column_stack([np.log1p(st[c] * (1e6 if c in ("pagerank", "betweenness") else 1))
                             if c in LOG_STATS else st[c] for c in cols])
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        self.x = torch.tensor(X, dtype=torch.float32)
        hist = split.hist[split.hist["src"] != split.hist["dst"]]
        if positive_only:
            hist = hist[hist["sign"] > 0]
        a, b = idx[hist["src"]].to_numpy(), idx[hist["dst"]].to_numpy()
        e = np.unique(np.concatenate([np.stack([a, b]), np.stack([b, a])], 1), axis=1)
        self.edge_index = torch.tensor(e, dtype=torch.long)
        self.pairs = {}
        for kind in NEG_KINDS:
            p = split.pairs[kind]
            self.pairs[kind] = (torch.tensor(idx[p["src"]].to_numpy()), torch.tensor(idx[p["dst"]].to_numpy()),
                                torch.tensor(p["y"].to_numpy(), dtype=torch.float32))


class LinkGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, conv):
        super().__init__()
        self.c1, self.c2 = conv(in_dim, hidden), conv(hidden, hidden)
        self.mlp = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, g: GraphData, src, dst):
        h = F.relu(self.c1(g.x, g.edge_index))
        h = F.dropout(h, DROPOUT, self.training)
        h = self.c2(h, g.edge_index)
        hu, hv = h[src], h[dst]
        return self.mlp(torch.cat([hu, hv, hu * hv], 1)).squeeze(1)


def predict(model, g: GraphData, kind: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        s, d, _ = g.pairs[kind]
        return torch.sigmoid(model(g, s, d)).numpy()


def train(graphs: list[GraphData], kind: str, conv, hidden: int, seed: int, epochs: int = MAX_EPOCHS,
          val: GraphData | None = None) -> tuple[nn.Module, list[dict]]:
    """Full-batch training on the pairs of `graphs`. With `val`, logs val metrics every EVAL_EVERY epochs
    and stops after PATIENCE epochs without a better val AP (returns the model at the last epoch run)."""
    torch.use_deterministic_algorithms(True)  # bit-identical CPU reruns
    torch.manual_seed(seed)
    model = LinkGNN(graphs[0].x.shape[1], hidden, conv)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    log, best_ap, best_ep = [], -1.0, 0
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        # each split's mean BCE counts equally (train and val have similar pair counts)
        loss = sum(F.binary_cross_entropy_with_logits(model(g, *g.pairs[kind][:2]), g.pairs[kind][2]) for g in graphs)
        loss.backward()
        opt.step()
        if val is not None and ep % EVAL_EVERY == 0:
            ev = evaluate(val.pairs[kind][2].numpy(), predict(model, val, kind))
            log.append({"epoch": ep, **ev})
            if ev["ap"] > best_ap:
                best_ap, best_ep = ev["ap"], ep
            elif ep - best_ep >= PATIENCE:
                break
    return model, log


def run(splits: dict[str, Split], positive_only: bool = False, label: str = "",
        convs=tuple(CONVS), seeds=SEEDS, drop_sign_features: bool | None = None) -> tuple[list, list]:
    """Tune (conv, hidden, epochs) on val with seed 42, refit on train + val per seed, test once."""
    g = {name: GraphData(s, positive_only, drop_sign_features) for name, s in splits.items()}
    results, tuning = [], []
    for kind in NEG_KINDS:
        for cname in convs:
            best = None
            for hidden in HIDDEN:
                _, log = train([g["train"]], kind, CONVS[cname], hidden, SEED, val=g["val"])
                top = max(log, key=lambda r: (r["ap"], -r["epoch"]))  # earliest epoch among equal APs
                tuning += [{"variant": label, "negatives": kind, "model": cname, "hidden": hidden, **r} for r in log]
                if best is None or top["ap"] > best[1]["ap"]:
                    best = (hidden, top)
            hidden, top = best
            for seed in seeds:
                model, _ = train([g["train"], g["val"]], kind, CONVS[cname], hidden, seed, epochs=top["epoch"])
                ev = evaluate(g["test"].pairs[kind][2].numpy(), predict(model, g["test"], kind))
                results.append({"variant": label, "negatives": kind, "model": cname, "hidden": hidden,
                                "epochs": top["epoch"], "seed": seed, "val_roc_auc": top["roc_auc"],
                                "val_ap": top["ap"], "val_hits50": top["hits50"],
                                **{f"test_{k}": v for k, v in ev.items()}})
            r = pd.DataFrame(results[-len(seeds):])
            print(label, kind, cname, hidden, top["epoch"], r[["test_roc_auc", "test_ap"]].mean().round(3).to_dict(),
                  flush=True)
    return results, tuning


def summarize(results: list[dict]) -> pd.DataFrame:
    """Per-seed rows plus mean and sd rows (seed = 'mean' / 'sd') for each variant x negatives x model."""
    df = pd.DataFrame(results)
    keys = ["variant", "negatives", "model", "hidden", "epochs"]
    metrics = [c for c in df.columns if c.startswith("test_")]
    agg = []
    for stat in ("mean", "std"):
        a = df.groupby(keys, sort=False)[metrics].agg(stat).reset_index()
        a["seed"] = "mean" if stat == "mean" else "sd"
        if stat == "mean":  # val scores come from the single seed-42 tuning run; not repeated on sd rows
            a = a.merge(df.drop_duplicates(keys)[keys + ["val_roc_auc", "val_ap", "val_hits50"]], on=keys)
        agg.append(a)
    out = pd.concat([df.astype({"seed": str})] + agg, ignore_index=True)
    return out[keys + ["seed", "val_roc_auc", "val_ap", "val_hits50"] + metrics]


def main() -> None:
    results, tuning = run(build_splits(), label="all links")
    summarize(results).drop(columns="variant").round(4).to_csv(RES / "part3_gnn.csv", index=False)
    pd.DataFrame(tuning).drop(columns="variant").round(4).to_csv(RES / "part3_gnn_tuning.csv", index=False)


if __name__ == "__main__":
    main()
