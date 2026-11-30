"""Part 3 / issue #19 (RQ4): shared task setup for predicting NEW negative links.

Every Part 3 method (heuristics, feature models, node2vec, GNN) imports this module, so all of
them see the same splits, the same candidate pairs and the same metrics.

Splits (PROJECT_PLAN.md section 2: train <= 2016-06, val 2016-07..09, test 2016-10..2017-04)
  name   graph = links before        label window
  train  2016-04-01                  2016-04-01 .. 2016-06-30
  val    2016-07-01                  2016-07-01 .. 2016-09-30
  test   2016-10-01                  2016-10-01 .. 2017-04-30   (7 months; the data end 2017-04-30)
Each split's graph contains everything before its label window, so no label is ever in a graph.

Candidate subreddits are chosen from history only: subreddits with >= MIN_LINKS links (sent +
received, any partner) before the split's start, the same threshold preprocess.py uses for the
all-data core_nodes.txt. That file is NOT used here, because it counts links in the label windows.
The graph is the links among candidates before the start.

Pairs (directed, src != dst, both endpoints candidates with a link in the graph)
  positive : at least one negative link src -> dst in the label window, and none in the graph period
  "random" : sampled pairs with no link of either sign src -> dst in the label window
  "hard"   : pairs whose label-window links src -> dst are all positive
Both negative kinds exclude pairs with a negative link in the graph period (those can never be
positives, so they are not candidates either). Negatives are sampled 1:1 with the positives
(seed 42, one generator per split). Hard negatives are a different, harder population: these
pairs do interact in the window, so a model must tell an attack from an ordinary link.

Metrics: ROC-AUC, average precision (AP) and Hits@50 (OGB definition: share of positives that
score strictly above the 50th-highest-scoring negative; ties count as misses).

Outputs: results/part3_task_stats.csv (counts per split). Run (from src/): python part3_task.py
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from load import ROOT, aggregate, load_edges

RES = ROOT / "results"
SEED = 42
SPLITS = {
    "train": ("2016-04-01", "2016-07-01"),
    "val": ("2016-07-01", "2016-10-01"),
    "test": ("2016-10-01", "2017-05-01"),
}
NEG_KINDS = ("random", "hard")
MIN_LINKS = 20  # same core threshold as preprocess.py, applied to links before each split's start
HITS_K = 50


@dataclass
class Split:
    name: str
    start: str
    end: str
    hist: pd.DataFrame                     # link rows among history-core subreddits before `start`
    nodes: list[str]                       # candidate endpoints: history-core subreddits with a link in `hist`
    pairs: dict[str, pd.DataFrame]         # NEG_KINDS -> DataFrame(src, dst, y), positives first
    stats: dict = field(default_factory=dict)


def _pair_set(df: pd.DataFrame) -> set:
    return set(zip(df["src"], df["dst"]))


def sample_random_negatives(nodes: list[str], k: int, exclude: set, rng: np.random.Generator) -> pd.DataFrame:
    """k distinct directed pairs (u != v) drawn uniformly from nodes x nodes, none of them in `exclude`."""
    arr = np.asarray(nodes)
    out, seen = [], set()
    while len(out) < k:
        m = 2 * (k - len(out)) + 100
        s, d = arr[rng.integers(0, len(arr), m)], arr[rng.integers(0, len(arr), m)]
        for a, b in zip(s, d):
            if a != b and (a, b) not in exclude and (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b))
                if len(out) == k:
                    break
    return pd.DataFrame(out, columns=["src", "dst"])


def label_pairs(hist: pd.DataFrame, fut: pd.DataFrame, nodes: list[str], rng: np.random.Generator):
    """Positives, random negatives and hard negatives for one split (see module docstring)."""
    node_set = set(nodes)
    fut = fut[fut["src"].isin(node_set) & fut["dst"].isin(node_set) & (fut["src"] != fut["dst"])]
    h = aggregate(hist)
    hist_neg = _pair_set(h[h["neg_w"] > 0])
    f_all = aggregate(fut)
    f = f_all[[p not in hist_neg for p in zip(f_all["src"], f_all["dst"])]]
    pos = f.loc[f["neg_w"] > 0, ["src", "dst"]].reset_index(drop=True)
    k = len(pos)
    rand = sample_random_negatives(nodes, k, hist_neg | _pair_set(f), rng)
    hard_pool = f.loc[(f["neg_w"] == 0) & (f["pos_w"] > 0), ["src", "dst"]].reset_index(drop=True)
    hard = hard_pool.iloc[np.sort(rng.choice(len(hard_pool), min(k, len(hard_pool)), replace=False))]
    pairs = {kind: pd.concat([pos.assign(y=1), neg.assign(y=0)], ignore_index=True)
             for kind, neg in (("random", rand), ("hard", hard.reset_index(drop=True)))}
    stats = {"positives": k, "random_negatives": len(rand), "hard_negatives": len(hard),
             "hard_pool": len(hard_pool), "label_window_pairs": len(f_all),
             "label_pairs_with_past_neg": len(f_all) - len(f),
             "repeat_neg_pairs": int((f_all["neg_w"] > 0).sum()) - k}
    return pairs, stats


def history_core(edges: pd.DataFrame, start: str, min_links: int = MIN_LINKS) -> set:
    """Subreddits with >= min_links links (sent + received, self-links ignored) before `start`."""
    e = edges[(edges["ts"] < pd.Timestamp(start)) & (edges["src"] != edges["dst"])]
    n = pd.concat([e["src"], e["dst"]]).value_counts()
    return set(n.index[n >= min_links])


def build_split(name: str, edges: pd.DataFrame | None = None, core: set | None = None) -> Split:
    """One split, deterministic: the generator is seeded with (SEED, split index).

    `core` overrides the history-only candidate set (used by the tests)."""
    start, end = SPLITS[name]
    if edges is None:
        edges = load_edges()
    if core is None:
        core = history_core(edges, start)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    window = edges[(edges["ts"] >= t0) & (edges["ts"] < t1) & (edges["src"] != edges["dst"])]
    core_e = edges[edges["src"].isin(core) & edges["dst"].isin(core)]
    hist = core_e[core_e["ts"] < t0]
    nodes = sorted(set(hist["src"]) | set(hist["dst"]))
    fut = window[window["src"].isin(core) & window["dst"].isin(core)]
    rng = np.random.default_rng([SEED, list(SPLITS).index(name)])
    pairs, stats = label_pairs(hist, fut, nodes, rng)
    win_neg = aggregate(window[window["sign"] < 0])
    outside = ~(win_neg["src"].isin(nodes) & win_neg["dst"].isin(nodes))
    stats = {"split": name, "graph_end": start, "label_end": end, "graph_nodes": len(nodes),
             "graph_links": len(hist), "label_window_links": len(fut),
             "window_neg_pairs_all_subreddits": len(win_neg),
             "window_neg_pairs_non_candidate": int(outside.sum()), **stats}
    return Split(name, start, end, hist, nodes, pairs, stats)


def build_splits(names=tuple(SPLITS)) -> dict[str, Split]:
    edges = load_edges()
    return {n: build_split(n, edges) for n in names}


def hits_at_k(y, score, k: int = HITS_K) -> float:
    """Share of positives scoring strictly above the k-th highest negative score (OGB Hits@K)."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    neg = score[y == 0]
    if len(neg) < k:
        return float("nan")
    kth = np.partition(neg, len(neg) - k)[len(neg) - k]
    return float(np.mean(score[y == 1] > kth))


def evaluate(y, score) -> dict:
    """ROC-AUC, AP and Hits@50 for one score vector (higher = more likely a new negative link)."""
    return {"roc_auc": roc_auc_score(y, score), "ap": average_precision_score(y, score),
            f"hits{HITS_K}": hits_at_k(y, score)}


def main() -> None:
    splits = build_splits()
    stats = pd.DataFrame([s.stats for s in splits.values()])
    stats.to_csv(RES / "part3_task_stats.csv", index=False)
    print(stats.T.to_string())


if __name__ == "__main__":
    main()
