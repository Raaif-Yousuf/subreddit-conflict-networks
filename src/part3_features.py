"""Part 3 / issue #21 (RQ4): feature models (logistic regression, gradient boosting) on pair features.

Pair features for (u, v), all computed from the split's graph only (part3_task.py), so no
feature ever sees a label-window link:
  - the heuristics of part3_heuristics.py (Source negativity is left out: it equals u_neg_out)
  - Part 1 node stats of u and of v (part1_roles.node_roles on the split's graph): out/in degree,
    links out/in, negative links out/in, negative ratios, PageRank, betweenness
  - Part 2 community features: Leiden on the split graph's positive links (part2_communities),
    then same_community and smoothed negative-link rates: links sent by comm(u), links received
    by comm(v), and links comm(u) -> comm(v). Rates are shrunk toward the global rate with SMOOTH
    pseudo-links. Subreddits without a positive link get community -1, which never counts as
    "same" and uses the global rate.
  The all-data Part 2 file (results/part2_node_community.csv) is NOT used: it was built from links
  in the val and test windows too.

Protocol: models are fit on the train split, hyperparameters are chosen by validation AP, then the
chosen model is refit on train + val rows and evaluated once on test. One model per negative kind.

Outputs
- results/part3_feature_models.csv      chosen config, val and test ROC-AUC / AP / Hits@50
- results/part3_feature_tuning.csv      every config's validation scores
- results/part3_feature_importance.csv  LR standardized coefficients; GB permutation importance (val AP drop,
                                        model fit on train only, so test data are never reused)
Run (from src/): python part3_features.py
"""
import itertools

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import part2_communities as pc
from load import PROC, aggregate
from part1_roles import node_roles
from part3_heuristics import PairScorer
from part3_task import NEG_KINDS, RES, SEED, Split, build_splits, evaluate

NODE_STATS = ["out_degree", "in_degree", "links_out", "links_in", "neg_out", "neg_in",
              "neg_out_ratio", "neg_in_ratio", "pagerank", "betweenness"]
COMMUNITY = ["same_community", "src_comm_neg_rate", "dst_comm_neg_in_rate", "comm_pair_neg_rate"]
# features that need link signs; dropped in the sign-blind and positive-only ablations (#24)
NEGATIVITY = ["Retaliation", "Attacker x Target",
              *[f"{s}_{c}" for s in "uv" for c in ("neg_out", "neg_in", "neg_out_ratio", "neg_in_ratio")],
              "src_comm_neg_rate", "dst_comm_neg_in_rate", "comm_pair_neg_rate"]
CACHE = PROC / "part3_cache"  # git-ignored; node stats (betweenness is slow) keyed by a hash of the graph
SMOOTH = 20  # pseudo-links at the global negative rate added to every community rate
GRIDS = {
    "Logistic Regression": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)],
    "Gradient Boosting": [{"learning_rate": lr, "max_leaf_nodes": m, "min_samples_leaf": s}
                          for lr, m, s in itertools.product((0.03, 0.1), (7, 15, 31), (20, 100))],
}


def split_communities(hist: pd.DataFrame, nodes: list[str]) -> pd.Series:
    """Leiden (seed 42) on the positive links of one split's graph; -1 for nodes without a positive link."""
    und = pc.undirected_weights(hist, "positive")
    members = sorted(set(und["a"]) | set(und["b"]))
    memb = pd.Series(pc.leiden(pc.to_igraph(members, und)), index=members)
    return memb.reindex(nodes).fillna(-1).astype(int)


def community_rates(hist: pd.DataFrame, comm: pd.Series) -> dict:
    """Smoothed negative-link rates by source community, target community and community pair."""
    hist = hist[hist["src"] != hist["dst"]]  # self-links are dropped everywhere else too
    df = pd.DataFrame({"cs": comm[hist["src"]].to_numpy(), "cd": comm[hist["dst"]].to_numpy(),
                       "neg": (hist["sign"].to_numpy() < 0).astype(float)})
    g = df["neg"].mean()

    def rate(keys):
        t = df.groupby(keys)["neg"].agg(["sum", "count"])
        return (t["sum"] + SMOOTH * g) / (t["count"] + SMOOTH)

    return {"global": g, "src": rate("cs"), "dst": rate("cd"), "pair": rate(["cs", "cd"])}


def community_features(cu: np.ndarray, cv: np.ndarray, rates: dict) -> dict:
    """same_community and the three smoothed rates for pairs with communities cu -> cv (-1 = none)."""
    g = rates["global"]
    pair = rates["pair"].reindex(pd.MultiIndex.from_arrays([cu, cv])).fillna(g).to_numpy()
    return {
        "same_community": ((cu == cv) & (cu >= 0)).astype(float),
        "src_comm_neg_rate": np.where(cu >= 0, rates["src"].reindex(cu).fillna(g).to_numpy(), g),
        "dst_comm_neg_in_rate": np.where(cv >= 0, rates["dst"].reindex(cv).fillna(g).to_numpy(), g),
        "comm_pair_neg_rate": np.where((cu >= 0) & (cv >= 0), pair, g),
    }


def input_graph(split: Split, positive_only: bool = False) -> pd.DataFrame:
    """The split's link rows without self-links; positive links only for the #24 ablation."""
    h = split.hist[split.hist["src"] != split.hist["dst"]]
    return h[h["sign"] > 0] if positive_only else h


def cached_node_stats(split: Split, positive_only: bool = False) -> pd.DataFrame:
    """part1_roles.node_roles on the split's input graph (NODE_STATS, NaN -> 0), cached on disk.

    The cache key is a hash of the input links, so a different graph never reuses a stale file."""
    hist = input_graph(split, positive_only)
    key = pd.util.hash_pandas_object(hist[["src", "dst", "sign"]], index=False).sum() % (1 << 48)
    path = CACHE / f"stats_{len(split.nodes)}_{len(hist)}_{key:x}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    agg = aggregate(hist)
    G = nx.DiGraph()
    G.add_nodes_from(split.nodes)
    G.add_edges_from((r.src, r.dst, {"pos_w": r.pos_w, "neg_w": r.neg_w}) for r in agg.itertuples(index=False))
    st = node_roles(G)[NODE_STATS].fillna(0.0)
    CACHE.mkdir(parents=True, exist_ok=True)
    st.to_parquet(path)
    return st


class FeatureBuilder:
    """All pair features for one split (heuristics + node stats + community features).

    positive_only=True (#24 ablation) computes everything from the positive links only and drops the
    NEGATIVITY features, which would be constant. Communities use positive links in both cases."""

    def __init__(self, split: Split, positive_only: bool = False):
        self.positive_only = positive_only
        self.scorer = PairScorer(input_graph(split, positive_only), split.nodes)
        self.stats = cached_node_stats(split, positive_only)
        self.comm = split_communities(split.hist, split.nodes)
        self.rates = community_rates(split.hist, self.comm)

    def features(self, pairs: pd.DataFrame) -> pd.DataFrame:
        X = self.scorer.scores(pairs).drop(columns="Source negativity")  # identical to u_neg_out
        for side, col in (("u", "src"), ("v", "dst")):
            X[[f"{side}_{c}" for c in NODE_STATS]] = self.stats.loc[pairs[col]].to_numpy()
        cu, cv = self.comm[pairs["src"]].to_numpy(), self.comm[pairs["dst"]].to_numpy()
        for c, val in community_features(cu, cv, self.rates).items():
            X[c] = val
        return X.drop(columns=NEGATIVITY) if self.positive_only else X


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(name: str, params: dict):
    if name == "Logistic Regression":  # signed log1p tames the heavy-tailed counts
        return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(),
                             LogisticRegression(max_iter=5000, **params))
    return HistGradientBoostingClassifier(max_iter=300, random_state=SEED, **params)


def score(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def build_features(splits: dict[str, Split], positive_only: bool = False) -> dict:
    data = {}
    for name, split in splits.items():
        fb = FeatureBuilder(split, positive_only)
        for kind in NEG_KINDS:
            p = split.pairs[kind]
            data[name, kind] = (fb.features(p), p["y"].to_numpy())
        print(name, "features done", flush=True)
    return data


def tune_and_test(data: dict, kind: str, mname: str, cols: list[str] | None = None):
    """Fit on train, pick params by val AP, refit on train + val, score test.

    Returns (row, tuning, final, params); test data are used only for the final score."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (data[s, kind] for s in ("train", "val", "test"))
    if cols is not None:
        Xtr, Xva, Xte = Xtr[cols], Xva[cols], Xte[cols]
    tuning, best = [], None
    for params in GRIDS[mname]:
        ev = evaluate(yva, score(make_model(mname, params).fit(Xtr, ytr), Xva))
        tuning.append({"negatives": kind, "model": mname, "params": str(params), **ev})
        if best is None or ev["ap"] > best[1]["ap"]:  # strict: on a tie the earlier (simpler) config wins
            best = (params, ev)
    params, val_ev = best
    final = make_model(mname, params).fit(pd.concat([Xtr, Xva]), np.concatenate([ytr, yva]))
    test_ev = evaluate(yte, score(final, Xte))
    row = {"negatives": kind, "model": mname, "params": str(params),
           **{f"val_{k}": v for k, v in val_ev.items()}, **{f"test_{k}": v for k, v in test_ev.items()}}
    return row, tuning, final, params


def main() -> None:
    data = build_features(build_splits())
    cols = list(data["train", "random"][0].columns)
    results, tuning, importance = [], [], []
    for kind in NEG_KINDS:
        (Xtr, ytr), (Xva, yva) = data["train", kind], data["val", kind]
        for mname in GRIDS:
            row, tun, final, params = tune_and_test(data, kind, mname)
            results.append(row)
            tuning += tun
            if mname == "Logistic Regression":
                importance += [{"negatives": kind, "model": mname, "feature": c, "value": w,
                                "kind": "standardized coefficient"} for c, w in zip(cols, final[-1].coef_.ravel())]
            else:
                train_only = make_model(mname, params).fit(Xtr, ytr)
                pi = permutation_importance(train_only, Xva, yva, scoring="average_precision", n_repeats=5,
                                            random_state=SEED)
                importance += [{"negatives": kind, "model": mname, "feature": c, "value": v,
                                "kind": "val AP drop when permuted"} for c, v in zip(cols, pi.importances_mean)]
            print(kind, mname, row["params"], {k: round(v, 3) for k, v in row.items() if k.startswith("test")},
                  flush=True)

    pd.DataFrame(results).round(4).to_csv(RES / "part3_feature_models.csv", index=False)
    pd.DataFrame(tuning).round(4).to_csv(RES / "part3_feature_tuning.csv", index=False)
    imp = pd.DataFrame(importance)
    imp["rank"] = imp.groupby(["negatives", "model"])["value"].transform(lambda s: s.abs().rank(ascending=False))
    imp.sort_values(["negatives", "model", "rank"]).round(4).to_csv(RES / "part3_feature_importance.csv", index=False)


if __name__ == "__main__":
    main()
