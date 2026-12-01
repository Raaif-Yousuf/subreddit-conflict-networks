"""Part 3 / issue #24 (RQ4): ablations — negative edges in the input graph, and the community features.

Same splits, pairs, tuning protocol and metrics as the main methods (part3_task.py); only the input
changes. Every row is re-tuned on val and tested once.

Input-graph ablation (does the model need to see negative links?)
  all links, signed    the main setting: every link, and the features that use signs (NEGATIVITY in
                       part3_features.py: retaliation, attacker x target, negative counts and ratios,
                       community negativity rates)
  all links, unsigned  same graph, sign features removed (the model sees who linked, not how; only
                       same_community still comes from Leiden on positive links)
  positive links only  negative links removed from the graph itself, sign features removed
  for: logistic regression and gradient boosting (feature models), node2vec Hadamard / concat LR,
  GraphSAGE (its node features lose the negative counts and ratios when unsigned / positive-only).
Community ablation (feature models, main setting)
  - same_community      drop the same-community indicator only
  - community features  drop all four community features (same_community and the three rates)

Uncertainty: for the feature models, paired cluster bootstrap (B resamples of the test pairs' source
subreddits, as in part3_main.py) of the test AUC and AP difference to the main setting, with 95%
percentile intervals.
GraphSAGE rows are means over its seeds, with the seed sd.

Outputs: results/part3_ablations.csv
Run (from src/): python part3_ablations.py   (~45 min; reuses the node2vec / node-stat caches)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import part3_gnn as gnn
import part3_node2vec as n2v
from part3_features import COMMUNITY, GRIDS, NEGATIVITY, build_features, score, tune_and_test
from part3_task import NEG_KINDS, RES, SEED, build_splits

B = 1000
GRAPH_VARIANTS = {"all links, signed": (False, False), "all links, unsigned": (False, True),
                  "positive links only": (True, True)}  # (positive_only graph, drop sign features)
COMMUNITY_VARIANTS = {"- same_community": ["same_community"], "- community features": COMMUNITY}


def paired_bootstrap(y, s_ref, s_alt, rng, b: int | None = None, groups=None) -> dict:
    """95% percentile intervals of AUC(alt) - AUC(ref) and AP(alt) - AP(ref). With `groups` (e.g. the
    source subreddit of each pair) whole groups are resampled (cluster bootstrap); otherwise pairs are
    resampled within each class (stratified)."""
    b = B if b is None else b  # read at call time, so B can be changed (e.g. in tests)
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if groups is not None:
        codes, _ = pd.factorize(np.asarray(groups))
        order = np.argsort(codes, kind="stable")
        members = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    d_auc, d_ap = np.empty(b), np.empty(b)
    for i in range(b):
        if groups is None:
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:  # redraw the (practically impossible) resample that holds one class only
            assert 0 < y.sum() < len(y), "need both classes"
            while True:
                idx = np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))])
                if 0 < y[idx].sum() < len(idx):
                    break
        yy = y[idx]
        d_auc[i] = roc_auc_score(yy, s_alt[idx]) - roc_auc_score(yy, s_ref[idx])
        d_ap[i] = average_precision_score(yy, s_alt[idx]) - average_precision_score(yy, s_ref[idx])
    return {"d_auc_lo": np.percentile(d_auc, 2.5), "d_auc_hi": np.percentile(d_auc, 97.5),
            "d_ap_lo": np.percentile(d_ap, 2.5), "d_ap_hi": np.percentile(d_ap, 97.5)}


def feature_ablations(splits) -> list[dict]:
    data = {False: build_features(splits), True: build_features(splits, positive_only=True)}
    variants = {name: (data[pos_only], NEGATIVITY if drop else []) for name, (pos_only, drop) in GRAPH_VARIANTS.items()}
    variants.update({name: (data[False], cols) for name, cols in COMMUNITY_VARIANTS.items()})
    rows, rng = [], np.random.default_rng(SEED)
    for kind in NEG_KINDS:
        for mname in GRIDS:
            ref = None
            for vname, (d, drop) in variants.items():
                cols = [c for c in d["train", kind][0].columns if c not in drop]
                row, _, final, _ = tune_and_test(d, kind, mname, cols)
                Xte, yte = d["test", kind]
                s = score(final, Xte[cols])
                ab = "input graph" if vname in GRAPH_VARIANTS else "community"
                out = {"ablation": ab, "variant": vname, "method": mname, "negatives": kind,
                       "n_features": len(cols), "params": row["params"],
                       **{k: v for k, v in row.items() if k.startswith(("val_", "test_"))}}
                if ref is None:
                    ref = s
                else:
                    out.update(paired_bootstrap(yte, ref, s, rng, groups=splits["test"].pairs[kind]["src"]))
                rows.append(out)
                print(vname, mname, kind, round(out["test_roc_auc"], 3), round(out["test_ap"], 3), flush=True)
    return rows


def node2vec_ablations(splits) -> list[dict]:
    rows = []
    for vname, pos_only in (("all links, signed", False), ("positive links only", True)):
        # node2vec never reads signs, so "all links, signed" and "all links, unsigned" are the same run
        res, _ = n2v.run(splits, positive_only=pos_only, label=vname)
        for r in res:
            if r["method"] != "node2vec cosine":
                rows.append({"ablation": "input graph", "variant": vname, "method": r["method"],
                             "negatives": r["negatives"], "params": f"q={r['q']}, C={r['C']}",
                             **{k: v for k, v in r.items() if k.startswith(("val_", "test_"))}})
    return rows


def gnn_ablations(splits) -> list[dict]:
    rows = []
    for vname, (pos_only, drop) in GRAPH_VARIANTS.items():
        res, _ = gnn.run(splits, positive_only=pos_only, drop_sign_features=drop, label=vname, convs=("GraphSAGE",))
        df = gnn.summarize(res)
        for kind in NEG_KINDS:
            m = df[(df["negatives"] == kind) & (df["seed"] == "mean")].iloc[0]
            sd = df[(df["negatives"] == kind) & (df["seed"] == "sd")].iloc[0]
            rows.append({"ablation": "input graph", "variant": vname, "method": "GraphSAGE", "negatives": kind,
                         "params": f"hidden={m['hidden']}, epochs={m['epochs']}, seeds={len(gnn.SEEDS)}",
                         **{k: m[k] for k in m.index if k.startswith(("val_", "test_"))},
                         "test_roc_auc_sd": sd["test_roc_auc"], "test_ap_sd": sd["test_ap"]})
    return rows


def main() -> None:
    splits = build_splits()
    rows = feature_ablations(splits) + node2vec_ablations(splits) + gnn_ablations(splits)
    df = pd.DataFrame(rows)
    order = ["ablation", "variant", "method", "negatives", "n_features", "params"]
    df = df[order + [c for c in df.columns if c not in order]]
    df.round(4).to_csv(RES / "part3_ablations.csv", index=False)


if __name__ == "__main__":
    main()
