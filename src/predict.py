"""Part 3 / issue #25: predict NEW negative links with the trained Part 3 feature model.

The model is the feature model that won on validation AP in part3_feature_models.csv (logistic
regression in both settings), refit on the train + val pairs exactly as in part3_features.py.
It then scores pairs on the graph of all links before --cutoff (default: the end of the data, so
the scores are about the next few months after April 2017). Candidates must have >= 20 links before
the cutoff (part3_task.history_core); pairs that already had a negative link are not "new" and are
skipped. Count features (degrees, common neighbors) grow with the history: the default graph has about
30% more links than the test graph (678,593 vs. 521,752), so count features run past their training range
(ratio features do not).

  --negatives random  "will u attack v at all?" (ranks every possible target; default)
  --negatives hard    "u will link to v: will that link be hostile?" (use for pairs that interact)

Examples (from src/):
  python predict.py --source subredditdrama --top 20
  python predict.py --pairs my_pairs.csv --negatives hard --out scores.csv   # CSV with src,dst columns
Output: printed ranking, and a CSV (default results/part3_predictions.csv) with src, dst, score
(probability), log_odds (the ranking key; probabilities saturate near 1 with random negatives),
plus the three strongest feature contributions when the model is logistic regression.
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from part3_features import FeatureBuilder, build_features, make_model, score
from part3_task import RES, SPLITS, Split, build_splits, history_core, load_edges

DATA_END = "2017-05-01"


def load_model(kind: str, splits: dict[str, Split] | None = None):
    """(name, params, fitted model, feature columns) for the val-best feature model of `kind`."""
    fm = pd.read_csv(RES / "part3_feature_models.csv")
    best = fm[fm.negatives == kind].sort_values("val_ap", ascending=False).iloc[0]
    params = ast.literal_eval(best.params)
    splits = splits or build_splits(("train", "val"))
    data = build_features({s: splits[s] for s in ("train", "val")})
    (Xtr, ytr), (Xva, yva) = data["train", kind], data["val", kind]
    model = make_model(best.model, params).fit(pd.concat([Xtr, Xva]), np.concatenate([ytr, yva]))
    return best.model, params, model, list(Xtr.columns)


def cutoff_split(edges: pd.DataFrame, cutoff: str) -> Split:
    """A Split whose graph is every link among history-core subreddits before `cutoff` (no labels)."""
    core = history_core(edges, cutoff)
    hist = edges[edges["src"].isin(core) & edges["dst"].isin(core) & (edges["ts"] < pd.Timestamp(cutoff))]
    nodes = sorted(set(hist["src"]) | set(hist["dst"]))
    return Split("predict", cutoff, cutoff, hist, nodes, {})


def past_negative(split: Split) -> set:
    """(src, dst) pairs with a negative link before the cutoff: no longer a *first* negative link."""
    neg = split.hist[split.hist["sign"] < 0]
    return set(zip(neg["src"], neg["dst"]))


def filter_pairs(split: Split, pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep user pairs the model can score: both endpoints candidates, src != dst, no earlier negative link."""
    nodes = set(split.nodes)
    ok = pairs["src"].isin(nodes) & pairs["dst"].isin(nodes) & (pairs["src"] != pairs["dst"])
    if (~ok).any():
        print(f"skipping {int((~ok).sum())} pairs with a non-candidate endpoint (or src == dst)")
    old = past_negative(split)
    seen = pd.Series([(a, b) in old for a, b in zip(pairs["src"], pairs["dst"])], index=pairs.index, dtype=bool)
    if (ok & seen).any():
        print(f"skipping {int((ok & seen).sum())} pairs that already had a negative link (not a first link)")
    return pairs[ok & ~seen].reset_index(drop=True)


def candidate_pairs(split: Split, sources: list[str]) -> pd.DataFrame:
    """Every (source, v) with v a candidate, v != source, and no negative link source -> v before."""
    unknown = [s for s in sources if s not in set(split.nodes)]
    if unknown:
        raise SystemExit(f"not a candidate before {split.start} (needs >= 20 earlier links): {unknown}")
    old = past_negative(split)
    rows = [(s, v) for s in sources for v in split.nodes if v != s and (s, v) not in old]
    return pd.DataFrame(rows, columns=["src", "dst"])


def explain(model, X: pd.DataFrame, k: int = 3) -> list[str]:
    """Top-k features pushing the score *up*: largest signed contribution (standardized value x
    coefficient) for a logistic regression pipeline; empty strings for gradient boosting."""
    if not hasattr(model, "steps"):
        return [""] * len(X)
    Z = model[:-1].transform(X)
    contrib = Z * model[-1].coef_.ravel()
    top = np.argsort(-contrib, axis=1)[:, :k]
    return ["; ".join(X.columns[j] for j in row) for row in top]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+", help="rank every possible target of these subreddits")
    ap.add_argument("--pairs", type=Path, help="CSV with src,dst columns to score")
    ap.add_argument("--negatives", choices=("random", "hard"), default="random")
    ap.add_argument("--cutoff", default=DATA_END, help="graph = links before this date (default: data end)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", type=Path, default=RES / "part3_predictions.csv")
    args = ap.parse_args(argv)
    if not args.source and not args.pairs:
        ap.error("give --source or --pairs")
    if pd.Timestamp(args.cutoff) < pd.Timestamp(SPLITS["test"][0]):
        print(f"note: cutoff {args.cutoff} is before the test window; the model was trained on labels up to "
              f"{SPLITS['val'][1]}, so these scores are not out-of-sample")

    name, params, model, cols = load_model(args.negatives)
    split = cutoff_split(load_edges(), args.cutoff)
    if args.pairs:
        pairs = filter_pairs(split, pd.read_csv(args.pairs)[["src", "dst"]])
    else:
        if args.negatives == "hard":
            print("note: hard-negative models were trained on pairs that link in the window; ranking every "
                  "possible target is outside that task (use --pairs with linked pairs, or random negatives)")
        pairs = candidate_pairs(split, args.source)
    if pairs.empty:
        raise SystemExit("no scorable pairs left after filtering")
    X = FeatureBuilder(split).features(pairs)[cols]
    # rank by log-odds: with random negatives many probabilities round to 1.0 and would tie
    out = pairs.assign(score=score(model, X), log_odds=model.decision_function(X),
                       top_features=explain(model, X))
    out = out.sort_values("log_odds", ascending=False).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{name} {params}, {args.negatives} negatives, graph before {args.cutoff}: "
          f"{len(split.nodes)} subreddits, {len(split.hist)} links")
    print(out.head(args.top).to_string())
    print(f"wrote {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()
