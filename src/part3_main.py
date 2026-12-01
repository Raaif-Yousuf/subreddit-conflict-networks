"""Part 3 / issue #25 (RQ4): main results table and ROC / PR curves for every method.

Re-scores the test pairs of every method with the configuration each method's own script chose on
val (read from its results CSV; nothing is re-tuned and test data are not used for any choice):
  heuristics            part3_heuristics.py (no training)
  feature models        part3_features.py: params from part3_feature_models.csv, refit on train + val
  node2vec              part3_node2vec.py: q, C from part3_node2vec.csv (cached embeddings)
  GNNs                  part3_gnn.py: hidden, epochs from part3_gnn.csv, refit for each of its seeds
The recomputed test metrics are checked against those CSVs (to 4 decimals), so the table cannot
drift from the per-method results.

Table (results/part3_main_table.csv), one row per negatives x method:
  - test ROC-AUC / AP / Hits@50, val ROC-AUC / AP (GNNs: means over seeds)
  - 95% bootstrap intervals for AUC and AP: B resamples of the test pairs' *source subreddits*
    (cluster bootstrap), because pairs that share a source (a habitual attacker) are not independent
  - paired-bootstrap 95% intervals of the AUC / AP difference to the best heuristic, where the best
    heuristic is chosen by val AP (not test). For GNNs every resample averages the metric over the
    seeds, so interval and point estimate measure the same seed-mean.
Figure (figures/part3_curves.{pdf,png}): ROC and precision-recall curves on the test pairs, hard
and random negatives, for the val-best heuristic, both feature models, node2vec concat LR and
GraphSAGE (seed 42).

Run (from src/): python part3_main.py   (~10 min; needs the outputs and caches of part3_heuristics,
part3_features, part3_node2vec and part3_gnn)
"""
import ast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import part3_gnn as gnn
import part3_node2vec as n2v
import plot_style
from part3_features import build_features, make_model, score
from part3_heuristics import HEURISTICS, PairScorer
from part3_task import NEG_KINDS, RES, ROOT, SEED, build_splits, evaluate

FIG = ROOT / "figures"
B = 1000
CURVE_METHODS = ["Logistic Regression", "Gradient Boosting", "node2vec concat LR", "GraphSAGE"]
CURVE_COLORS = [plot_style.SERIES[i] for i in (1, 2, 3, 4, 6)]  # skip blue/red (link signs) and the 2nd green


def test_scores(splits) -> tuple[dict, pd.DataFrame]:
    """{(kind, method): test scores} and the per-method metric rows (val from the methods' CSVs)."""
    scores, rows = {}, []
    test = splits["test"]
    heur_val = pd.read_csv(RES / "part3_heuristics.csv")
    X = PairScorer(test.hist, test.nodes)
    for kind in NEG_KINDS:
        H = X.scores(test.pairs[kind])
        for m in HEURISTICS:
            scores[kind, m] = H[m].to_numpy()
            sel = (heur_val.negatives == kind) & (heur_val.method == m)
            v = heur_val[sel & (heur_val.split == "val")].iloc[0]
            t = heur_val[sel & (heur_val.split == "test")].iloc[0]
            rows.append({"negatives": kind, "family": "heuristic", "method": m, "config": "",
                         "val_roc_auc": v.roc_auc, "val_ap": v.ap, "n_seeds": 1, "_check": t.ap})

    fm = pd.read_csv(RES / "part3_feature_models.csv")
    data = build_features(splits)
    for r in fm.itertuples():
        (Xtr, ytr), (Xva, yva), (Xte, _) = (data[s, r.negatives] for s in ("train", "val", "test"))
        model = make_model(r.model, ast.literal_eval(r.params)).fit(pd.concat([Xtr, Xva]), np.concatenate([ytr, yva]))
        scores[r.negatives, r.model] = score(model, Xte)
        rows.append({"negatives": r.negatives, "family": "feature model", "method": r.model, "config": r.params,
                     "val_roc_auc": r.val_roc_auc, "val_ap": r.val_ap, "n_seeds": 1, "_check": r.test_ap})

    nv = pd.read_csv(RES / "part3_node2vec.csv")
    for r in nv.itertuples():
        aligned, raw = n2v.split_embeddings(splits, r.q)
        p = {s: splits[s].pairs[r.negatives] for s in splits}
        if r.method == "node2vec cosine":
            s_te = n2v.cosine(raw["test"], p["test"])
        else:
            fk = n2v.METHODS[r.method]
            Xs = {s: n2v.pair_features(aligned[s], p[s], fk) for s in splits}
            lr = n2v.make_lr(r.C).fit(np.vstack([Xs["train"], Xs["val"]]),
                                      np.concatenate([p["train"]["y"], p["val"]["y"]]))
            s_te = lr.predict_proba(Xs["test"])[:, 1]
        scores[r.negatives, r.method] = s_te
        rows.append({"negatives": r.negatives, "family": "node2vec", "method": r.method,
                     "config": f"q={r.q}" + ("" if np.isnan(r.C) else f", C={r.C}"),
                     "val_roc_auc": r.val_roc_auc, "val_ap": r.val_ap, "n_seeds": 1, "_check": r.test_ap})

    gn = pd.read_csv(RES / "part3_gnn.csv")
    g = {name: gnn.GraphData(s) for name, s in splits.items()}
    for r in gn[gn.seed == "mean"].itertuples():
        seeds = sorted(gn[(gn.negatives == r.negatives) & (gn.model == r.model)
                          & ~gn.seed.isin(["mean", "sd"])].seed.astype(int), key=lambda s: s != SEED)
        per_seed = []
        for seed in seeds:
            model, _ = gnn.train([g["train"], g["val"]], r.negatives, gnn.CONVS[r.model], int(r.hidden), seed,
                                 epochs=int(r.epochs))
            per_seed.append(gnn.predict(model, g["test"], r.negatives))
        scores[r.negatives, r.model] = per_seed  # list: seed 42 first (curves use it)
        rows.append({"negatives": r.negatives, "family": "GNN", "method": r.model,
                     "config": f"hidden={r.hidden}, epochs={r.epochs}", "val_roc_auc": r.val_roc_auc,
                     "val_ap": r.val_ap, "n_seeds": len(seeds), "_check": r.test_ap})
    return scores, pd.DataFrame(rows)


def _runs(s) -> list:
    return s if isinstance(s, list) else [s]


def bootstrap(y, scores: dict, ref_key, rng, b: int | None = None, groups=None) -> dict:
    """Per-method 95% intervals of AUC / AP, and of the paired difference to scores[ref_key].

    A value of `scores` is one score array, or a list of arrays (one per seed); for a list, each
    resample's metric is the mean over the seeds. With `groups` (one label per pair, e.g. the source
    subreddit) whole groups are resampled with replacement (cluster bootstrap); without it, pairs are
    resampled within each class (stratified)."""
    b = B if b is None else b
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if groups is not None:
        codes, _ = pd.factorize(np.asarray(groups))
        order = np.argsort(codes, kind="stable")
        members = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    keys = list(scores)
    auc = {k: np.empty(b) for k in keys}
    ap = {k: np.empty(b) for k in keys}
    for i in range(b):  # the same resample for every method, so differences are paired
        if groups is None:
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:  # redraw the (practically impossible) resample that holds one class only
            assert 0 < y.sum() < len(y), "need both classes"
            while True:
                idx = np.concatenate([members[g] for g in rng.integers(len(members), size=len(members))])
                if 0 < y[idx].sum() < len(idx):
                    break
        for k in keys:
            runs = _runs(scores[k])
            auc[k][i] = np.mean([roc_auc_score(y[idx], r[idx]) for r in runs])
            ap[k][i] = np.mean([average_precision_score(y[idx], r[idx]) for r in runs])
    q = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))  # noqa: E731
    out = {}
    for k in keys:
        out[k] = {"auc_lo": q(auc[k])[0], "auc_hi": q(auc[k])[1], "ap_lo": q(ap[k])[0], "ap_hi": q(ap[k])[1]}
        if k != ref_key:
            d_auc, d_ap = q(auc[k] - auc[ref_key]), q(ap[k] - ap[ref_key])
            out[k].update({"d_auc_vs_heur_lo": d_auc[0], "d_auc_vs_heur_hi": d_auc[1],
                           "d_ap_vs_heur_lo": d_ap[0], "d_ap_vs_heur_hi": d_ap[1]})
    return out


def main_table(splits, scores: dict, rows: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    out = []
    for kind in NEG_KINDS:
        test_pairs = splits["test"].pairs[kind]
        y = test_pairs["y"].to_numpy()
        sub = rows[rows.negatives == kind]
        heur = sub[sub.family == "heuristic"]
        best_heur = heur.loc[heur.val_ap.idxmax(), "method"]  # chosen on val, not test
        assert "src" in test_pairs, "test pairs need a src column for the cluster bootstrap"
        ci = bootstrap(y, {m: scores[kind, m] for m in sub.method}, best_heur, rng, groups=test_pairs["src"].to_numpy())
        for r in sub.to_dict("records"):
            evs = [evaluate(y, x) for x in _runs(scores[kind, r["method"]])]
            ev = {k: np.mean([e[k] for e in evs]) for k in evs[0]}
            if "_check" in r and not pd.isna(r["_check"]):
                assert abs(ev["ap"] - r["_check"]) < 6e-5, (kind, r["method"], ev["ap"], r["_check"])
            out.append({**{k: v for k, v in r.items() if k != "_check"}, "best_heuristic": r["method"] == best_heur,
                        "test_roc_auc": ev["roc_auc"], "test_ap": ev["ap"], "test_hits50": ev["hits50"],
                        **ci[r["method"]]})
    cols = ["negatives", "family", "method", "config", "n_seeds", "best_heuristic", "test_roc_auc", "auc_lo",
            "auc_hi", "test_ap", "ap_lo", "ap_hi", "test_hits50", "val_roc_auc", "val_ap", "d_auc_vs_heur_lo",
            "d_auc_vs_heur_hi", "d_ap_vs_heur_lo", "d_ap_vs_heur_hi"]
    return pd.DataFrame(out)[cols]


def plot_curves(splits, scores: dict, table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.2))
    for col, kind in enumerate(("hard", "random")):
        y = splits["test"].pairs[kind]["y"].to_numpy()
        heur = table[(table.negatives == kind) & table.best_heuristic].method.iloc[0]
        methods = [heur] + CURVE_METHODS
        for i, m in enumerate(methods):
            s = _runs(scores[kind, m])[0]  # GNN curves: seed 42
            auc = table[(table.negatives == kind) & (table.method == m)].test_roc_auc.iloc[0]
            ap = table[(table.negatives == kind) & (table.method == m)].test_ap.iloc[0]
            label = f"{m}{' (heuristic)' if i == 0 else ''}"
            fpr, tpr, _ = roc_curve(y, s)
            axes[0, col].plot(fpr, tpr, color=CURVE_COLORS[i], lw=1.6, label=f"{label}  AUC {auc:.3f}")
            prec, rec, _ = precision_recall_curve(y, s)
            axes[1, col].plot(rec, prec, color=CURVE_COLORS[i], lw=1.6, label=f"{label}  AP {ap:.3f}")
        axes[0, col].plot([0, 1], [0, 1], color=plot_style.NEUTRAL, lw=1, ls="--")
        axes[1, col].axhline(y.mean(), color=plot_style.NEUTRAL, lw=1, ls="--")
        axes[0, col].set(title=f"ROC, {kind} negatives", xlabel="False positive rate", ylabel="True positive rate",
                         xlim=(0, 1), ylim=(0, 1.01))
        axes[1, col].set(title=f"Precision-recall, {kind} negatives", xlabel="Recall", ylabel="Precision",
                         xlim=(0, 1), ylim=(0.4, 1.01))
        for ax in axes[:, col]:
            ax.legend(loc="lower right" if ax in axes[0] else "lower left")
            ax.grid(True)
    fig.tight_layout()
    plot_style.save(fig, FIG / "part3_curves")


def main() -> None:
    splits = build_splits()
    scores, rows = test_scores(splits)
    table = main_table(splits, scores, rows)
    table.round(4).to_csv(RES / "part3_main_table.csv", index=False)
    plot_curves(splits, scores, table)
    print(table[["negatives", "method", "test_roc_auc", "test_ap", "test_hits50"]].round(3).to_string())


if __name__ == "__main__":
    main()
