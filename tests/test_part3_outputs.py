"""Unit tests for Part 3 outputs (#25: main table, predict.py) and the shared figure style (#29).

Run from the repo root: python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import part3_features as pf  # noqa: E402
import part3_main as pm  # noqa: E402
import part3_task as pt  # noqa: E402
import plot_style  # noqa: E402
import predict  # noqa: E402
from test_part3 import _random_edges  # noqa: E402


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "CACHE", tmp_path)


def test_bootstrap_intervals_and_paired_differences():
    rng = np.random.default_rng(0)
    y = np.repeat([1, 0], 100)
    noise = rng.random(200)
    scores = {"ref": noise, "same": noise.copy(), "better": noise + 0.5 * y}
    out = pm.bootstrap(y, scores, "ref", np.random.default_rng(1), b=100)
    assert "d_auc_vs_heur_lo" not in out["ref"]
    assert out["same"]["d_auc_vs_heur_lo"] == out["same"]["d_auc_vs_heur_hi"] == 0  # paired: identical scores
    assert out["better"]["d_auc_vs_heur_lo"] > 0 and out["better"]["d_ap_vs_heur_lo"] > 0
    for k in scores:
        assert out[k]["auc_lo"] <= out[k]["auc_hi"] and out[k]["ap_lo"] <= out[k]["ap_hi"]


def test_cutoff_split_and_candidate_pairs():
    e = _random_edges(seed=7)
    s = predict.cutoff_split(e, "2016-06-01")
    assert s.hist.ts.max() < pd.Timestamp("2016-06-01") and set(s.nodes) <= pt.history_core(e, "2016-06-01")
    src = s.nodes[0]
    c = predict.candidate_pairs(s, [src])
    old = set(zip(s.hist.src[s.hist.sign < 0], s.hist.dst[s.hist.sign < 0]))
    assert (c.src == src).all() and src not in set(c.dst)
    assert not set(zip(c.src, c.dst)) & old                                # only NEW negative pairs
    assert len(c) == len(s.nodes) - 1 - len({d for a, d in old if a == src and d != src})
    with pytest.raises(SystemExit):
        predict.candidate_pairs(s, ["not_a_subreddit"])


def test_explain_ranks_largest_contributions():
    X = pd.DataFrame({"a": [0.0, 1, 2, 3], "b": [3.0, 2, 1, 0], "c": [0.0, 0, 0, 1]})
    y = np.array([0, 0, 1, 1])
    model = pf.make_model("Logistic Regression", {"C": 1.0}).fit(X, y)
    top = predict.explain(model, X, k=1)
    contrib = model[:-1].transform(X) * model[-1].coef_.ravel()  # standardized value x coefficient
    assert top == [X.columns[i] for i in contrib.argmax(1)]
    assert predict.explain(model, X, k=3)[0].count(";") == 2
    gb = pf.make_model("Gradient Boosting", {"learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 1})
    assert predict.explain(gb.fit(X, y), X) == [""] * 4                    # no contributions for boosting


def test_plot_style_save_is_reproducible(tmp_path):
    import matplotlib.pyplot as plt
    for name in ("a", "b"):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], color=plot_style.NEGATIVE)
        plot_style.save(fig, tmp_path / name)
    assert (tmp_path / "a.pdf").read_bytes() == (tmp_path / "b.pdf").read_bytes()
    assert (tmp_path / "a.png").exists() and plt.rcParams["axes.spines.top"] is False


def test_filter_pairs_drops_past_negative_and_unknown_pairs():
    e = _random_edges(seed=7)
    s = predict.cutoff_split(e, "2016-06-01")
    old = sorted(predict.past_negative(s))
    a, b = s.nodes[0], s.nodes[1]
    fresh = next((u, v) for u in s.nodes for v in s.nodes if u != v and (u, v) not in set(old))
    pairs = pd.DataFrame([old[0], fresh, ("not_a_subreddit", b), (a, a)], columns=["src", "dst"])
    kept = predict.filter_pairs(s, pairs)
    assert list(zip(kept.src, kept.dst)) == [fresh]


def test_bootstrap_averages_seed_lists():
    y = np.repeat([1, 0], 50)
    rng = np.random.default_rng(0)
    s1, s2 = rng.random(100) + 0.3 * y, rng.random(100) + 0.3 * y
    out = pm.bootstrap(y, {"ref": s1, "multi": [s1, s2]}, "ref", np.random.default_rng(1), b=200)
    lo, hi = out["multi"]["auc_lo"], out["multi"]["auc_hi"]
    from sklearn.metrics import roc_auc_score
    assert lo <= (roc_auc_score(y, s1) + roc_auc_score(y, s2)) / 2 <= hi


class _FakeSplit:
    def __init__(self, ys):
        self.pairs = {k: pd.DataFrame({"y": y, "src": np.arange(len(y)) % 30}) for k, y in ys.items()}


def test_main_table_picks_best_heuristic_on_val_and_averages_seeds():
    rng = np.random.default_rng(3)
    y = np.repeat([1, 0], 60)
    good, bad = rng.random(120) + 0.8 * y, rng.random(120) + 0.1 * y
    seeds = [rng.random(120) + 0.4 * y for _ in range(3)]
    splits = {"test": _FakeSplit({k: y for k in pt.NEG_KINDS})}
    scores, rows = {}, []
    for k in pt.NEG_KINDS:
        # "val_best" has the higher val AP but the worse test scores: the choice must follow val
        scores[k, "val_best"], scores[k, "test_best"], scores[k, "gnn"] = bad, good, seeds
        rows += [{"negatives": k, "family": "heuristic", "method": "val_best", "config": "", "val_roc_auc": .9,
                  "val_ap": .9, "n_seeds": 1},
                 {"negatives": k, "family": "heuristic", "method": "test_best", "config": "", "val_roc_auc": .5,
                  "val_ap": .5, "n_seeds": 1},
                 {"negatives": k, "family": "GNN", "method": "gnn", "config": "", "val_roc_auc": .7,
                  "val_ap": .7, "n_seeds": 3, "_check": np.mean([pt.evaluate(y, s)["ap"] for s in seeds])}]
    monkey_b, pm.B = pm.B, 50
    try:
        t = pm.main_table(splits, scores, pd.DataFrame(rows))
    finally:
        pm.B = monkey_b
    for k in pt.NEG_KINDS:
        sub = t[t.negatives == k].set_index("method")
        assert sub.best_heuristic.to_dict() == {"val_best": True, "test_best": False, "gnn": False}
        assert np.isnan(sub.loc["val_best", "d_auc_vs_heur_lo"]) and sub.loc["test_best", "d_auc_vs_heur_lo"] > 0
        mean_auc = np.mean([pt.evaluate(y, s)["roc_auc"] for s in seeds])
        assert sub.loc["gnn", "test_roc_auc"] == pytest.approx(mean_auc)
        assert sub.loc["gnn", "auc_lo"] <= mean_auc <= sub.loc["gnn", "auc_hi"]
    assert list(t.columns[:3]) == ["negatives", "family", "method"]


def test_committed_main_table_matches_per_method_results():
    """Data-free: the committed main table agrees with every per-method results CSV (4 decimals)."""
    res = pt.RES
    t = pd.read_csv(res / "part3_main_table.csv")
    h = pd.read_csv(res / "part3_heuristics.csv")
    fm = pd.read_csv(res / "part3_feature_models.csv")
    nv = pd.read_csv(res / "part3_node2vec.csv")
    gn = pd.read_csv(res / "part3_gnn.csv")
    expected = []
    for r in h[h.split == "test"].itertuples():
        expected.append((r.negatives, r.method, r.roc_auc, r.ap))
    expected += [(r.negatives, r.model, r.test_roc_auc, r.test_ap) for r in fm.itertuples()]
    expected += [(r.negatives, r.method, r.test_roc_auc, r.test_ap) for r in nv.itertuples()]
    expected += [(r.negatives, r.model, r.test_roc_auc, r.test_ap) for r in gn[gn.seed == "mean"].itertuples()]
    assert len(expected) == len(t)
    for kind, m, auc, ap in expected:
        row = t[(t.negatives == kind) & (t.method == m)].iloc[0]
        assert abs(row.test_roc_auc - auc) <= 1e-4 and abs(row.test_ap - ap) <= 1e-4, (kind, m)
        assert row.auc_lo <= row.test_roc_auc <= row.auc_hi


def test_predict_exits_cleanly_when_no_pairs_left(tmp_path, monkeypatch):
    e = _random_edges(seed=7)
    monkeypatch.setattr(predict, "load_model", lambda kind: ("LR", {}, None, []))
    monkeypatch.setattr(predict, "load_edges", lambda: e)
    f = tmp_path / "pairs.csv"
    pd.DataFrame({"src": ["not_a_subreddit"], "dst": ["also_not"]}).to_csv(f, index=False)
    with pytest.raises(SystemExit, match="no scorable pairs"):
        predict.main(["--pairs", str(f), "--cutoff", "2016-06-01", "--out", str(tmp_path / "o.csv")])


def test_cluster_bootstrap_is_wider_when_groups_share_scores():
    # 12 sources x 25 pairs; a source's score and its share of positives both come from one source
    # trait (a habitual attacker), so the AUC rests on 12 independent units, not 300 pairs
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(12), 25)
    trait = rng.normal(size=12)
    y = (rng.random(300) < 1 / (1 + np.exp(-2 * trait[groups]))).astype(int)
    s = trait[groups] + 0.05 * rng.random(300)
    scores = {"ref": rng.random(300), "m": s}
    flat = pm.bootstrap(y, scores, "ref", np.random.default_rng(1), b=300)["m"]
    clus = pm.bootstrap(y, scores, "ref", np.random.default_rng(1), b=300, groups=groups)["m"]
    assert clus["auc_hi"] - clus["auc_lo"] > flat["auc_hi"] - flat["auc_lo"]


def test_heuristic_diagnostics_shares():
    import part3_heuristics as ph
    d = ph.diagnostics(pt.build_split("test", _random_edges(seed=7)))
    assert set(d.negatives) == set(pt.NEG_KINDS)
    assert d[["share_no_common_neighbor", "share_retaliation"]].apply(lambda c: c.between(0, 1)).all().all()
    pos = d[d.pairs == "positives"]
    assert (pos.n.to_numpy() == pos.n.iloc[0]).all()  # both negative kinds share the same positives


def test_ablation_paired_bootstrap_grouped_and_identical():
    import part3_ablations as pa
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(30), 6)
    y = np.tile([1, 1, 1, 0, 0, 0], 30)
    s = rng.random(180) + 0.5 * y
    same = pa.paired_bootstrap(y, s, s, np.random.default_rng(0), b=50, groups=groups)
    assert same["d_auc_lo"] == same["d_auc_hi"] == 0
    better = pa.paired_bootstrap(y, s, s + y, np.random.default_rng(0), b=50, groups=groups)
    assert better["d_auc_lo"] > 0


def test_bootstrap_redraws_single_class_resamples():
    # two groups, one all-positive, one all-negative: half the cluster resamples hold one class only
    y = np.array([1] * 5 + [0] * 5)
    s = np.arange(10, dtype=float)
    out = pm.bootstrap(y, {"ref": s, "m": -s}, "ref", np.random.default_rng(0), b=20, groups=np.repeat([0, 1], 5))
    # without the redraw roc_auc_score raises on a one-class resample; with it every resample is valid
    assert out["ref"]["auc_lo"] == out["ref"]["auc_hi"] == 0.0 and out["m"]["auc_lo"] == out["m"]["auc_hi"] == 1.0


def test_source_concentration_top_sender_and_empty_cell():
    import part2_temporal as p2t
    ts = pd.to_datetime(["2016-11-01"] * 6 + ["2015-01-01"] * 2)
    e = pd.DataFrame({"src": ["a", "a", "a", "b", "b", "a", "b", "a"], "dst": ["x"] * 8,
                      "sign": [-1, -1, -1, -1, 1, 1, -1, 1], "ts": ts})
    fixed = pd.Series({"a": 0, "b": 0, "x": 1})
    d = p2t.source_concentration(e, fixed, 0, 1, "2016Q4")
    assert d.iloc[0]["sender"] == "a" and d.iloc[0]["sender_negative_since"] == 3 and d.iloc[0]["n_negative_since"] == 4
    assert d.iloc[0]["cell_rate_without_top"] == pytest.approx(2 / 3)  # b: 2 of 3 links negative
    assert p2t.source_concentration(e, fixed, 1, 0, "2016Q4").empty


def test_ablation_bootstrap_redraws_single_class_resamples():
    import part3_ablations as pa
    y = np.array([1] * 5 + [0] * 5)
    s = np.arange(10, dtype=float)
    out = pa.paired_bootstrap(y, s, -s, np.random.default_rng(0), b=20, groups=np.repeat([0, 1], 5))
    assert out["d_auc_lo"] == out["d_auc_hi"] == 1.0  # AUC 0 -> 1 on every valid resample
    with pytest.raises(AssertionError):
        pa.paired_bootstrap(np.ones(10), s, s, np.random.default_rng(0), b=5, groups=np.repeat([0, 1], 5))


def test_main_table_requires_src_for_cluster_bootstrap():
    class NoSrc:
        pairs = {k: pd.DataFrame({"y": [1, 0]}) for k in pt.NEG_KINDS}
    rows = pd.DataFrame([{"negatives": k, "family": "heuristic", "method": "h", "config": "", "val_roc_auc": .5,
                          "val_ap": .5, "n_seeds": 1} for k in pt.NEG_KINDS])
    with pytest.raises(AssertionError, match="src column"):
        pm.main_table({"test": NoSrc()}, {(k, "h"): np.array([.9, .1]) for k in pt.NEG_KINDS}, rows)
