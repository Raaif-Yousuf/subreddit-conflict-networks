"""Unit tests for the Part 3 task setup, heuristics and feature helpers on hand-built inputs (no data/ needed).

Run from the repo root: python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import part3_features as pf  # noqa: E402
import part3_heuristics as ph  # noqa: E402
import part3_task as pt  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    """Keep the on-disk caches of the real pipeline out of the tests."""
    monkeypatch.setattr(pf, "CACHE", tmp_path)


def _edges(rows, ts="2016-01-01"):
    """Rows are (src, dst, sign) or (src, dst, sign, ts); `ts` is the default timestamp."""
    return pd.DataFrame([{"src": r[0], "dst": r[1], "sign": r[2], "ts": pd.Timestamp(r[3] if len(r) > 3 else ts)}
                         for r in rows])


def test_label_pairs_definitions():
    hist = _edges([("a", "b", -1), ("a", "c", 1), ("b", "c", 1), ("c", "d", 1), ("d", "e", 1)])
    fut = _edges([("a", "b", -1),               # old negative pair -> never a candidate
                  ("a", "c", -1), ("a", "c", 1),  # new negative (mixed signs still positive)
                  ("c", "a", 1),                 # positive-only -> hard negative pool
                  ("b", "d", -1),                # new negative
                  ("e", "x", -1),                # x has no history -> dropped
                  ("d", "d", -1)], ts="2016-05-01")
    nodes = sorted(set(hist.src) | set(hist.dst))
    pairs, st = pt.label_pairs(hist, fut, nodes, np.random.default_rng(0))
    r, h = pairs["random"], pairs["hard"]
    pos = set(zip(r.src[r.y == 1], r.dst[r.y == 1]))
    assert pos == {("a", "c"), ("b", "d")} and st["positives"] == 2
    assert set(zip(h.src[h.y == 0], h.dst[h.y == 0])) == {("c", "a")}  # pool smaller than k: all of it
    rneg = set(zip(r.src[r.y == 0], r.dst[r.y == 0]))
    window = {("a", "b"), ("a", "c"), ("c", "a"), ("b", "d")}
    assert len(rneg) == 2 and not rneg & window and all(a != b for a, b in rneg)
    assert st["label_pairs_with_past_neg"] == 1


def test_sample_random_negatives_excludes():
    nodes = list("abcd")
    excl = {(a, b) for a in nodes for b in nodes if a != b} - {("a", "b"), ("c", "d")}
    out = pt.sample_random_negatives(nodes, 2, excl, np.random.default_rng(1))
    assert set(zip(out.src, out.dst)) == {("a", "b"), ("c", "d")}


def test_build_split_has_no_leakage():
    e = _edges([("a", "b", 1, "2016-03-01"), ("b", "c", 1, "2016-03-02"), ("c", "a", 1, "2016-03-03"),
                ("a", "c", -1, "2016-05-01"), ("b", "a", -1, "2016-07-02")])
    s = pt.build_split("train", e, {"a", "b", "c"})
    assert s.hist.ts.max() < pd.Timestamp("2016-04-01")
    r = s.pairs["random"]
    assert set(zip(r.src[r.y == 1], r.dst[r.y == 1])) == {("a", "c")}  # the July link is outside the window


def test_hits_at_k():
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([5, 3, 2, 4, 2, 1])
    assert pt.hits_at_k(y, s, k=1) == 1 / 3      # only 5 beats the top negative (4)
    assert pt.hits_at_k(y, s, k=2) == 2 / 3      # 2nd negative scores 2; the tie at 2 is a miss
    assert np.isnan(pt.hits_at_k(y, s, k=4))
    ev = pt.evaluate(y, s)
    assert set(ev) == {"roc_auc", "ap", "hits50"} and np.isnan(ev["hits50"])


def test_pair_scorer_values():
    # undirected: a-b, a-c, b-c, c-d ; negatives b->a (x2), c->d
    hist = _edges([("a", "b", 1), ("b", "a", -1), ("b", "a", -1), ("a", "c", 1), ("a", "c", 1),
                   ("b", "c", 1), ("c", "d", -1), ("d", "d", -1)])
    sc = ph.PairScorer(hist, list("abcd"))
    X = sc.scores(pd.DataFrame({"src": ["a", "a", "c"], "dst": ["b", "d", "a"]}))
    assert X["Common Neighbors"].tolist() == [1, 1, 1]           # a,b share c; a,d share c; c,a share b
    assert np.isclose(X["Jaccard"][0], 1 / 3) and np.isclose(X["Jaccard"][1], 1 / 2)
    assert np.isclose(X["Adamic-Adar"][0], 1 / np.log(3))         # c has degree 3
    assert X["Preferential Attachment"].tolist() == [4, 2, 6]
    assert X["Retaliation"].tolist() == [1, 0, 0]                 # b attacked a, so a -> b is retaliation
    assert X["Prior positive link"].tolist() == [1, 0, 0]
    assert X["Source negativity"].tolist() == [0, 0, 1]           # self-loop d->d ignored
    assert X["Attacker x Target"].tolist() == [0, 0, 2]           # c sent 1, a received 2


def test_community_features_smoothing_and_missing():
    hist = _edges([("a", "b", -1), ("a", "b", 1), ("b", "a", 1), ("c", "a", 1)])
    comm = pd.Series({"a": 0, "b": 1, "c": -1})
    r = pf.community_rates(hist, comm)
    g = 0.25
    assert np.isclose(r["global"], g)
    assert np.isclose(r["pair"][(0, 1)], (1 + pf.SMOOTH * g) / (2 + pf.SMOOTH))
    f = pf.community_features(np.array([0, 0, -1]), np.array([1, 0, 0]), r)
    assert f["same_community"].tolist() == [0, 1, 0]
    assert f["comm_pair_neg_rate"][2] == g and f["src_comm_neg_rate"][2] == g
    assert np.isclose(f["comm_pair_neg_rate"][1], g)  # pair 0 -> 0 never seen: global rate


def test_split_communities_marks_isolated():
    hist = _edges([("a", "b", 1), ("b", "c", 1), ("a", "c", 1), ("d", "a", -1)])
    c = pf.split_communities(hist, list("abcd"))
    assert c["d"] == -1 and c["a"] == c["b"] == c["c"] >= 0


def _random_edges(n_nodes=30, n_edges=3000, seed=0):
    """Random signed links among n_nodes subreddits, 2015-01 .. 2017-04 (about 15% negative)."""
    rng = np.random.default_rng(seed)
    names = np.array([f"s{i:02d}" for i in range(n_nodes)])
    s, d = rng.integers(0, n_nodes, n_edges), rng.integers(0, n_nodes, n_edges)
    keep = s != d
    ts = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 850, n_edges), unit="D")
    return pd.DataFrame({"src": names[s], "dst": names[d], "ts": ts,
                         "sign": np.where(rng.random(n_edges) < 0.15, -1, 1)})[keep].reset_index(drop=True)


def test_history_core_ignores_future_links():
    e = _edges([("a", "b", 1, "2016-01-01")] * 20 + [("c", "a", 1, "2016-05-01")] * 30)
    assert pt.history_core(e, "2016-04-01") == {"a", "b"}            # c's links are all after the start
    assert pt.history_core(e, "2017-01-01") == {"a", "b", "c"}


def test_split_invariants_and_determinism():
    e = _random_edges()
    for name in ("train", "test"):
        s1, s2 = pt.build_split(name, e), pt.build_split(name, e)
        start, end = map(pd.Timestamp, pt.SPLITS[name])
        before = e[e.ts < start]
        win = e[(e.ts >= start) & (e.ts < end)]
        neg_before = set(zip(before.src[before.sign < 0], before.dst[before.sign < 0]))
        neg_win = set(zip(win.src[win.sign < 0], win.dst[win.sign < 0]))
        any_win = set(zip(win.src, win.dst))
        for kind in pt.NEG_KINDS:
            p = s1.pairs[kind]
            pd.testing.assert_frame_equal(p, s2.pairs[kind])            # deterministic
            assert not p.duplicated(["src", "dst"]).any() and (p.src != p.dst).all()
            pos = set(zip(p.src[p.y == 1], p.dst[p.y == 1]))
            neg = set(zip(p.src[p.y == 0], p.dst[p.y == 0]))
            assert pos == neg_win - neg_before                          # all new negative pairs (core = all nodes here)
            assert not neg & neg_before and not neg & neg_win           # no negative ever carries a negative link
            if kind == "random":
                assert not neg & any_win
            else:
                assert neg <= any_win
        assert s1.hist.ts.max() < start


def test_features_ignore_label_window_links():
    """Adding or changing links in (or after) the label window must not change any feature."""
    e = _random_edges(seed=1)
    s = pt.build_split("train", e)
    X1 = pf.FeatureBuilder(s).features(s.pairs["hard"])
    start = pd.Timestamp(pt.SPLITS["train"][0])
    late = e[e.ts >= start].assign(sign=lambda d: -d.sign)              # flip every future sign
    e2 = pd.concat([e[e.ts < start], late, late.assign(ts=late.ts + pd.Timedelta(days=1))])
    s2 = pt.build_split("train", e2)
    s2.pairs = s.pairs
    X2 = pf.FeatureBuilder(s2).features(s.pairs["hard"])
    pd.testing.assert_frame_equal(X1, X2)


def test_tuning_never_reads_test():
    """Changing test features and labels changes only the test scores, never the chosen params or val scores."""
    rng = np.random.default_rng(0)

    def block(n, shift):
        X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
        y = (X["a"] + shift * rng.normal(size=n) > 0).astype(int).to_numpy()
        return X, y

    data = {("train", "random"): block(300, 0.5), ("val", "random"): block(200, 0.5),
            ("test", "random"): block(200, 0.5)}
    Xt, yt = data["test", "random"]
    swapped = {**data, ("test", "random"): (Xt * -1, 1 - yt)}
    for model in pf.GRIDS:
        r1, t1, _, p1 = pf.tune_and_test(data, "random", model)
        r2, t2, _, p2 = pf.tune_and_test(swapped, "random", model)
        assert p1 == p2 and t1 == t2 and r1["val_ap"] == r2["val_ap"] and r1["test_ap"] != r2["test_ap"]


def test_node_stats_cache_key_depends_on_graph():
    e = _random_edges(seed=2)
    s = pt.build_split("train", e)
    full, pos = pf.cached_node_stats(s), pf.cached_node_stats(s, positive_only=True)
    assert (pos["neg_out"] == 0).all() and full["neg_out"].sum() > 0
    pd.testing.assert_frame_equal(full, pf.cached_node_stats(s))  # read back from the cache unchanged
    assert len(list(pf.CACHE.glob("stats_*.parquet"))) == 2


def test_positive_only_features():
    e = _random_edges(seed=3)
    s = pt.build_split("train", e)
    full = pf.FeatureBuilder(s).features(s.pairs["hard"])
    pos = pf.FeatureBuilder(s, positive_only=True).features(s.pairs["hard"])
    assert set(full.columns) - set(pos.columns) == set(pf.NEGATIVITY)
    pos_graph = s.hist[s.hist.sign > 0]
    expect = ph.PairScorer(pos_graph, s.nodes).scores(s.pairs["hard"])
    assert np.allclose(pos["Common Neighbors"], expect["Common Neighbors"])
