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
