"""Unit tests for Part 2 community / polarization functions on small hand-built inputs (no data/ needed).

Run from the repo root: python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import part2_communities as pc  # noqa: E402
import part2_labels as pl  # noqa: E402
import part2_polarization as pp  # noqa: E402


def _edges(rows):
    return pd.DataFrame(rows, columns=["src", "dst", "sign"]).assign(ts=pd.Timestamp("2015-01-01"))


def _two_cliques():
    """Two 5-cliques of positive links joined by one positive bridge; nodes a0..a4 and b0..b4."""
    rows = []
    for g in "ab":
        rows += [(f"{g}{i}", f"{g}{j}", 1) for i in range(5) for j in range(5) if i < j]
    rows.append(("a0", "b0", 1))
    return _edges(rows)


def test_undirected_weights_positive_vs_all():
    e = _edges([("a", "b", 1), ("b", "a", 1), ("a", "b", -1), ("c", "d", -1), ("c", "c", 1)])
    pos = pc.undirected_weights(e, "positive").set_index(["a", "b"])["w"]
    allw = pc.undirected_weights(e, "all").set_index(["a", "b"])["w"]
    assert pos.to_dict() == {("a", "b"): 2}            # negative-only pair and self-loop dropped
    assert allw.to_dict() == {("a", "b"): 3, ("c", "d"): 1}


def test_relabel_by_size():
    assert pc.relabel_by_size([5, 5, 2, 9, 9, 9]).tolist() == [1, 1, 2, 0, 0, 0]
    assert pc.relabel_by_size([3, 1]).tolist() == [1, 0]  # size tie -> smaller original id first


@pytest.mark.parametrize("method", ["leiden", "louvain", "spectral"])
def test_methods_recover_two_cliques(method):
    e = _two_cliques()
    nodes = sorted(set(e["src"]) | set(e["dst"]))
    g = pc.to_igraph(nodes, pc.undirected_weights(e))
    memb = pc.spectral(g, 2) if method == "spectral" else getattr(pc, method)(g)
    m = dict(zip(nodes, memb))
    assert len(set(memb)) == 2
    assert len({m[f"a{i}"] for i in range(5)}) == 1 and len({m[f"b{i}"] for i in range(5)}) == 1


def test_polarization_counts():
    cs = np.array([0, 0, 0, 0, 1, 1])
    cd = np.array([0, 0, 1, 1, 1, 0])
    neg = np.array([False, True, True, True, False, False])
    r = pp.polarization(cs, cd, neg, np.random.default_rng(0), n_shuffles=20)
    # within = links 0, 1, 4; negatives = 1, 2, 3 -> 1 of 3 negatives within
    assert r["share_neg_within"] == pytest.approx(1 / 3)
    assert r["share_pos_within"] == pytest.approx(2 / 3)
    assert r["neg_rate_within"] == pytest.approx(1 / 3) and r["neg_rate_between"] == pytest.approx(2 / 3)
    assert r["between_within_ratio"] == pytest.approx(2)
    assert 1 / 21 <= r["p_emp"] <= 1


def test_units_link_vs_pair():
    e = _edges([("a", "b", -1), ("a", "b", 1), ("a", "b", 1), ("b", "c", 1), ("x", "a", -1)])
    memb = pd.Series({"a": 0, "b": 0, "c": 1})          # x is not covered
    u = pp.units(e, memb, "link")
    assert len(u) == 4 and u["neg"].sum() == 1 and (u["n_links"] == 1).all()
    u = pp.units(e, memb, "pair")
    assert sorted(zip(u["cs"], u["cd"], u["neg"], u["n_links"])) == [(0, 0, True, 3), (0, 1, False, 1)]


def test_hostility_cells():
    cs = np.array([0, 0, 0, 1, 1, 2])
    cd = np.array([1, 1, 0, 0, 0, 0])
    neg = np.array([True, False, False, True, True, True])
    long = pp.hostility(cs, cd, neg, [0, 1], np.random.default_rng(0), n_shuffles=10).set_index(["src_comm", "dst_comm"])
    assert long.loc[(0, 1), "n_links"] == 2 and long.loc[(0, 1), "neg_rate"] == 0.5
    assert long.loc[(1, 0), "neg_rate"] == 1.0
    assert long.loc[(0, 0), "n_links"] == 1 and long.loc[(1, 1), "n_links"] == 0
    # expected rate: 3 negatives among the 5 links between communities 0 and 1 (link from 2 excluded)
    assert long.loc[(1, 0), "ratio_to_expected"] == pytest.approx(1 / 0.6)


def test_label_communities_anchors():
    memb = pd.Series({"g1": 0, "g2": 0, "g3": 0, "p1": 1, "p2": 1, "s1": 2})
    act = pd.Series({"g1": 5, "g2": 9, "g3": 1, "p1": 3, "p2": 4, "s1": 1})
    internal = pd.Series({"g1": 9, "g2": 1, "p1": 2})
    out = pl.label_communities(memb, act, internal, {"g1": "Games", "p2": "Politics"}, n_label=2, top=2)
    assert [r["label"] for r in out] == ["Games", "Politics"]
    assert out[0]["top_by_activity"] == ["g2", "g1"] and out[0]["top_by_internal"] == ["g1", "g2"]
    assert out[0]["size"] == 3
    with pytest.raises(ValueError, match="both in community"):
        pl.label_communities(memb, act, internal, {"g1": "A", "g2": "B"}, n_label=2)
    with pytest.raises(ValueError, match="not among"):
        pl.label_communities(memb, act, internal, {"s1": "Small"}, n_label=2)


def test_p_emp():
    null = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])  # mean 0
    assert pp.p_emp(1.5, null) == pytest.approx((2 + 1) / 6)  # |-2| and |2| are at least as extreme
    assert pp.p_emp(5.0, null) == pytest.approx(1 / 6)        # floor


def test_shuffle_within_keeps_strata_counts():
    rng = np.random.default_rng(1)
    strata = rng.integers(0, 5, 200)
    neg = rng.random(200) < 0.3
    for _ in range(5):
        s = pp.shuffle_within(neg, strata, rng)
        assert all(s[strata == k].sum() == neg[strata == k].sum() for k in range(5))
    assert pp.shuffle_within(neg, None, rng).sum() == neg.sum()


def test_by_source_null_removes_attacker_effect():
    # "x" sends only negative links (half to its own community, half out); "y" sends only positive links,
    # all to other communities. Global null: negatives look within-heavy; within x, nothing can move -> z undefined.
    cs = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    cd = np.array([0, 0, 1, 1, 0, 0, 0, 0])
    neg = np.array([True, True, True, True, False, False, False, False])
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rng = np.random.default_rng(0)
    r = pp.polarization(cs, cd, neg, rng, 20, strata)
    assert r["null_share_neg_within"] == pytest.approx(0.5) and r["null_std"] == 0


def test_volume_strata_bins():
    u = pd.DataFrame({"n_links": [1, 2, 3, 5, 6, 20, 21, 500]})
    assert pp.null_strata(u, "by_volume").tolist() == [0, 1, 2, 2, 3, 3, 4, 4]
    with pytest.raises(ValueError):
        pp.null_strata(u, "bogus")


def test_hostility_row_ratio_and_bonferroni():
    cs = np.array([0] * 10 + [1] * 10)
    cd = np.array([0] * 5 + [1] * 5 + [0] * 5 + [1] * 5)
    neg = np.array([False] * 5 + [True] * 4 + [False] + [False] * 10)
    long = pp.hostility(cs, cd, neg, [0, 1], np.random.default_rng(0), n_shuffles=20).set_index(["src_comm", "dst_comm"])
    assert long.loc[(0, 1), "neg_rate"] == pytest.approx(0.8)
    assert long.loc[(0, 1), "ratio_to_row"] == pytest.approx(0.8 / 0.4)
    assert long.loc[(0, 0), "ratio_to_row"] == 0
    assert np.isnan(long.loc[(1, 0), "ratio_to_row"])        # row with no negatives: 0 / 0
    assert ((long["p_bonf"] >= 0) & (long["p_bonf"] <= 1)).all()


def test_pre_cutoff_partition_skips_negative_only_nodes():
    rows = [(f"a{i}", f"a{j}", 1) for i in range(4) for j in range(4) if i < j] + [("z", "a0", -1)]
    e = _edges(rows)  # all dated 2015, before the cutoff
    memb = pp.pre_cutoff_partition(e)
    assert "z" not in memb.index and set(memb.index) == {f"a{i}" for i in range(4)}


# ---- #16 negative edges / #17 temporal -------------------------------------------------------------------------
import part2_negative_edges as pn  # noqa: E402
import part2_temporal as pt  # noqa: E402


def test_signed_weights_splits_signs():
    e = _edges([("a", "b", 1), ("b", "a", -1), ("a", "b", -1), ("c", "c", -1)])
    w = pn.signed_weights(e).set_index(["a", "b"])
    assert w.loc[("a", "b"), "w_pos"] == 1 and w.loc[("a", "b"), "w_neg"] == 2
    assert len(w) == 1  # self-loop dropped


def test_signed_leiden_cuts_negative_ties():
    """One 6-clique of weak positive links; a0-a2 and a3-a5 are tied by many negative links.

    Positive-only Leiden keeps the clique whole; signed Leiden splits it along the negative ties.
    """
    nodes = [f"a{i}" for i in range(6)]
    rows = [(u, v, 1) for i, u in enumerate(nodes) for v in nodes[i + 1:]]
    rows += [(u, v, -1) for u in nodes[:3] for v in nodes[3:] for _ in range(5)]
    rows += [("x0", "x1", 1), ("x1", "x2", 1), ("x0", "x2", 1), ("x2", "a0", 1)]  # second positive group
    e = _edges(rows)
    allnodes = sorted(set(e["src"]) | set(e["dst"]))
    und = pn.signed_weights(e)
    g_pos, g_neg = pn.layer(allnodes, und, "w_pos"), pn.layer(allnodes, und, "w_neg")
    m = dict(zip(allnodes, pn.signed_leiden(g_pos, g_neg, pn.layer_weights(g_pos, g_neg, "signed_equal"))))
    assert m["a0"] == m["a1"] == m["a2"] and m["a3"] == m["a4"] == m["a5"] and m["a0"] != m["a3"]
    w = pn.layer_weights(g_pos, g_neg, "signed")
    wp, wn = sum(g_pos.es["weight"]), sum(g_neg.es["weight"])
    assert np.allclose(w, [wp / (wp + wn), -wn / (wp + wn)])
    pos_only = dict(zip(allnodes, pn.run_variant("positive", {"pos": g_pos}, seed=0)))
    assert len({pos_only[f"a{i}"] for i in range(6)}) == 1  # positive-only Leiden keeps the clique whole


def test_signed_modularity_matches_definition():
    e = _two_cliques()
    e = pd.concat([e, _edges([("a1", "b1", -1), ("a2", "b2", -1), ("a3", "a4", -1)])])
    nodes = sorted(set(e["src"]) | set(e["dst"]))
    und = pn.signed_weights(e)
    g_pos, g_neg = pn.layer(nodes, und, "w_pos"), pn.layer(nodes, und, "w_neg")
    memb = np.array([0 if n.startswith("a") else 1 for n in nodes])
    wp, wn = sum(g_pos.es["weight"]), sum(g_neg.es["weight"])
    expected = (wp * g_pos.modularity(memb.tolist(), weights="weight")
                - wn * g_neg.modularity(memb.tolist(), weights="weight")) / (wp + wn)
    assert np.isclose(pn.signed_modularity(g_pos, g_neg, memb), expected)


def test_jaccard_and_tracking():
    a = pd.Series([0, 0, 0, 1, 1, 1], index=list("uvwxyz"))
    b = pd.Series([0, 0, 1, 1, 1, 2], index=list("uvwxyq"))  # z inactive in b, q new
    J, sa, sb = pt.jaccard_matrix(a, b)
    assert sa.tolist() == [3, 2] and sb.tolist() == [2, 3]  # counted on shared nodes u..y only
    assert np.isclose(J[0, 0], 2 / 3) and np.isclose(J[1, 1], 2 / 3)
    tr = pt.track(a, pd.Series([0] * 6, index=list("uvwxyz")), [0, 1])
    assert tr["merged"].all()  # both communities matched to the same one
    tr = pt.track(pd.Series([0, 0, 2], index=list("uvw")), pd.Series([0, 0, 0], index=list("uvw")), [0, 1])
    assert tr.loc[1, "matched_comm"] == -1 and not tr["merged"].any()  # community 1 has no active members


def test_top_share_and_weeks():
    assert pt.top_share(np.array([10, 0, 0, 0]), 0.01) == 1.0
    assert np.isclose(pt.top_share(np.array([1] * 200), 0.01), 2 / 200)  # ceil(0.01 * 200) = 2
    ts = pd.Series(pd.to_datetime(["2014-01-01", "2014-01-06", "2014-01-12", "2014-01-13", "2014-01-25"]))
    idx, n = pt.period_index(ts, "week")  # Wed start -> first full week Mon 01-06; data end Sat 01-25
    assert n == 2 and idx.tolist() == [-1, 0, 0, 1, -1]


def test_pair_rates_merged_is_nan():
    e = _edges([("a", "b", -1), ("a", "b", 1), ("b", "a", 1)])
    memb = pd.Series({"a": 0, "b": 1})
    r = pt.pair_rates(e, memb, [(0, 1, 0, 1), (1, 0, None, 0)])
    assert r[0]["n_links"] == 2 and r[0]["neg_rate"] == 0.5
    assert np.isnan(r[1]["neg_rate"])


def test_multiplex_objective_is_signed_modularity():
    """leidenalg's layer-weighted quality equals the Gomez signed modularity we report (the key assumption)."""
    e = _two_cliques()
    e = pd.concat([e, _edges([("a1", "b1", -1), ("a2", "b2", -1), ("a3", "a4", -1), ("a0", "a1", -1)])])
    nodes = sorted(set(e["src"]) | set(e["dst"]))
    und = pn.signed_weights(e)
    g_pos, g_neg = pn.layer(nodes, und, "w_pos"), pn.layer(nodes, und, "w_neg")
    lw = pn.layer_weights(g_pos, g_neg, "signed")
    rng = np.random.default_rng(0)
    for _ in range(5):  # arbitrary partitions, not just the optimum
        memb = rng.integers(0, 3, len(nodes)).tolist()
        parts = [pn.leidenalg.ModularityVertexPartition(g, weights="weight", initial_membership=memb)
                 for g in (g_pos, g_neg)]
        q = lw[0] * parts[0].quality() + lw[1] * parts[1].quality()
        assert np.isclose(q, pn.signed_modularity(g_pos, g_neg, np.array(memb)))


def test_match_stats_identical_and_top_pairs():
    a = pd.Series(np.repeat([0, 1], 60), index=[f"n{i}" for i in range(120)])
    r = pt.match_stats(a, a)
    assert r["match_n_comm"] == 2 and r["match_jaccard_wmean"] == 1 and r["ari_next_shared"] == 1
    assert pt.match_stats(a.iloc[:10], a.iloc[:10]) == {"match_n_comm": 0}  # no community >= MIN_MATCH_SIZE
    e = _edges([("x", "y", -1)] * 3 + [("y", "x", -1)] + [("x", "z", -1)] * 5 + [("x", "x2", -1)] * 9)
    fixed = pd.Series({"x": 0, "x2": 0, "y": 1, "z": 2})
    assert pt.top_pairs(e, fixed, [0, 1], 5) == [(0, 1), (1, 0)]  # z (unlabeled) and within-community left out


def test_period_index_day_and_wilson():
    ts = pd.Series(pd.to_datetime(["2014-01-01 23:00", "2014-01-02 01:00", "2014-01-04 00:00"]))
    idx, n = pt.period_index(ts, "day")
    assert idx.tolist() == [0, 1, 3] and n == 4
    lo, hi = pt.wilson(np.array([5, 0]), np.array([10, 0]))
    assert np.isclose(lo[0], 0.2366, atol=1e-4) and np.isclose(hi[0], 0.7634, atol=1e-4) and np.isnan(lo[1])


def test_burstiness_detects_concentrated_negatives():
    """Negatives all on one day amid even daily volume: share in top 1% of days = 1, far above the shuffled null."""
    days = pd.date_range("2015-01-05", periods=300, freq="D")
    ts = np.repeat(days, 10)
    sign = np.ones(len(ts), dtype=int)
    sign[:10] = -1  # all 10 links of the first day are negative
    e = pd.DataFrame({"src": "s", "dst": "t", "ts": ts, "sign": sign})
    b = pt.burstiness(e, np.random.default_rng(0)).set_index(["level", "period", "top_frac"])
    day = b.loc[("all links", "day", 0.01)]
    assert day["share_top_neg"] == 1.0 and day["null_mean"] < 0.5 and day["z"] > 5
    assert b.loc[("all links", "week", 0.01), "n_periods"] == 300 // 7  # full Monday-start weeks only
