"""Unit tests for Part 3 node2vec, GNN and ablation helpers on small synthetic inputs (no data/ needed).

Run from the repo root: python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import part3_ablations as pa  # noqa: E402
import part3_features as pf  # noqa: E402
import part3_gnn as gnn  # noqa: E402
import part3_node2vec as n2v  # noqa: E402
import part3_task as pt  # noqa: E402
from test_part3 import _random_edges  # noqa: E402


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "CACHE", tmp_path)
    monkeypatch.setattr(n2v, "CACHE", tmp_path)


def _path_graph():
    # a - b - c - d, plus an isolated node e; one negative link
    hist = pd.DataFrame({"src": ["a", "b", "c", "d"], "dst": ["b", "c", "d", "c"], "sign": [1, 1, -1, 1],
                         "ts": pd.Timestamp("2016-01-01")})
    return hist, list("abcde")


def test_adjacency_and_walks_follow_edges():
    hist, nodes = _path_graph()
    adj = n2v.adjacency(hist, nodes)
    assert [a.tolist() for a in adj] == [[1], [0, 2], [1, 3], [2], []]
    w1 = n2v.walks(adj, 1.0, 0.5, np.random.default_rng(0), n_walks=3, length=6)
    w2 = n2v.walks(adj, 1.0, 0.5, np.random.default_rng(0), n_walks=3, length=6)
    assert w1 == w2 and len(w1) == 3 * 4                  # isolated node e starts no walk
    for w in w1:
        steps = [int(x) for x in w]
        assert len(steps) == 6 and all(b in adj[a] for a, b in zip(steps, steps[1:]))


def test_return_parameter_controls_backtracking():
    """Small p -> walks return to the previous node often; large p -> rarely (on a path, from inner nodes)."""
    adj = n2v.adjacency(pd.DataFrame({"src": list("abcdefg"), "dst": list("bcdefgh"), "sign": 1,
                                      "ts": pd.Timestamp("2016-01-01")}), list("abcdefgh"))

    def back_rate(p):
        ws = n2v.walks(adj, p, 1.0, np.random.default_rng(0), n_walks=20, length=10)
        moves = [(int(w[i - 1]), int(w[i]), int(w[i + 1])) for w in ws for i in range(1, len(w) - 1)]
        inner = [(t, v, x) for t, v, x in moves if len(adj[v]) == 2]
        return np.mean([t == x for t, v, x in inner])

    assert back_rate(0.1) > 0.8 > 0.2 > back_rate(10.0)


def test_align_recovers_rotation_and_cosine():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame(rng.normal(size=(20, 4)), index=[f"n{i}" for i in range(20)])
    Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    rotated = pd.DataFrame(ref.to_numpy() @ Q, index=ref.index)
    assert np.allclose(n2v.align(rotated, ref), ref)
    pairs = pd.DataFrame({"src": ["n0", "n1"], "dst": ["n0", "n2"]})
    assert np.isclose(n2v.cosine(rotated, pairs)[0], 1) and np.allclose(n2v.cosine(rotated, pairs), n2v.cosine(ref, pairs))
    assert n2v.pair_features(ref, pairs, "concat").shape == (2, 12)


def test_embed_is_deterministic():
    hist, nodes = _path_graph()
    e1, e2 = n2v.embed(hist, nodes, q=1.0), n2v.embed(hist, nodes, q=1.0)
    assert np.allclose(e1, e2) and (e1.loc["e"] == 0).all() and e1.shape == (5, n2v.DIM)


def test_graph_data_and_directional_scores():
    s = pt.build_split("train", _random_edges(seed=4))
    g = gnn.GraphData(s)
    assert g.x.shape == (len(s.nodes), len(gnn.LOG_STATS) + len(gnn.RAW_STATS)) and not g.x.isnan().any()
    assert gnn.GraphData(s, positive_only=True).x.shape[1] == g.x.shape[1] - len(gnn.NEG_STATS)
    assert gnn.GraphData(s, drop_sign_features=True).x.shape[1] == g.x.shape[1] - len(gnn.NEG_STATS)
    ei = g.edge_index.numpy()
    assert set(map(tuple, ei.T)) == set(map(tuple, ei[::-1].T))  # undirected message passing
    m1, log1 = gnn.train([g], "random", gnn.SAGEConv, 8, seed=0, epochs=10, val=g)
    m2, log2 = gnn.train([g], "random", gnn.SAGEConv, 8, seed=0, epochs=10, val=g)
    pd.testing.assert_frame_equal(pd.DataFrame(log1), pd.DataFrame(log2))  # deterministic on CPU (NaN-safe)
    m1.eval()
    import torch
    with torch.no_grad():
        a = m1(g, torch.tensor([0, 1]), torch.tensor([1, 2]))
        b = m1(g, torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert not torch.allclose(a, b)                                  # (u, v) and (v, u) score differently


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    y = np.repeat([1, 0], 50)
    s = rng.random(100)
    same = pa.paired_bootstrap(y, s, s, rng, b=50)
    assert all(v == 0 for v in same.values())
    better = pa.paired_bootstrap(y, s, s + y, rng, b=50)             # alt adds +1 to every positive
    assert better["d_auc_lo"] > 0 and better["d_ap_lo"] > 0
