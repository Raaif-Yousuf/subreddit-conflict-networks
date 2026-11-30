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
