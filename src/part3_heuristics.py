"""Part 3 / issue #20 (RQ4): heuristic baselines for predicting new negative links.

Each heuristic is a score computed from the split's graph only (links before the label window;
see part3_task.py). Undirected heuristics use every link regardless of sign.
  Common Neighbors          |N(u) & N(v)|
  Jaccard                   |N(u) & N(v)| / |N(u) | N(v)|
  Adamic-Adar               sum over common neighbors w of 1 / log deg(w)
  Preferential Attachment   deg(u) * deg(v)
  Past negative interaction (directed). "u attacked v before" cannot score anything here, because
  positives are NEW negative pairs by definition; so we use the closest variants instead:
    Retaliation             1 if v sent a negative link to u before
    Prior positive link     number of positive links u -> v before
    Source negativity       negative links u sent to anyone before
    Attacker x Target       negative links u sent * negative links v received before
No heuristic is trained, so we report every one on the val and test splits.

Outputs: results/part3_heuristics.csv (split, negatives, method, roc_auc, ap, hits50)
         results/part3_heuristic_diagnostics.csv (test pairs: share with no common neighbor / retaliation)
Run (from src/): python part3_heuristics.py
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from load import aggregate
from part3_task import NEG_KINDS, RES, build_splits, evaluate

HEURISTICS = ["Common Neighbors", "Jaccard", "Adamic-Adar", "Preferential Attachment",
              "Retaliation", "Prior positive link", "Source negativity", "Attacker x Target"]


class PairScorer:
    """Heuristic scores for directed pairs, from one split's graph (`hist` link rows over `nodes`)."""

    def __init__(self, hist: pd.DataFrame, nodes: list[str]):
        self.idx = pd.Series(np.arange(len(nodes)), index=nodes)
        n = len(nodes)
        agg = aggregate(hist[hist["src"] != hist["dst"]])
        s, d = self.idx[agg["src"]].to_numpy(), self.idx[agg["dst"]].to_numpy()
        A = sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(n, n))
        self.U = ((A + A.T) > 0).astype(np.float64).tocsr()
        self.deg = np.asarray(self.U.sum(1)).ravel()
        inv_log = np.zeros(n)
        inv_log[self.deg > 1] = 1.0 / np.log(self.deg[self.deg > 1])
        self.U_aa = (self.U @ sp.diags(inv_log)).tocsr()
        self.pos = sp.csr_matrix((agg["pos_w"].to_numpy(float), (s, d)), shape=(n, n))
        self.neg = sp.csr_matrix((agg["neg_w"].to_numpy(float), (s, d)), shape=(n, n))
        self.neg_out = np.asarray(self.neg.sum(1)).ravel()
        self.neg_in = np.asarray(self.neg.sum(0)).ravel()

    def scores(self, pairs: pd.DataFrame) -> pd.DataFrame:
        u, v = self.idx[pairs["src"]].to_numpy(), self.idx[pairs["dst"]].to_numpy()
        cn = np.asarray(self.U[u].multiply(self.U[v]).sum(1)).ravel()
        union = self.deg[u] + self.deg[v] - cn
        aa = np.asarray(self.U_aa[u].multiply(self.U[v]).sum(1)).ravel()
        return pd.DataFrame({
            "Common Neighbors": cn,
            "Jaccard": np.divide(cn, union, out=np.zeros_like(cn), where=union > 0),
            "Adamic-Adar": aa,
            "Preferential Attachment": self.deg[u] * self.deg[v],
            "Retaliation": (np.asarray(self.neg[v, u]).ravel() > 0).astype(float),
            "Prior positive link": np.asarray(self.pos[u, v]).ravel(),
            "Source negativity": self.neg_out[u],
            "Attacker x Target": self.neg_out[u] * self.neg_in[v],
        }, index=pairs.index)


def diagnostics(split) -> pd.DataFrame:
    """Share of positives / negatives with no common neighbor and with an earlier attack v -> u
    (retaliation), per negative kind: why neighborhood scores separate random but not hard negatives."""
    scorer = PairScorer(split.hist, split.nodes)
    rows = []
    for kind in NEG_KINDS:
        pairs = split.pairs[kind]
        X = scorer.scores(pairs)
        for label, name in ((1, "positives"), (0, f"{kind} negatives")):
            m = (pairs["y"] == label).to_numpy()
            rows.append({"negatives": kind, "pairs": name, "n": int(m.sum()),
                         "share_no_common_neighbor": float((X["Common Neighbors"].to_numpy()[m] == 0).mean()),
                         "share_retaliation": float((X["Retaliation"].to_numpy()[m] > 0).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    splits = build_splits(("val", "test"))
    rows = []
    for name, split in splits.items():
        scorer = PairScorer(split.hist, split.nodes)
        for kind in NEG_KINDS:
            pairs = split.pairs[kind]
            X = scorer.scores(pairs)
            for m in HEURISTICS:
                rows.append({"split": name, "negatives": kind, "method": m, **evaluate(pairs["y"], X[m])})
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(RES / "part3_heuristics.csv", index=False)
    diagnostics(splits["test"]).round(4).to_csv(RES / "part3_heuristic_diagnostics.csv", index=False)
    wide = tab[tab["split"] == "test"].pivot(index="method", columns="negatives", values=["roc_auc", "ap", "hits50"])
    print(wide.reindex(HEURISTICS).round(3).to_string())


if __name__ == "__main__":
    main()
