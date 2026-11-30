"""Part 3 / issue #22 (RQ4): node2vec embeddings -> Hadamard edge features -> logistic regression.

Embeddings: node2vec (Grover & Leskovec 2016) on each split's input graph only (part3_task.py: links
before the label window, undirected, unweighted, all signs unless `positive_only`). Second-order
biased walks (return parameter p, in-out parameter q) are sampled with rejection sampling, then
skip-gram (gensim Word2Vec) learns DIM-dimensional vectors. Nothing from a label window is used.

Alignment: embeddings trained on different graphs live in different coordinate systems, so a
classifier trained on train-split pairs cannot read test-split vectors directly. We rotate the val
and test embeddings onto the train embedding with orthogonal Procrustes on the subreddits they
share (as in diachronic word embeddings, Hamilton et al. 2016). Rotations keep each embedding's
geometry; they only make the axes comparable.

Methods
- node2vec cosine       cosine(u, v) in the split's own embedding (no training, no alignment needed)
- node2vec Hadamard LR  logistic regression on u * v (the issue's method; symmetric in u and v)
- node2vec concat LR    logistic regression on [u * v, u, v] (adds direction: who sends, who receives)
Protocol (as in part3_features.py): fit on train, choose q and C by val AP, refit on train + val,
score test once. p = 1 throughout.

Outputs: results/part3_node2vec.csv (chosen config, val and test metrics),
         results/part3_node2vec_tuning.csv (every config's val scores),
         results/part3_node2vec_alignment.csv (mean cosine to the train vector, before / after rotation)
Run (from src/): python part3_node2vec.py   (~20 min on first run: 9 single-threaded word2vec fits so
the vectors are reproducible; they are cached in data/processed/part3_cache/, later runs take ~1 min)
"""
import itertools
import zlib

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from load import PROC
from part3_task import NEG_KINDS, RES, SEED, Split, build_splits, evaluate

DIM = 64
WALK_LENGTH = 40
WALKS_PER_NODE = 10
WINDOW = 5
EPOCHS = 5
P = 1.0
QS = (0.5, 1.0, 2.0)
CS = (0.01, 0.1, 1.0, 10.0)
CACHE = PROC / "part3_cache"  # git-ignored; embeddings are deterministic, the cache only saves time
METHODS = {"node2vec Hadamard LR": "hadamard", "node2vec concat LR": "concat"}


def adjacency(hist: pd.DataFrame, nodes: list[str]) -> list[np.ndarray]:
    """Sorted neighbor arrays of the undirected, unweighted graph of `hist` (self-links dropped)."""
    idx = pd.Series(np.arange(len(nodes)), index=nodes)
    e = hist[hist["src"] != hist["dst"]]
    a, b = idx[e["src"]].to_numpy(), idx[e["dst"]].to_numpy()
    pairs = np.unique(np.concatenate([np.stack([a, b], 1), np.stack([b, a], 1)]), axis=0)
    starts = np.searchsorted(pairs[:, 0], np.arange(len(nodes) + 1))
    return [pairs[starts[i]:starts[i + 1], 1] for i in range(len(nodes))]


def walks(adj: list[np.ndarray], p: float, q: float, rng: np.random.Generator,
          n_walks: int = WALKS_PER_NODE, length: int = WALK_LENGTH) -> list[list[str]]:
    """node2vec second-order random walks; tokens are node indices as strings."""
    sets = [set(a.tolist()) for a in adj]
    wmax = max(1 / p, 1.0, 1 / q)
    out = []
    for _ in range(n_walks):
        for start in rng.permutation(len(adj)):
            if len(adj[start]) == 0:
                continue
            walk = [int(start), int(rng.choice(adj[start]))]
            while len(walk) < length:
                t, v = walk[-2], walk[-1]
                nb = adj[v]
                while True:  # rejection sampling of the biased transition
                    x = int(nb[rng.integers(len(nb))])
                    w = 1 / p if x == t else (1.0 if x in sets[t] else 1 / q)
                    if rng.random() * wmax < w:
                        break
                walk.append(x)
            out.append([str(i) for i in walk])
    return out


def _hash(s) -> int:
    """Deterministic replacement for Python's salted hash (gensim seeds vectors with it)."""
    return zlib.crc32(str(s).encode())


def embed(hist: pd.DataFrame, nodes: list[str], q: float, p: float = P, seed: int = SEED) -> pd.DataFrame:
    """node2vec vectors (rows = nodes). Nodes without a link get a zero vector."""
    adj = adjacency(hist, nodes)
    corpus = walks(adj, p, q, np.random.default_rng(seed))
    model = Word2Vec(corpus, vector_size=DIM, window=WINDOW, min_count=1, sg=1, negative=5, epochs=EPOCHS,
                     workers=1, seed=seed, hashfxn=_hash)
    X = np.zeros((len(nodes), DIM))
    for i in range(len(nodes)):
        if str(i) in model.wv:
            X[i] = model.wv[str(i)]
    return pd.DataFrame(X, index=nodes)


def align(emb: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Rotate `emb` onto `ref` (orthogonal Procrustes on shared, non-zero rows)."""
    common = emb.index.intersection(ref.index)
    common = common[(emb.loc[common].abs().sum(axis=1) > 0) & (ref.loc[common].abs().sum(axis=1) > 0)]
    R, _ = orthogonal_procrustes(emb.loc[common].to_numpy(), ref.loc[common].to_numpy())
    return pd.DataFrame(emb.to_numpy() @ R, index=emb.index)


def pair_features(emb: pd.DataFrame, pairs: pd.DataFrame, kind: str) -> np.ndarray:
    u, v = emb.loc[pairs["src"]].to_numpy(), emb.loc[pairs["dst"]].to_numpy()
    return u * v if kind == "hadamard" else np.hstack([u * v, u, v])


def cosine(emb: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    u, v = emb.loc[pairs["src"]].to_numpy(), emb.loc[pairs["dst"]].to_numpy()
    den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    return np.divide((u * v).sum(1), den, out=np.zeros(len(u)), where=den > 0)


def make_lr(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def cache_key(hist: pd.DataFrame, nodes: list[str]) -> str:
    """Hash of the input graph and node list, so a changed split never reuses a stale embedding."""
    h = int(pd.util.hash_pandas_object(hist[["src", "dst"]], index=False).sum())
    h += int(pd.util.hash_pandas_object(pd.Series(nodes), index=False).sum())
    return f"{len(nodes)}_{len(hist)}_{h % (1 << 48):x}"


def alignment_quality(splits: dict[str, Split], q: float) -> list[dict]:
    """Mean cosine between each subreddit's val/test vector and its train vector, before and after rotation."""
    aligned, raw = split_embeddings(splits, q)
    rows = []
    for name in ("val", "test"):
        common = raw[name].index.intersection(raw["train"].index)
        ref = raw["train"].loc[common].to_numpy()
        for kind, emb in (("unaligned", raw[name]), ("aligned", aligned[name])):
            x = emb.loc[common].to_numpy()
            cos = (x * ref).sum(1) / np.maximum(np.linalg.norm(x, axis=1) * np.linalg.norm(ref, axis=1), 1e-12)
            rows.append({"q": q, "split": name, "vectors": kind, "shared_nodes": len(common),
                         "mean_cosine": cos.mean()})
    return rows


def split_embeddings(splits: dict[str, Split], q: float, positive_only: bool = False) -> tuple[dict, dict]:
    """(aligned, raw): one embedding per split from that split's graph; aligned rotates val and test onto train."""
    raw = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, s in splits.items():
        hist = s.hist[s.hist["sign"] > 0] if positive_only else s.hist
        path = CACHE / (f"n2v_{cache_key(hist, s.nodes)}_p{P}_q{q}_d{DIM}_l{WALK_LENGTH}_n{WALKS_PER_NODE}"
                        f"_w{WINDOW}_e{EPOCHS}_s{SEED}.parquet")
        if path.exists():
            raw[name] = pd.read_parquet(path)
        else:
            raw[name] = embed(hist, s.nodes, q)
            raw[name].columns = raw[name].columns.astype(str)
            raw[name].to_parquet(path)
    return {name: (e if name == "train" else align(e, raw["train"])) for name, e in raw.items()}, raw


def run(splits: dict[str, Split], positive_only: bool = False, label: str = "", qs=QS) -> tuple[list, list]:
    """Tune q (over `qs`) and C on val, refit on train + val, test once. Returns (result rows, tuning rows)."""
    embs = {q: split_embeddings(splits, q, positive_only) for q in qs}
    results, tuning = [], []
    for kind in NEG_KINDS:
        y = {s: splits[s].pairs[kind]["y"].to_numpy() for s in splits}
        best_cos = None
        for q in qs:  # cosine: no training; q chosen by val AP like every other method
            ev = evaluate(y["val"], cosine(embs[q][1]["val"], splits["val"].pairs[kind]))
            tuning.append({"variant": label, "negatives": kind, "method": "node2vec cosine", "q": q, "C": None, **ev})
            if best_cos is None or ev["ap"] > best_cos[1]["ap"]:
                best_cos = (q, ev)
        q, val_ev = best_cos
        test_ev = evaluate(y["test"], cosine(embs[q][1]["test"], splits["test"].pairs[kind]))
        results.append(_row(label, kind, "node2vec cosine", q, None, val_ev, test_ev))
        for method, fkind in METHODS.items():
            best = None
            for q, C in itertools.product(qs, CS):
                X = {s: pair_features(embs[q][0][s], splits[s].pairs[kind], fkind) for s in splits}
                ev = evaluate(y["val"], make_lr(C).fit(X["train"], y["train"]).predict_proba(X["val"])[:, 1])
                tuning.append({"variant": label, "negatives": kind, "method": method, "q": q, "C": C, **ev})
                if best is None or ev["ap"] > best[2]["ap"]:  # strict: ties keep the earlier config
                    best = (q, C, ev)
            q, C, val_ev = best
            X = {s: pair_features(embs[q][0][s], splits[s].pairs[kind], fkind) for s in splits}
            final = make_lr(C).fit(np.vstack([X["train"], X["val"]]), np.concatenate([y["train"], y["val"]]))
            test_ev = evaluate(y["test"], final.predict_proba(X["test"])[:, 1])
            results.append(_row(label, kind, method, q, C, val_ev, test_ev))
            print(label, kind, method, q, C, {k: round(v, 3) for k, v in test_ev.items()}, flush=True)
    return results, tuning


def _row(label, kind, method, q, C, val_ev, test_ev) -> dict:
    return {"variant": label, "negatives": kind, "method": method, "q": q, "C": C,
            **{f"val_{k}": v for k, v in val_ev.items()}, **{f"test_{k}": v for k, v in test_ev.items()}}


def main() -> None:
    splits = build_splits()
    results, tuning = run(splits, label="all links")
    pd.DataFrame(results).drop(columns="variant").round(4).to_csv(RES / "part3_node2vec.csv", index=False)
    pd.DataFrame(tuning).drop(columns="variant").round(4).to_csv(RES / "part3_node2vec_tuning.csv", index=False)
    pd.DataFrame([r for q in QS for r in alignment_quality(splits, q)]).round(4).to_csv(
        RES / "part3_node2vec_alignment.csv", index=False)


if __name__ == "__main__":
    main()
