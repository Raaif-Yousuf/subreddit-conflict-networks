"""Part 2 / issue #16: do negative edges change the communities? Adjusted Rand index between partition variants.

Outputs
- results/part2_partition_ari.csv        ARI (and NMI) between every pair of variants: the seed-42 partitions, plus
                                         mean / min / max over all seed pairs. Rows with variant_a == variant_b are
                                         the seed-to-seed baseline (how much Leiden disagrees with itself).
- results/part2_partition_variants.csv   one row per variant (seed 42): #communities, modularity on the positive,
                                         negative and all-links graphs, signed modularity, and where the negative
                                         links fall (share within communities, neg rate within vs. between)
- results/part2_partition_memberships.csv  subreddit + one column per variant (seed 42)
Run (from src/, after part2_communities.py): python part2_negative_edges.py

Graph: the same undirected core graph and node set as part2_communities.py (7,854 subreddits). For each unordered
pair, w+ = positive links and w- = negative links, both directions summed.
Variants (Leiden, leidenalg ModularityVertexPartition, n_iterations=-1)
- positive:     modularity of the w+ graph (the main Part 2 partition; seed 42 equals part2_node_community.csv).
- all_edges:    modularity of the w+ + w- graph, i.e. negative links count as ties, blind to sign.
- signed:       signed modularity of Gomez, Jensen & Arenas (2009), Q = (W+ Q+ - W- Q-) / (W+ + W-), where Q+ / Q-
                are the modularities of the w+ / w- graphs and W+ / W- their total weights: negative links inside a
                community are penalized against a null of how many negative links the pair's degrees predict.
                Optimized as a two-layer multiplex with layer weights W+/(W+ + W-) and -W-/(W+ + W-).
- signed_equal: Q+ - Q- (Traag & Bruggeman 2009), which weights the negative layer as much as the positive one
                although it holds only ~11% of the links: an upper bound on how much negative edges can matter.
Seeds: SEED (42) is the reported partition; every variant is also run with SEEDS (0-9) so the between-variant ARI
can be compared with the seed-to-seed ARI of the same variant (positive Leiden agrees with itself at only
0.61-0.81, see part2_leiden_seeds.csv).
Link shares count every directed hyperlink once (the "link" unit of part2_polarization.py).
"""
import itertools

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from load import ROOT, aggregate, load_edges
from part2_communities import SEED, SEEDS, relabel_by_size, to_igraph, undirected_weights

RES = ROOT / "results"
VARIANTS = ["positive", "all_edges", "signed", "signed_equal"]


def signed_weights(edges: pd.DataFrame) -> pd.DataFrame:
    """One row per unordered pair (a < b, no self-loops) with w_pos and w_neg (links, both directions summed)."""
    agg = aggregate(edges)
    a, b = np.minimum(agg["src"], agg["dst"]), np.maximum(agg["src"], agg["dst"])
    und = pd.DataFrame({"a": a, "b": b, "w_pos": agg["pos_w"], "w_neg": agg["neg_w"]})
    return und[und["a"] != und["b"]].groupby(["a", "b"], as_index=False)[["w_pos", "w_neg"]].sum()


def layer(nodes: list[str], und: pd.DataFrame, col: str) -> ig.Graph:
    """igraph over all `nodes` with the pairs where `col` > 0, weighted by `col`."""
    sub = und[und[col] > 0]
    return to_igraph(nodes, pd.DataFrame({"a": sub["a"], "b": sub["b"], "w": sub[col]}))


def layer_weights(g_pos: ig.Graph, g_neg: ig.Graph, variant: str) -> list[float]:
    if variant == "signed_equal":
        return [1.0, -1.0]
    wp, wn = sum(g_pos.es["weight"]), sum(g_neg.es["weight"])
    return [wp / (wp + wn), -wn / (wp + wn)]


def signed_leiden(g_pos: ig.Graph, g_neg: ig.Graph, weights: list[float], seed: int = SEED) -> np.ndarray:
    """Leiden on the two-layer (positive, negative) multiplex, maximizing weights[0] Q+ + weights[1] Q-."""
    parts = [leidenalg.ModularityVertexPartition(g, weights="weight") for g in (g_pos, g_neg)]
    opt = leidenalg.Optimiser()
    opt.set_rng_seed(seed)
    opt.optimise_partition_multiplex(parts, layer_weights=weights, n_iterations=-1)
    return relabel_by_size(parts[0].membership)


def run_variant(variant: str, graphs: dict[str, ig.Graph], seed: int) -> np.ndarray:
    if variant in ("positive", "all_edges"):
        g = graphs["pos"] if variant == "positive" else graphs["all"]
        part = leidenalg.find_partition(g, leidenalg.ModularityVertexPartition, weights="weight",
                                        seed=seed, n_iterations=-1)
        return relabel_by_size(part.membership)
    return signed_leiden(graphs["pos"], graphs["neg"], layer_weights(graphs["pos"], graphs["neg"], variant), seed)


def modularity(g: ig.Graph, memb: np.ndarray) -> float:
    return g.modularity(memb.tolist(), weights="weight") if g.ecount() else float("nan")


def signed_modularity(g_pos: ig.Graph, g_neg: ig.Graph, memb: np.ndarray) -> float:
    """Gomez et al. (2009) signed modularity (W+ Q+ - W- Q-) / (W+ + W-)."""
    wp, wn = sum(g_pos.es["weight"]), sum(g_neg.es["weight"])
    return (wp * modularity(g_pos, memb) - wn * modularity(g_neg, memb)) / (wp + wn)


def link_shares(edges: pd.DataFrame, memb: pd.Series) -> dict:
    """Where directed links fall: share of negative / positive links within communities, neg rate within / between."""
    e = edges[edges["src"].isin(memb.index) & edges["dst"].isin(memb.index)]
    within = (e["src"].map(memb) == e["dst"].map(memb)).to_numpy()
    neg = (e["sign"] < 0).to_numpy()
    rw, rb = neg[within].mean(), neg[~within].mean()
    return {"share_neg_within": within[neg].mean(), "share_pos_within": within[~neg].mean(),
            "neg_rate_within": rw, "neg_rate_between": rb, "between_within_ratio": rb / rw}


def summarize(variant: str, memb: np.ndarray, graphs: dict[str, ig.Graph], edges: pd.DataFrame,
              nodes: list[str]) -> dict:
    sizes = np.bincount(memb)
    return {"variant": variant, "n_communities": len(sizes), "n_comm_ge_50": int((sizes >= 50).sum()),
            "largest_share": sizes.max() / len(memb),
            "q_positive": modularity(graphs["pos"], memb), "q_negative": modularity(graphs["neg"], memb),
            "q_all_edges": modularity(graphs["all"], memb),
            "q_signed": signed_modularity(graphs["pos"], graphs["neg"], memb)} | link_shares(
        edges, pd.Series(memb, index=nodes))


def ari_table(runs: dict[str, dict[int, np.ndarray]]) -> pd.DataFrame:
    """ARI / NMI for every pair of variants: seed SEED vs. seed SEED, and over all seed pairs (s != t if same)."""
    rows = []
    for i, a in enumerate(VARIANTS):
        for b in VARIANTS[i:]:
            pairs = [(s, t) for s in SEEDS for t in SEEDS if (a != b or s < t)]
            aris = np.array([adjusted_rand_score(runs[a][s], runs[b][t]) for s, t in pairs])
            same = a == b
            rows.append({
                "variant_a": a, "variant_b": b, "kind": "seed baseline" if same else "between variants",
                "ari_seed42": np.nan if same else adjusted_rand_score(runs[a][SEED], runs[b][SEED]),
                "nmi_seed42": np.nan if same else normalized_mutual_info_score(runs[a][SEED], runs[b][SEED]),
                "ari_mean": aris.mean(), "ari_min": aris.min(), "ari_max": aris.max(), "n_seed_pairs": len(pairs),
            })
    return pd.DataFrame(rows)


def main() -> None:
    edges = load_edges(core_only=True)
    nodes = sorted(set(edges["src"]) | set(edges["dst"]))
    und = signed_weights(edges)
    graphs = {"pos": layer(nodes, und, "w_pos"), "neg": layer(nodes, und, "w_neg"),
              "all": to_igraph(nodes, undirected_weights(edges, "all"))}

    runs = {v: {} for v in VARIANTS}
    for v, s in itertools.product(VARIANTS, [SEED, *SEEDS]):
        runs[v][s] = run_variant(v, graphs, s)
        print(f"{v} seed {s}: {runs[v][s].max() + 1} communities")

    main_part = pd.read_csv(RES / "part2_node_community.csv").set_index("subreddit")["community_id"]
    assert (main_part.reindex(nodes).to_numpy() == runs["positive"][SEED]).all(), \
        "positive seed-42 partition differs from part2_node_community.csv: rerun part2_communities.py"

    var = pd.DataFrame([summarize(v, runs[v][SEED], graphs, edges, nodes) for v in VARIANTS])
    var.to_csv(RES / "part2_partition_variants.csv", index=False)
    pd.DataFrame({"subreddit": nodes} | {v: runs[v][SEED] for v in VARIANTS}).to_csv(
        RES / "part2_partition_memberships.csv", index=False)
    ari = ari_table(runs)
    ari.to_csv(RES / "part2_partition_ari.csv", index=False)

    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(var.to_string(index=False))
        print(ari.to_string(index=False))


if __name__ == "__main__":
    main()
