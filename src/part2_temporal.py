"""Part 2 / issue #17 (RQ3): communities and hostility over time, and whether conflict is bursty.

Outputs
- results/part2_temporal_quarters.csv     one row per quarter: links, negative rate, quarterly Leiden (#communities,
                                          modularity), agreement with the all-data partition, and matching to the
                                          next quarter (Jaccard)
- results/part2_temporal_polarization.csv per quarter x partition ("fixed" = all-data Leiden, "quarterly" = that
                                          quarter's Leiden): the RQ1 within/between test of part2_polarization.py
- results/part2_community_tracking.csv    labeled community x quarter: best-matching quarterly community, Jaccard
- results/part2_hostility_time.csv        top community pairs x quarter x partition: links, negative links, rate
- results/part2_burstiness.csv            share of negative (and positive) links in the top 1% / 5% of weeks and
                                          days, vs. a sign-shuffle null; aggregate and per attacking subreddit
- results/part2_burst_top_weeks.csv       the weeks with the most negative links and their biggest senders
- results/part2_cell_source_check.csv    top senders of the C11 -> C1 cell's negative links since 2016Q4, and its
                                          rate without the top sender (the subreddit_stats burst)
- figures/part2_hostility_time.{pdf,png}  hostility between the top community pairs per quarter, fixed and matched
- figures/part2_burstiness.{pdf,png}      weekly negative / positive links with the top 1% weeks marked
Run (from src/, after part2_communities.py, part2_labels.py and part2_polarization.py): python part2_temporal.py

Quarters: the quarterly snapshots with at least MIN_QUARTER_LINKS core links (drops 2013Q4, which has 26 links).
2017Q2 holds only April 2017 (the data end on 2017-04-30); it is kept and flagged partial.
Quarterly Leiden: same method as part2_communities.py (positive-link graph, seed SEED) on one quarter's core links;
it covers the subreddits with a positive link that quarter.
Matching (Jaccard = |A n B| / |A u B|, computed on the subreddits both partitions cover, so node turnover between
quarters does not count as community change; turnover is reported separately as active_jaccard_next):
- consecutive quarters: for each quarterly community with >= MIN_MATCH_SIZE shared members, the best Jaccard to a
  community of the next quarter; reported as the size-weighted mean and the share with Jaccard >= 0.5.
- tracking the labeled all-data communities: in each quarter, the quarterly community with the highest Jaccard to
  labeled community L (restricted to L's members active that quarter). If two tracked communities match the same
  quarterly community that quarter they have merged, and hostility between them is undefined (NaN).
Hostility over time: neg rate = negative links / all links from community i to community j in the quarter, for
the N_PAIRS off-diagonal pairs of labeled communities with the most negative links overall (pair_set =
"most_negative"; driven by the size of C0 and C1), plus the N_TARGETED pairs most over-represented against their
source's own negative rate in the all-data hostility matrix (pair_set = "most_targeted": highest ratio_to_row among
cells with >= MIN_TARGET_LINKS links, z > 0, Bonferroni p < 0.05). ci_low / ci_high: 95% Wilson interval. src_quarter_rate: the fixed source community's negative rate toward all labeled
communities that quarter; ratio_to_source = neg_rate / src_quarter_rate. "fixed" uses the
all-data Leiden membership (the plan's fallback, §6); "matched" uses each quarter's own communities matched to
the labeled ones. trend_rho / trend_p: Spearman correlation of the fixed-partition rate with time over the full
quarters (2017Q2 excluded), and the same for rate / that quarter's overall negative rate.
Burstiness: weekly (Monday-start, full weeks only) and daily counts of negative links. share_top = share of all
negative links that fall in the top 1% (or 5%) of periods ranked by their negative count; uniform = top fraction
of periods. Because activity also varies, the null shuffles signs across links N_SHUFFLES times (keeping every
period's volume) and recomputes the same share. Positive links are given the same statistic for reference.
Per attacker: for each subreddit with >= MIN_SOURCE_NEG negative links, the share of its negative links in its
own top 1% of days, vs. its own signs shuffled across its links (median over subreddits; p from a one-sided
sign test of observed > null mean per subreddit).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import adjusted_rand_score

from load import ROOT, list_snapshots, load_edges
import plot_style  # shared figure style (#29)
from part2_communities import SEED, leiden, to_igraph, undirected_weights
from part2_polarization import polarization_rows

RES = ROOT / "results"
FIG = ROOT / "figures"
MIN_QUARTER_LINKS = 10_000
PARTIAL = {"2017Q2"}
MIN_MATCH_SIZE = 50
N_PAIRS = 6               # pairs with the most negative links (dominated by the two big communities C0, C1)
N_TARGETED = 3            # plus the most over-targeted pairs from the hostility matrix
MIN_TARGET_LINKS = 1000
N_SHUFFLES = 100
N_SHUFFLES_POL = 50       # per quarter x partition in the temporal polarization table
MIN_SOURCE_NEG = 50
TOP_FRACS = [0.01, 0.05]


def quarterly_partition(edges: pd.DataFrame) -> pd.Series:
    """Leiden (seed SEED) on one period's positive-link graph; index = covered subreddits."""
    und = undirected_weights(edges, "positive")
    nodes = sorted(set(und["a"]) | set(und["b"]))
    g = to_igraph(nodes, und)
    memb = leiden(g, SEED)
    return pd.Series(memb, index=nodes, name=g.modularity(memb.tolist(), weights="weight"))


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for k successes out of n (NaN where n = 0)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def jaccard_matrix(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jaccard between every community of a and every community of b over their shared nodes.

    Returns (J [n_a x n_b], sizes of a's communities on shared nodes, sizes of b's communities on shared nodes).
    """
    shared = a.index.intersection(b.index)
    x, y = a[shared].to_numpy(), b[shared].to_numpy()
    na, nb = x.max() + 1, y.max() + 1
    inter = np.zeros((na, nb))
    np.add.at(inter, (x, y), 1)
    sa, sb = np.bincount(x, minlength=na), np.bincount(y, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        J = inter / (sa[:, None] + sb[None, :] - inter)
    return np.nan_to_num(J), sa, sb


def match_stats(a: pd.Series, b: pd.Series) -> dict:
    """How well a's communities continue in b: size-weighted mean best Jaccard, share with best Jaccard >= 0.5."""
    J, sa, _ = jaccard_matrix(a, b)
    big = sa >= MIN_MATCH_SIZE
    if not big.any():
        return {"match_n_comm": 0}
    best = J.max(axis=1)[big]
    shared = a.index.intersection(b.index)
    return {"match_n_comm": int(big.sum()), "match_jaccard_wmean": np.average(best, weights=sa[big]),
            "match_share_ge_0.5": (best >= 0.5).mean(), "ari_next_shared": adjusted_rand_score(a[shared], b[shared]),
            "active_jaccard_next": len(shared) / len(a.index.union(b.index))}


def track(fixed: pd.Series, quarterly: pd.Series, comms: list[int]) -> pd.DataFrame:
    """For each labeled community: best-matching quarterly community (Jaccard on nodes both cover)."""
    J, sa, _ = jaccard_matrix(fixed, quarterly)
    rows = []
    for c in comms:
        active = int(sa[c]) if c < len(sa) else 0
        j = int(J[c].argmax()) if active else -1  # -1: no member of c is active this quarter
        rows.append({"community_id": c, "active_members": active,
                     "matched_comm": j, "jaccard": J[c, j] if j >= 0 else np.nan})
    out = pd.DataFrame(rows)
    out["merged"] = out.duplicated("matched_comm", keep=False) & (out["matched_comm"] >= 0)
    return out


def pair_rates(edges: pd.DataFrame, memb: pd.Series, pairs: list[tuple]) -> list[dict]:
    """Links / negative links from community-set i to community-set j; memb maps subreddit -> community."""
    e = edges[edges["src"].isin(memb.index) & edges["dst"].isin(memb.index)]
    cs, cd, neg = e["src"].map(memb).to_numpy(), e["dst"].map(memb).to_numpy(), (e["sign"] < 0).to_numpy()
    rows = []
    for i, j, mi, mj in pairs:  # mi / mj: community ids in memb standing for labeled i / j (None = undefined)
        if mi is None or mj is None:
            rows.append({"src_comm": i, "dst_comm": j, "n_links": 0, "n_negative": 0, "neg_rate": np.nan})
            continue
        m = (cs == mi) & (cd == mj)
        rows.append({"src_comm": i, "dst_comm": j, "n_links": int(m.sum()), "n_negative": int(neg[m].sum()),
                     "neg_rate": neg[m].mean() if m.any() else np.nan})
    return rows


def top_pairs(edges: pd.DataFrame, fixed: pd.Series, comms: list[int], n: int) -> list[tuple[int, int]]:
    """The n off-diagonal (source, target) pairs of labeled communities with the most negative links overall."""
    e = edges[(edges["sign"] < 0) & edges["src"].isin(fixed.index) & edges["dst"].isin(fixed.index)]
    cs, cd = e["src"].map(fixed), e["dst"].map(fixed)
    keep = cs.isin(comms) & cd.isin(comms) & (cs != cd)
    counts = pd.DataFrame({"s": cs[keep], "d": cd[keep]}).value_counts().head(n)
    return [(int(s), int(d)) for s, d in counts.index]


def targeted_pairs(n: int) -> list[tuple[int, int]]:
    """The n off-diagonal pairs most over-represented against the source's own rate (part2_hostility_long.csv):
    highest ratio_to_row among cells with >= MIN_TARGET_LINKS links, z > 0 and Bonferroni p < 0.05."""
    h = pd.read_csv(RES / "part2_hostility_long.csv")
    h = h[(h["src_comm"] != h["dst_comm"]) & (h["n_links"] >= MIN_TARGET_LINKS) & (h["p_bonf"] < 0.05) & (h["z"] > 0)]
    h = h.sort_values("ratio_to_row", ascending=False).head(n)
    return [(int(s), int(d)) for s, d in zip(h["src_comm"], h["dst_comm"])]


def source_rates(edges: pd.DataFrame, fixed: pd.Series, comms: list[int]) -> dict[int, float]:
    """Negative rate of each labeled community's links to all labeled communities (the hostility-matrix row rate)."""
    e = edges[edges["src"].map(fixed).isin(comms) & edges["dst"].map(fixed).isin(comms)]
    return (e["sign"] < 0).groupby(e["src"].map(fixed)).mean().to_dict()


def top_share(counts: np.ndarray, frac: float) -> float:
    """Share of the total in the top ceil(frac * #periods) periods."""
    k = max(1, int(np.ceil(frac * len(counts))))
    return np.sort(counts)[::-1][:k].sum() / counts.sum()


def first_monday(ts: pd.Series) -> pd.Timestamp:
    """The first Monday on or after the earliest timestamp (start of the first full week)."""
    d0 = ts.min().normalize()
    return d0 + pd.Timedelta(days=(7 - d0.weekday()) % 7)


def period_index(ts: pd.Series, freq: str) -> tuple[np.ndarray, int]:
    """Integer period per link (week: Monday-start full weeks; day) and #periods; partial weeks -> -1."""
    if freq == "day":
        days = ts.dt.normalize()
        first = days.min()
        idx = ((days - first).dt.days).to_numpy().copy()
        return idx, int(idx.max() + 1)
    start = first_monday(ts)
    end = ts.max().normalize() - pd.Timedelta(days=(ts.max().weekday() + 1) % 7)  # last Sunday on/before the end
    n = ((end - start).days + 1) // 7
    idx = ((ts - start).dt.days // 7).to_numpy().copy()
    idx[(ts < start).to_numpy() | (idx >= n)] = -1
    return idx, int(n)


def burstiness(edges: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for freq in ("week", "day"):
        idx, n = period_index(edges["ts"], freq)
        ok = idx >= 0
        idx, neg = idx[ok], (edges["sign"] < 0).to_numpy()[ok]
        neg_c = np.bincount(idx[neg], minlength=n)
        pos_c = np.bincount(idx[~neg], minlength=n)
        for frac in TOP_FRACS:
            null = np.array([top_share(np.bincount(idx[rng.permutation(neg)], minlength=n), frac)
                             for _ in range(N_SHUFFLES)])
            obs = top_share(neg_c, frac)
            rows.append({"level": "all links", "period": freq, "top_frac": frac, "n_periods": n,
                         "k_top": max(1, int(np.ceil(frac * n))), "uniform": max(1, int(np.ceil(frac * n))) / n,
                         "share_top_neg": obs, "share_top_pos": top_share(pos_c, frac),
                         "null_mean": null.mean(), "null_std": null.std(ddof=1),
                         "z": (obs - null.mean()) / null.std(ddof=1),
                         "p_emp": ((null >= obs).sum() + 1) / (N_SHUFFLES + 1)})
    rows.append(source_burstiness(edges, rng))
    return pd.DataFrame(rows)


def source_burstiness(edges: pd.DataFrame, rng: np.random.Generator, frac: float = 0.01) -> dict:
    """Per attacker: share of its negative links in its own top `frac` of days vs. its signs shuffled."""
    idx, n = period_index(edges["ts"], "day")
    e = pd.DataFrame({"src": edges["src"].to_numpy(), "day": idx, "neg": (edges["sign"] < 0).to_numpy()})
    obs, null, null_pos = [], [], []
    for _, g in e.groupby("src"):
        neg = g["neg"].to_numpy()
        if neg.sum() < MIN_SOURCE_NEG:
            continue
        day = g["day"].to_numpy()
        obs.append(top_share(np.bincount(day[neg], minlength=n), frac))
        null.append(np.mean([top_share(np.bincount(day[rng.permutation(neg)], minlength=n), frac)
                             for _ in range(20)]))
        null_pos.append(top_share(np.bincount(day[~neg], minlength=n), frac))
    obs, null = np.array(obs), np.array(null)
    above = int((obs > null).sum())
    if not len(obs):  # no subreddit with enough negative links
        return {"level": f"per attacker (>= {MIN_SOURCE_NEG} neg links)", "period": "day", "top_frac": frac,
                "n_sources": 0}
    return {"level": f"per attacker (>= {MIN_SOURCE_NEG} neg links)", "period": "day", "top_frac": frac,
            "n_periods": n, "k_top": max(1, int(np.ceil(frac * n))), "uniform": max(1, int(np.ceil(frac * n))) / n,
            "share_top_neg": float(np.median(obs)), "share_top_pos": float(np.median(null_pos)),
            "null_mean": float(np.median(null)), "null_std": np.nan, "z": np.nan,
            "p_emp": binomtest(above, len(obs), 0.5, alternative="greater").pvalue,
            "n_sources": len(obs), "n_sources_above_null": above}  # p_emp here = one-sided sign test


def top_weeks(edges: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    idx, n = period_index(edges["ts"], "week")
    e = edges.assign(week=idx)
    e = e[e["week"] >= 0]
    start = first_monday(edges["ts"])
    neg = e[e["sign"] < 0]
    weekly = neg.groupby("week").size().reindex(range(n), fill_value=0)
    wk = weekly.sort_values(ascending=False).head(k)
    tot = e.groupby("week").size()
    vol_rank = tot.rank(ascending=False)
    rows = []
    for w, c in wk.items():
        senders = neg[neg["week"] == w]["src"].value_counts().head(3)
        rows.append({"week_start": (start + pd.Timedelta(weeks=int(w))).date(), "n_negative": int(c),
                     "n_links": int(tot[w]), "neg_rate": c / tot[w], "volume_rank": float(vol_rank[w]),
                     "median_weekly_negative": float(weekly.median()),
                     "top_senders": "; ".join(f"{s} ({v})" for s, v in senders.items())})
    return pd.DataFrame(rows)


def source_concentration(edges: pd.DataFrame, fixed: pd.Series, src_comm: int, dst_comm: int,
                         since: str, k: int = 3) -> pd.DataFrame:
    """Who sends a community pair's negative links since `since`, and the pair's rate without the top
    sender vs. the source community's own rate without it (is a hot cell one account's burst?)."""
    sc, dc = edges["src"].map(fixed), edges["dst"].map(fixed)
    cell = edges[(sc == src_comm) & (dc == dst_comm)]
    recent = cell[(cell["sign"] < 0) & (cell["ts"].dt.to_period("Q").astype(str) >= since)]
    top = recent["src"].value_counts().head(k)
    own = edges[sc == src_comm]
    if top.empty:
        return pd.DataFrame()
    drop = top.index[0]
    return pd.DataFrame([{"src_comm": src_comm, "dst_comm": dst_comm, "since": since,
                          "n_negative_since": len(recent), "sender": name, "sender_negative_since": int(n),
                          "cell_rate_without_top": (cell.loc[cell["src"] != drop, "sign"] < 0).mean(),
                          "source_rate_without_top": (own.loc[own["src"] != drop, "sign"] < 0).mean(),
                          "source_rate": (own["sign"] < 0).mean()} for name, n in top.items()])


def save(fig, name: str) -> None:
    """Write figures/<name>.pdf/.png; no PDF creation date, so reruns give identical files."""
    FIG.mkdir(exist_ok=True)
    plot_style.save(fig, FIG / name)


def plot_hostility_time(ht: pd.DataFrame, quarters: pd.DataFrame, names: dict[int, str]) -> None:
    """Three panels: most-negative pairs (fixed), most-targeted pairs (fixed), most-negative pairs (matched).

    Shaded bands are 95% Wilson intervals; matched points resting on few links are noisy.
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)
    qs = quarters["quarter"].tolist()
    x = np.arange(len(qs))
    panels = [("fixed", "most_negative", "Most negative links, fixed all-data communities"),
              ("fixed", "most_targeted", "Most over-targeted (vs. source's own rate), fixed communities"),
              ("matched", "most_negative", "Most negative links, per-quarter Leiden matched to labels")]
    for ax, (part, pset, title) in zip(axes, panels):
        d = ht[(ht["partition"] == part) & (ht["pair_set"] == pset)]
        for (i, j), g in d.groupby(["src_comm", "dst_comm"], sort=False):
            g = g.set_index("quarter").reindex(qs)
            line, = ax.plot(x, 100 * g["neg_rate"], marker="o", ms=3, lw=1.2,
                            label=f"C{i} {names[i]} → C{j} {names[j]}")
            ax.fill_between(x, 100 * g["ci_low"], 100 * g["ci_high"], color=line.get_color(), alpha=0.15, lw=0)
            if pset == "most_targeted":  # over-targeting is relative to the source's own rate: show it
                ax.plot(x, 100 * g["src_quarter_rate"], color=line.get_color(), ls=":", lw=1,
                        label=f"C{i} {names[i]}: own rate to all labeled")
        ax.plot(x, 100 * quarters["neg_rate"], color=plot_style.NEUTRAL, ls="--", lw=1, label="all core links")
        ax.set_xticks(x, qs, rotation=60, fontsize=7)
        ax.axvline(len(qs) - 1.5, color=plot_style.NEUTRAL, lw=0.6, ls=":")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    axes[0].set_ylabel("% negative links, source → target")
    fig.suptitle("Hostility between labeled communities per quarter (bands: 95% Wilson CI; 2017Q2 = April only)")
    fig.tight_layout()
    save(fig, "part2_hostility_time")


def plot_burstiness(edges: pd.DataFrame) -> None:
    idx, n = period_index(edges["ts"], "week")
    ok = idx >= 0
    neg = (edges["sign"] < 0).to_numpy()
    neg_c = np.bincount(idx[ok & neg], minlength=n)
    pos_c = np.bincount(idx[ok & ~neg], minlength=n)
    start = first_monday(edges["ts"])
    dates = start + pd.to_timedelta(np.arange(n) * 7, unit="D")
    k = max(1, int(np.ceil(0.01 * n)))
    top = np.argsort(neg_c)[::-1][:k]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(dates, neg_c, lw=1, color=plot_style.NEGATIVE, label="negative links")
    ax.plot(dates, pos_c / 10, lw=1, color=plot_style.POSITIVE, alpha=0.6, label="positive links / 10")
    ax.scatter(dates[top], neg_c[top], color=plot_style.TEXT, zorder=3, s=15, label=f"top 1% weeks (k={k})")
    ax.set_ylabel("links per week (core graph)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Weekly negative and positive links")
    fig.tight_layout()
    save(fig, "part2_burstiness")


def main() -> None:
    rng = np.random.default_rng(SEED)
    edges = load_edges(core_only=True)
    edges["quarter"] = edges["ts"].dt.to_period("Q").astype(str)
    fixed = pd.read_csv(RES / "part2_node_community.csv").set_index("subreddit")["community_id"]
    labels = json.load(open(RES / "part2_community_labels.json", encoding="utf-8"))
    names = {r["community_id"]: r["label"] for r in labels}
    comms = list(names)

    quarters = [q for q in list_snapshots() if (edges["quarter"] == q).sum() >= MIN_QUARTER_LINKS]
    qedges = {q: edges[edges["quarter"] == q] for q in quarters}
    qpart = {q: quarterly_partition(qedges[q]) for q in quarters}
    pair_set = {p: "most_negative" for p in top_pairs(edges, fixed, comms, N_PAIRS)}
    pair_set |= {p: "most_targeted" for p in targeted_pairs(N_TARGETED) if p not in pair_set}
    pairs = list(pair_set)

    qrows, pol_rows, track_rows, ht_rows = [], [], [], []
    for k, q in enumerate(quarters):
        e, p = qedges[q], qpart[q]
        shared = p.index.intersection(fixed.index)
        sizes = np.bincount(p.to_numpy())
        row = {"quarter": q, "partial": q in PARTIAL, "n_links": len(e), "n_negative": int((e["sign"] < 0).sum()),
               "neg_rate": (e["sign"] < 0).mean(), "n_nodes": len(p), "n_communities": len(sizes),
               "n_comm_ge_50": int((sizes >= 50).sum()), "modularity": p.name,
               "ari_to_alldata": adjusted_rand_score(fixed[shared], p[shared])}
        if k + 1 < len(quarters):
            row |= match_stats(p, qpart[quarters[k + 1]])
        qrows.append(row)

        for part, memb in (("fixed", fixed), ("quarterly", p)):
            pol_rows += [{"quarter": q, "partition": part} | r
                         for r in polarization_rows(memb, e, rng, N_SHUFFLES_POL)]

        tr = track(fixed, p, comms).assign(quarter=q)
        track_rows.append(tr)
        m = tr.set_index("community_id")
        ht_rows += [r | {"quarter": q, "partition": "fixed"}
                    for r in pair_rates(e, fixed, [(i, j, i, j) for i, j in pairs])]
        mc = {c: (None if m.loc[c, "matched_comm"] < 0 else int(m.loc[c, "matched_comm"])) for c in comms}
        matched = [(i, j, None if mc[i] == mc[j] else mc[i], mc[j]) for i, j in pairs]  # same match = merged
        ht_rows += [r | {"quarter": q, "partition": "matched"} for r in pair_rates(e, p, matched)]

    quarters_df = pd.DataFrame(qrows)
    quarters_df.to_csv(RES / "part2_temporal_quarters.csv", index=False)
    pd.DataFrame(pol_rows).to_csv(RES / "part2_temporal_polarization.csv", index=False)
    tracking = pd.concat(track_rows)
    tracking.insert(1, "label", tracking["community_id"].map(names))
    tracking.to_csv(RES / "part2_community_tracking.csv", index=False)

    ht = pd.DataFrame(ht_rows)
    ht["pair_set"] = [pair_set[(i, j)] for i, j in zip(ht["src_comm"], ht["dst_comm"])]
    ht["ci_low"], ht["ci_high"] = wilson(ht["n_negative"].to_numpy(), ht["n_links"].to_numpy())
    ht = ht.merge(quarters_df[["quarter", "neg_rate"]].rename(columns={"neg_rate": "quarter_neg_rate"}), on="quarter")
    ht["ratio_to_quarter"] = ht["neg_rate"] / ht["quarter_neg_rate"]
    src_rate = pd.DataFrame([{"quarter": q, "src_comm": c, "src_quarter_rate": r}  # fixed source community's own rate
                             for q in quarters for c, r in source_rates(qedges[q], fixed, comms).items()])
    ht = ht.merge(src_rate, on=["quarter", "src_comm"], how="left")
    ht["ratio_to_source"] = ht["neg_rate"] / ht["src_quarter_rate"]
    ht.insert(1, "src_label", ht["src_comm"].map(names))
    ht.insert(3, "dst_label", ht["dst_comm"].map(names))
    full = ht[(ht["partition"] == "fixed") & ~ht["quarter"].isin(PARTIAL)]
    trend = []
    for (i, j, pset), g in full.groupby(["src_comm", "dst_comm", "pair_set"]):
        g = g.sort_values("quarter")
        t = np.arange(len(g))
        r1, r2 = spearmanr(t, g["neg_rate"]), spearmanr(t, g["ratio_to_quarter"])
        trend.append({"src_comm": i, "dst_comm": j, "pair_set": pset, "trend_rho": r1.statistic, "trend_p": r1.pvalue,
                      "trend_rho_ratio": r2.statistic, "trend_p_ratio": r2.pvalue})
    ht = ht.merge(pd.DataFrame(trend), on=["src_comm", "dst_comm", "pair_set"], how="left")
    ht.to_csv(RES / "part2_hostility_time.csv", index=False)
    plot_hostility_time(ht, quarters_df, names)

    # C11 Cryptocurrency -> C1 Politics, news & drama: the hottest over-targeted cell (part2_SUMMARY)
    source_concentration(edges, fixed, 11, 1, "2016Q4").to_csv(RES / "part2_cell_source_check.csv", index=False)

    burst = burstiness(edges, rng)
    burst.to_csv(RES / "part2_burstiness.csv", index=False)
    weeks = top_weeks(edges)
    weeks.to_csv(RES / "part2_burst_top_weeks.csv", index=False)
    plot_burstiness(edges)

    with pd.option_context("display.width", 240, "display.float_format", "{:.3f}".format,
                           "display.max_columns", 30):
        print(quarters_df.to_string(index=False))
        pol = pd.DataFrame(pol_rows)
        print(pol[pol["unit"] == "link"].pivot_table(index="quarter", columns=["partition", "null"],
                                                     values=["between_within_ratio", "z"]).to_string())
        print(tracking.groupby("label")[["jaccard"]].agg(["median", "min"]).to_string())
        print(tracking.groupby("quarter")["merged"].sum().to_string())
        print(ht.drop_duplicates(["src_comm", "dst_comm"])[["src_label", "dst_label", "trend_rho", "trend_p",
                                                             "trend_rho_ratio", "trend_p_ratio"]].to_string(index=False))
        print(ht.pivot_table(index="quarter", columns=["partition", "src_comm", "dst_comm"], values="neg_rate").round(3).to_string())
        print(burst.to_string(index=False))
        print(weeks.to_string(index=False))


if __name__ == "__main__":
    main()
