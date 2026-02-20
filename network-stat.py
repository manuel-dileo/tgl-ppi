import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import networkx as nx

from dataset import load_grn


def degrees_total(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    out_deg = torch.bincount(edge_index[0], minlength=num_nodes)
    in_deg = torch.bincount(edge_index[1], minlength=num_nodes)
    return (out_deg + in_deg).cpu().numpy()


def edge_set(edge_index: torch.Tensor):
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    return set(zip(src, dst))


def hub_edge_set(edge_index: torch.Tensor, hubs: set):
    # Edge incident to hubs: u in hubs OR v in hubs
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    return {(u, v) for u, v in zip(src, dst) if (u in hubs) or (v in hubs)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return np.nan
    inter = len(a & b)
    union = len(a | b)
    return (inter / union) if union > 0 else np.nan


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    # safe Pearson
    x = x.astype(float)
    y = y.astype(float)
    sx = x.std()
    sy = y.std()
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    # Spearman = Pearson on ranks (ties handled with average ranks approximation via argsort twice)
    # Fast-ish and no scipy dependency.
    def ranks(v):
        # average ranks for ties (simple approach):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(v), dtype=float)

        # tie handling: average ranks within equal-value blocks
        sorted_v = v[order]
        i = 0
        while i < len(v):
            j = i + 1
            while j < len(v) and sorted_v[j] == sorted_v[i]:
                j += 1
            if j - i > 1:
                avg = (i + (j - 1)) / 2.0
                ranks[order[i:j]] = avg
            i = j
        return ranks

    rx = ranks(x)
    ry = ranks(y)
    return pearson_corr(rx, ry)


def compute_stability_metrics(
    temporal_graph,
    num_nodes: int,
    top_frac: float = 0.05,
):
    """
    Returns:
      hub_overlap[t] = Jaccard overlap of hub-incident edges between t-1 and t (t>=1)
      deg_corr_pearson[t] = corr(deg_{t-1}, deg_t)
      deg_corr_spearman[t] = rank-corr(deg_{t-1}, deg_t)
    """
    T = len(temporal_graph)
    k = max(1, int(round(top_frac * num_nodes)))

    hub_overlap = np.full(T, np.nan, dtype=float)
    deg_corr_pearson = np.full(T, np.nan, dtype=float)
    deg_corr_spearman = np.full(T, np.nan, dtype=float)

    prev_hub_edges = None
    prev_deg = None

    for t, g in enumerate(temporal_graph):
        ei = g.edge_index

        # degree vector (total)
        deg = degrees_total(ei, num_nodes)

        # hubs for THIS snapshot: top-k by degree
        # (argpartition is O(n) and fast)
        hubs_idx = np.argpartition(deg, -k)[-k:]
        hubs = set(hubs_idx.tolist())

        # hub-incident edges set
        he = hub_edge_set(ei, hubs)

        # overlap hub-edges between consecutive snapshots
        if prev_hub_edges is not None:
            hub_overlap[t] = jaccard(prev_hub_edges, he)

        # degree-vector correlation between consecutive snapshots
        if prev_deg is not None:
            deg_corr_pearson[t] = pearson_corr(prev_deg, deg)
            deg_corr_spearman[t] = spearman_corr(prev_deg, deg)

        prev_hub_edges = he
        prev_deg = deg

    return hub_overlap, deg_corr_pearson, deg_corr_spearman


def plot_and_save_series(x, y, xlabel, ylabel, outpath):
    plt.figure()
    plt.plot(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(outpath, bbox_inches="tight")
    plt.close()


def stability_only(network_name: str = "gastrulation", top_frac: float = 0.05):
    # Carica solo i dati (niente NX / modularity / clustering)
    from dataset import load_grn

    result = load_grn(network_name)
    temporal_graph = result["graphs"]
    num_nodes = int(result["num_nodes"])
    T = len(temporal_graph)

    hub_overlap, deg_p, deg_s = compute_stability_metrics(
        temporal_graph, num_nodes, top_frac=top_frac
    )

    print(f"\nStability-only metrics for {network_name}")
    print(f"- snapshots: {T}, nodes: {num_nodes}, top_frac hubs: {top_frac} (top-k={max(1,int(round(top_frac*num_nodes)))})")
    print(f"- Hub-edge Jaccard overlap (t-1 vs t): mean={np.nanmean(hub_overlap):.3f}")
    print(f"- Degree-vector Pearson corr (t-1 vs t): mean={np.nanmean(deg_p):.3f}")
    print(f"- Degree-vector Spearman corr (t-1 vs t): mean={np.nanmean(deg_s):.3f}")

    ensure_dir("stats")
    x = np.arange(T)

    plot_and_save_series(
        x, hub_overlap,
        "Snapshot t", f"Hub-edge Jaccard overlap (top {int(top_frac*100)}% nodes)",
        os.path.join("stats", f"{network_name}_hub_edge_overlap.pdf")
    )

    plot_and_save_series(
        x, deg_p,
        "Snapshot t", "Degree-vector Pearson corr (t-1 vs t)",
        os.path.join("stats", f"{network_name}_degree_corr_pearson.pdf")
    )

    plot_and_save_series(
        x, deg_s,
        "Snapshot t", "Degree-vector Spearman corr (t-1 vs t)",
        os.path.join("stats", f"{network_name}_degree_corr_spearman.pdf")
    )

    print("Saved stability plots in ./stats/:")
    print(f"- {network_name}_hub_edge_overlap.pdf")
    print(f"- {network_name}_degree_corr_pearson.pdf")
    print(f"- {network_name}_degree_corr_spearman.pdf")



def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def edge_set_from_edge_index(edge_index: torch.Tensor):
    # edge_index: [2, E]
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    return set(zip(src, dst))


def degrees_in_out_total(edge_index: torch.Tensor, num_nodes: int):
    # out-degree: count of src occurrences
    out_deg = torch.bincount(edge_index[0], minlength=num_nodes).cpu().numpy()
    in_deg = torch.bincount(edge_index[1], minlength=num_nodes).cpu().numpy()
    tot_deg = out_deg + in_deg
    return in_deg, out_deg, tot_deg


def to_nx_undirected(edge_index: torch.Tensor, num_nodes: int):
    # Build undirected simple graph (collapsing multi-edges)
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    src = edge_index[0].tolist()
    dst = edge_index[1].tolist()
    G.add_edges_from(zip(src, dst))
    return G


def safe_degree_assortativity(G: nx.Graph):
    # Can fail / return nan for tiny graphs or no variance
    try:
        val = nx.degree_assortativity_coefficient(G)
        if val is None or np.isnan(val):
            return np.nan
        return float(val)
    except Exception:
        return np.nan


def greedy_modularity(G: nx.Graph):
    # Modularity only well-defined if there are edges
    if G.number_of_edges() == 0:
        return np.nan, 0
    try:
        communities = list(nx.algorithms.community.greedy_modularity_communities(G))
        mod = nx.algorithms.community.modularity(G, communities)
        return float(mod), int(len(communities))
    except Exception:
        return np.nan, 0


def powerlaw_quick_check(deg_array: np.ndarray, min_k: int = 1):
    """
    Quick-and-dirty power-law check on aggregated degrees:
    fit log-log of CCDF for k>=min_k using linear regression.
    Returns slope (should be ~ -(alpha-1) on CCDF), and R^2.
    Not a rigorous test, but useful as a sanity signal.
    """
    deg = deg_array[deg_array >= min_k]
    if deg.size < 50:
        return np.nan, np.nan

    # CCDF
    k_vals = np.arange(deg.min(), deg.max() + 1)
    counts = np.bincount(deg.astype(int))
    counts = counts[counts > 0]
    # Recompute k values aligned with counts
    k_support = np.nonzero(np.bincount(deg.astype(int)))[0]
    pdf = np.bincount(deg.astype(int))[k_support].astype(float)
    cdf = np.cumsum(pdf) / np.sum(pdf)
    ccdf = 1.0 - cdf + (pdf / np.sum(pdf))  # include point mass at k
    # filter positive
    mask = (k_support >= min_k) & (ccdf > 0)
    x = np.log10(k_support[mask])
    y = np.log10(ccdf[mask])
    if x.size < 10:
        return np.nan, np.nan

    # linear regression
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(slope), float(r2)


def main():
    network_name = "gastrulation"

    # Load
    result = load_grn(network_name)
    temporal_graph = result["graphs"]
    num_nodes = int(result["num_nodes"])
    T = len(temporal_graph)

    # A) Totals
    total_edges_all_snapshots = sum(int(g.edge_index.size(1)) for g in temporal_graph)

    print(f"Loaded GRN: {network_name}")
    print(f"Number of temporal snapshots: {T}")
    print(f"Number of nodes (total): {num_nodes}")
    print(f"Total number of edges (sum over snapshots): {total_edges_all_snapshots}")

    # Per-snapshot stats
    edges_t = np.zeros(T, dtype=int)
    density_t = np.zeros(T, dtype=float)
    mean_deg_t = np.zeros(T, dtype=float)
    median_deg_t = np.zeros(T, dtype=float)

    lcc_frac_t = np.zeros(T, dtype=float)
    clustering_t = np.zeros(T, dtype=float)
    assort_t = np.zeros(T, dtype=float)
    modularity_t = np.zeros(T, dtype=float)
    ncomms_t = np.zeros(T, dtype=float)

    # For noise/stability checks
    jaccard_edge_overlap_t = np.full(T, np.nan, dtype=float)  # overlap between t-1 and t

    prev_edgeset = None

    # Aggregate degrees across time (useful for a quick power-law sanity check)
    agg_total_deg = np.zeros(num_nodes, dtype=np.int64)

    for t, g in enumerate(temporal_graph):
        edge_index = g.edge_index
        E = int(edge_index.size(1))
        edges_t[t] = E

        # Directed degrees (in/out) and total
        in_deg, out_deg, tot_deg = degrees_in_out_total(edge_index, num_nodes)
        mean_deg_t[t] = float(np.mean(tot_deg))
        median_deg_t[t] = float(np.median(tot_deg))
        agg_total_deg += tot_deg.astype(np.int64)

        # Density (directed simple baseline): E / (N*(N-1)) if N>1
        if num_nodes > 1:
            density_t[t] = E / (num_nodes * (num_nodes - 1))
        else:
            density_t[t] = np.nan

        # Edge overlap (Jaccard) consecutive snapshots
        cur_edgeset = edge_set_from_edge_index(edge_index)
        if prev_edgeset is not None:
            inter = len(cur_edgeset & prev_edgeset)
            union = len(cur_edgeset | prev_edgeset)
            jaccard_edge_overlap_t[t] = (inter / union) if union > 0 else np.nan
        prev_edgeset = cur_edgeset

        # Build undirected projection for structural stats (communities/clustering/LCC)
        G = to_nx_undirected(edge_index, num_nodes)

        # LCC fraction
        if G.number_of_edges() > 0:
            largest_cc = max(nx.connected_components(G), key=len)
            lcc_frac_t[t] = len(largest_cc) / num_nodes
        else:
            lcc_frac_t[t] = 0.0

        # Clustering
        try:
            clustering_t[t] = nx.average_clustering(G) if G.number_of_edges() > 0 else 0.0
        except Exception:
            clustering_t[t] = np.nan

        # Assortativity
        assort_t[t] = safe_degree_assortativity(G)

        # Community / modularity (greedy)
        mod, ncomms = greedy_modularity(G)
        modularity_t[t] = mod
        ncomms_t[t] = ncomms

    # Quick power-law check on aggregated degrees (sanity, not rigorous)
    slope_ccdf, r2_ccdf = powerlaw_quick_check(agg_total_deg, min_k=1)

    print("\nPer-snapshot summary (mean over time):")
    print(f"- Edges per snapshot: mean={edges_t.mean():.2f}, std={edges_t.std():.2f}, min={edges_t.min()}, max={edges_t.max()}")
    print(f"- Density: mean={np.nanmean(density_t):.6f}")
    print(f"- Mean(total degree): mean={np.nanmean(mean_deg_t):.3f}")
    print(f"- Median(total degree): mean={np.nanmean(median_deg_t):.3f}")
    print(f"- LCC fraction (undirected): mean={np.nanmean(lcc_frac_t):.3f}")
    print(f"- Avg clustering (undirected): mean={np.nanmean(clustering_t):.3f}")
    print(f"- Degree assortativity (undirected): mean={np.nanmean(assort_t):.3f}")
    print(f"- Modularity (greedy, undirected): mean={np.nanmean(modularity_t):.3f} | avg #communities={np.nanmean(ncomms_t):.2f}")
    print(f"- Edge Jaccard overlap (t-1 vs t): mean={np.nanmean(jaccard_edge_overlap_t):.3f} (low => più 'noisy')")

    if not np.isnan(slope_ccdf):
        print("\nAggregated degree CCDF log-log quick check:")
        print(f"- Fitted slope (CCDF): {slope_ccdf:.3f}  | R^2={r2_ccdf:.3f}")
        print("  (Indicazione grezza: una relazione quasi-lineare in log-log con R^2 alto suggerisce heavy-tail)")
    else:
        print("\nAggregated degree CCDF quick check: not enough data to fit reliably.")

    # ---------- Plots ----------
    ensure_dir("stats")
    x = np.arange(T)

    # B) Edges over time (save as requested)
    plt.figure()
    plt.plot(x, edges_t)
    plt.xlabel("Snapshot t")
    plt.ylabel("Number of edges")
    plt.savefig(os.path.join("stats", f"{network_name}_edges.pdf"), bbox_inches="tight")
    plt.close()

    # C) Mean + median degree over time
    plt.figure()
    plt.plot(x, mean_deg_t, label="Mean total degree")
    plt.plot(x, median_deg_t, label="Median total degree")
    plt.xlabel("Snapshot t")
    plt.ylabel("Degree")
    plt.legend()
    plt.savefig(os.path.join("stats", f"{network_name}_degree_stats.pdf"), bbox_inches="tight")
    plt.close()

    # D) Extra useful “complexity vs noise” diagnostics (saved)
    # 1) Edge overlap (Jaccard) over time
    plt.figure()
    plt.plot(x, jaccard_edge_overlap_t)
    plt.xlabel("Snapshot t")
    plt.ylabel("Edge Jaccard overlap (t-1 vs t)")
    plt.savefig(os.path.join("stats", f"{network_name}_edge_overlap.pdf"), bbox_inches="tight")
    plt.close()

    # 2) Structural metrics over time: clustering, modularity, LCC
    plt.figure()
    plt.plot(x, clustering_t, label="Avg clustering (undirected)")
    plt.plot(x, modularity_t, label="Modularity (greedy)")
    plt.plot(x, lcc_frac_t, label="LCC fraction")
    plt.xlabel("Snapshot t")
    plt.ylabel("Metric value")
    plt.legend()
    plt.savefig(os.path.join("stats", f"{network_name}_structure_stats.pdf"), bbox_inches="tight")
    plt.close()

    # 3) Aggregated degree distribution CCDF (log-log) for a quick visual check
    deg = agg_total_deg[agg_total_deg > 0]
    if deg.size > 0:
        max_k = int(deg.max())
        counts = np.bincount(deg.astype(int), minlength=max_k + 1).astype(float)
        k_support = np.nonzero(counts)[0]
        pdf = counts[k_support] / counts[k_support].sum()
        cdf = np.cumsum(pdf)
        ccdf = 1.0 - cdf + pdf  # include point mass at k

        plt.figure()
        plt.loglog(k_support, ccdf, marker="o", linestyle="none")
        plt.xlabel("k (aggregated total degree)")
        plt.ylabel("CCDF P(K ≥ k)")
        plt.savefig(os.path.join("stats", f"{network_name}_degree_ccdf.pdf"), bbox_inches="tight")
        plt.close()

    print("\nSaved plots in ./stats/:")
    print(f"- {network_name}_edges.pdf")
    print(f"- {network_name}_degree_stats.pdf")
    print(f"- {network_name}_edge_overlap.pdf")
    print(f"- {network_name}_structure_stats.pdf")
    print(f"- {network_name}_degree_ccdf.pdf")

def build_edge_sets(temporal_graph):
    """Precompute edge sets for each snapshot (fast, no NX)."""
    edge_sets = []
    for g in temporal_graph:
        edge_sets.append(edge_set_from_edge_index(g.edge_index))
    return edge_sets


def compute_reappear_rate(edge_sets, w: int = 5):
    """
    reappear[t] = |E_t ∩ (E_{t-w} ∪ ... ∪ E_{t-1})| / |E_t|
    Returns: mean_reappear, reappear (array length T)
    """
    T = len(edge_sets)
    reappear = np.full(T, np.nan, dtype=float)

    for t in range(T):
        past_union = set()
        for s in range(max(0, t - w), t):
            past_union |= edge_sets[s]

        Et = edge_sets[t]
        if len(Et) == 0:
            reappear[t] = np.nan
        else:
            reappear[t] = len(Et & past_union) / len(Et)

    return float(np.nanmean(reappear)), reappear


def reappear_only(network_name: str = "gastrulation", w: int = 5):
    """Standalone runner: only compute and plot reappear rate (no heavy analysis)."""
    result = load_grn(network_name)
    temporal_graph = result["graphs"]
    T = len(temporal_graph)

    edge_sets = build_edge_sets(temporal_graph)
    mean_rep, rep = compute_reappear_rate(edge_sets, w=w)

    print(f"\nReappear-rate for {network_name} (window w={w})")
    print(f"- snapshots: {T}")
    print(f"- mean reappear rate: {mean_rep:.4f}")
    print(f"- min/median/max: {np.nanmin(rep):.4f} / {np.nanmedian(rep):.4f} / {np.nanmax(rep):.4f}")

    ensure_dir("stats")
    x = np.arange(T)
    plot_and_save_series(
        x, rep,
        "Snapshot t", f"Reappear rate (edge seen in previous {w} snapshots)",
        os.path.join("stats", f"{network_name}_reappear_w{w}.pdf")
    )

    print(f"Saved: stats/{network_name}_reappear_w{w}.pdf")



if __name__ == "__main__":
    #main()
    #stability_only("gastrulation", top_frac=0.05)
     for w in [1, 3, 5, 10]:
        reappear_only("gastrulation", w=w)
