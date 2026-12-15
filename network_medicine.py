"""
Section 3 – Network Medicine: Breast Cancer Gene Network
Complex Data in Health (UPM)

What this script does:
  1. Starts from a list of well-known breast cancer genes (seed genes)
  2. Downloads their protein-protein interactions from STRING (human, score >= 0.7)
  3. Builds a network (node = gene, edge = interaction)
  4. Finds the most important genes (centrality: degree, betweenness, closeness, eigenvector)
  5. Finds groups of genes that work together (Louvain communities)
  6. Draws the network and a bar chart of the top hub genes
  7. Asks STRING what each group does (KEGG pathways + GO processes)
  8. Prints a short summary for the report

Run:   python network_medicine.py
Output: everything is saved in the results/ folder.
"""

import os
import time

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import requests

# ---------------- Settings ----------------
STRING_API = "https://string-db.org/api"
SPECIES = 9606        # 9606 = human
MIN_SCORE = 700       # STRING confidence 0.7 = "high confidence"
EXTRA_GENES = 30      # how many extra interacting genes STRING may add
RESULTS = "results"

# Inherited risk genes + genes often mutated in tumours / hormone receptors
SEED_GENES = [
    "BRCA1", "BRCA2", "PALB2", "CHEK2", "ATM", "TP53", "PTEN", "CDH1", "STK11",
    "BARD1", "RAD51C", "RAD51D",
    "PIK3CA", "AKT1", "ERBB2", "ESR1", "PGR", "GATA3", "MAP3K1", "CCND1", "MYC",
    "FOXA1", "KMT2C", "RB1", "NF1",
]


# ---------------- STRING API ----------------
def string_request(endpoint, genes, **extra):
    """Send a request to the STRING API and return the result as a table."""
    data = {
        "identifiers": "\r".join(genes),
        "species": SPECIES,
        "caller_identity": "upm_cdh_student_project",
        **extra,
    }
    r = requests.post(f"{STRING_API}/json/{endpoint}", data=data, timeout=60)
    r.raise_for_status()
    return pd.DataFrame(r.json())


def get_network():
    """Step 2: download interactions."""
    edges = string_request("network", SEED_GENES,
                           required_score=MIN_SCORE, add_nodes=EXTRA_GENES)
    edges = edges[["preferredName_A", "preferredName_B", "score"]].drop_duplicates()
    edges.columns = ["gene_A", "gene_B", "score"]
    edges.to_csv(f"{RESULTS}/edges.csv", index=False)
    print(f"{len(edges)} interactions downloaded")
    return edges


# ---------------- Network ----------------
def build_graph(edges):
    """Step 3: build the network and keep the biggest connected part."""
    G = nx.Graph()
    for row in edges.itertuples():
        G.add_edge(row.gene_A, row.gene_B, weight=row.score)
    largest = max(nx.connected_components(G), key=len)
    G = G.subgraph(largest).copy()

    missing = [g for g in SEED_GENES if g not in G]
    summary = {
        "Nodes (genes)": G.number_of_nodes(),
        "Edges (interactions)": G.number_of_edges(),
        "Density": round(nx.density(G), 3),
        "Average degree": round(2 * G.number_of_edges() / G.number_of_nodes(), 2),
        "Average clustering": round(nx.average_clustering(G), 3),
        "Average shortest path": round(nx.average_shortest_path_length(G), 2),
        "Seed genes not in network": ", ".join(missing) if missing else "none",
    }
    pd.Series(summary).to_frame("value").to_csv(f"{RESULTS}/network_summary.csv")
    print("\nNetwork summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return G


def centrality(G):
    """Step 4: find the most important genes."""
    cent = pd.DataFrame({
        "degree": dict(G.degree()),                      # number of partners -> hub
        "betweenness": nx.betweenness_centrality(G),     # bridge between others
        "closeness": nx.closeness_centrality(G),         # close to everyone
        "eigenvector": nx.eigenvector_centrality(G, max_iter=1000),  # linked to important genes
    })
    cent["seed_gene"] = cent.index.isin(SEED_GENES)
    cent = cent.sort_values("degree", ascending=False).round(3)
    print("\nTop 10 hub genes:")
    print(cent.head(10).to_string())
    return cent


def find_communities(G, cent):
    """Step 5: Louvain communities (groups of genes that work together)."""
    communities = nx.community.louvain_communities(G, weight="weight", seed=42)
    communities = sorted(communities, key=len, reverse=True)
    node_comm = {g: i + 1 for i, c in enumerate(communities) for g in c}
    cent["community"] = cent.index.map(node_comm)
    cent.to_csv(f"{RESULTS}/centrality.csv")

    table = pd.DataFrame({
        "community": range(1, len(communities) + 1),
        "size": [len(c) for c in communities],
        "genes": [", ".join(sorted(c)) for c in communities],
    })
    table.to_csv(f"{RESULTS}/communities.csv", index=False)
    modularity = nx.community.modularity(G, communities)
    print(f"\nLouvain: {len(communities)} communities, modularity = {modularity:.3f}")
    print(table.to_string(index=False))
    return communities, node_comm, modularity


# ---------------- Figures ----------------
def plot_top_hubs(cent):
    top = cent.head(15)
    colors = ["#c0392b" if s else "#2c7fb8" for s in top.seed_gene]
    plt.figure(figsize=(9, 5))
    plt.bar(top.index, top.degree, color=colors)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Degree (number of partners)")
    plt.title("Top 15 hub genes (red = seed gene, blue = added by STRING)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/top_hubs.png", dpi=200)
    plt.close()


def plot_network(G, communities, node_comm):
    pos = nx.spring_layout(G, seed=42, k=0.6)
    cmap = plt.get_cmap("tab10")
    plt.figure(figsize=(13, 10))
    nx.draw_networkx_edges(G, pos, alpha=0.25, width=0.8)
    nx.draw_networkx_nodes(
        G, pos,
        node_color=[cmap((node_comm[n] - 1) % 10) for n in G],
        node_size=[80 + 40 * G.degree(n) for n in G],
        edgecolors=["black" if n in SEED_GENES else "white" for n in G],
        linewidths=1.5,
    )
    nx.draw_networkx_labels(G, pos, font_size=8)
    for i in range(len(communities)):
        plt.scatter([], [], color=cmap(i % 10), label=f"Community {i + 1}")
    plt.legend(loc="lower left")
    plt.title("Breast cancer protein interaction network (STRING, score ≥ 0.7)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/network.png", dpi=200)
    plt.close()


# ---------------- Enrichment ----------------
def enrichment(communities):
    """Step 7: what does each group do? (low FDR = more reliable)"""
    rows = []
    for i, c in enumerate(communities, start=1):
        if len(c) < 3:
            continue
        enr = string_request("enrichment", sorted(c))
        time.sleep(1)  # be polite to the STRING server
        if enr.empty:
            continue
        enr = enr[enr.category.isin(["KEGG", "Process"])].sort_values("fdr").head(3)
        for e in enr.itertuples():
            rows.append({"community": i, "source": e.category, "term": e.description,
                         "genes_in_term": e.number_of_genes, "fdr": f"{e.fdr:.1e}"})
    table = pd.DataFrame(rows)
    table.to_csv(f"{RESULTS}/enrichment.csv", index=False)
    print("\nEnrichment (top 3 per community):")
    print(table.to_string(index=False) if not table.empty else "  no results")


# ---------------- Main ----------------
def main():
    os.makedirs(RESULTS, exist_ok=True)
    edges = get_network()
    G = build_graph(edges)
    cent = centrality(G)
    communities, node_comm, modularity = find_communities(G, cent)
    plot_top_hubs(cent)
    plot_network(G, communities, node_comm)
    enrichment(communities)

    # Step 8: summary for the report
    top5 = cent.head(5).index.tolist()
    bridge = cent.sort_values("betweenness", ascending=False).index[0]
    new_genes = [g for g in cent.head(10).index if g not in SEED_GENES]
    print("\n===== SUMMARY =====")
    print(f"The network has {G.number_of_nodes()} genes and {G.number_of_edges()} interactions.")
    print(f"Top 5 hub genes: {', '.join(top5)}.")
    print(f"Main bridge (highest betweenness): {bridge}.")
    print(f"Top-10 genes NOT in our start list: {', '.join(new_genes) or 'none'}.")
    print(f"Louvain found {len(communities)} communities (modularity = {modularity:.2f}).")
    print(f"\nAll tables and figures saved in '{RESULTS}/'")


if __name__ == "__main__":
    main()
