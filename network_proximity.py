"""
Section 3 – Network Medicine (part 2): module, separation and drug proximity
Complex Data in Health (UPM)

Uses the FULL human interactome from STRING (all human protein interactions,
score >= 0.7) to answer three questions:

  3.1 Disease module   – Do breast cancer genes form a connected group in the
                         interactome, more than random genes would?
  3.2 Disease separation – Is breast cancer close to (overlapping with) other
                         diseases? We compare it with ovarian cancer (expected
                         close) and Alzheimer's disease (expected far).
  3.3 Disease–drug proximity – Are the targets of breast cancer drugs close to
                         the breast cancer module? (Alzheimer's drug as control.)

Methods follow Menche et al., Science 2015 (module + separation) and
Guney et al., Nat. Commun. 2016 (drug proximity).

Run:   python network_proximity.py
First run downloads ~80 MB from STRING into data/ (only once).
Output: results/part2_*.csv and results/part2_*.png
"""

import random
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import requests

# ---------------- Settings ----------------
DATA = Path("data")
RESULTS = Path("results")
MIN_SCORE = 700          # high confidence
N_RANDOM = 1000          # number of random repeats for the z-scores
SEED = 42

LINKS_URL = "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
INFO_URL = "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz"

# Disease gene sets (well-established genes for each disease)
DISEASES = {
    "Breast cancer": [
        "BRCA1", "BRCA2", "PALB2", "CHEK2", "ATM", "TP53", "PTEN", "CDH1", "STK11",
        "BARD1", "RAD51C", "RAD51D", "PIK3CA", "AKT1", "ERBB2", "ESR1", "PGR",
        "GATA3", "MAP3K1", "CCND1", "MYC", "FOXA1", "KMT2C", "RB1", "NF1",
    ],
    "Ovarian cancer": [
        "BRCA1", "BRCA2", "RAD51C", "RAD51D", "BRIP1", "PALB2", "MLH1", "MSH2",
        "MSH6", "PMS2", "TP53", "ARID1A", "PIK3CA", "KRAS", "PTEN", "CTNNB1",
        "PPP2R1A", "BRAF",
    ],
    "Alzheimer's disease": [
        "APP", "PSEN1", "PSEN2", "APOE", "TREM2", "SORL1", "ABCA7", "BIN1", "CLU",
        "PICALM", "CR1", "CD33", "ADAM10", "MS4A6A",
    ],
}
MAIN_DISEASE = "Breast cancer"

# Drugs and their protein targets (approved drugs)
DRUGS = {
    "Tamoxifen": ["ESR1", "ESR2"],
    "Letrozole": ["CYP19A1"],
    "Trastuzumab": ["ERBB2"],
    "Lapatinib": ["EGFR", "ERBB2"],
    "Palbociclib": ["CDK4", "CDK6"],
    "Alpelisib": ["PIK3CA"],
    "Olaparib": ["PARP1", "PARP2"],
    "Donepezil (control)": ["ACHE"],   # Alzheimer's drug, expected NOT close
}


# ---------------- Load the interactome ----------------
def download(url, path):
    if path.exists():
        return
    print(f"Downloading {path.name} (only the first time)...")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def load_interactome():
    DATA.mkdir(exist_ok=True)
    links_file = DATA / "9606.protein.links.v12.0.txt.gz"
    info_file = DATA / "9606.protein.info.v12.0.txt.gz"
    download(LINKS_URL, links_file)
    download(INFO_URL, info_file)

    info = pd.read_csv(info_file, sep="\t", usecols=[0, 1])
    info.columns = ["id", "name"]
    id2name = dict(zip(info.id, info.name))

    print("Reading interactions (takes ~30 s)...")
    parts = []
    for chunk in pd.read_csv(links_file, sep=" ", chunksize=2_000_000):
        parts.append(chunk[chunk.combined_score >= MIN_SCORE][["protein1", "protein2"]])
    links = pd.concat(parts)
    links["a"] = links.protein1.map(id2name)
    links["b"] = links.protein2.map(id2name)

    G = nx.from_pandas_edgelist(links.dropna(), "a", "b")
    G.remove_edges_from(nx.selfloop_edges(G))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    print(f"Interactome: {G.number_of_nodes()} proteins, {G.number_of_edges()} interactions\n")
    return G


# ---------------- Helpers ----------------
_bfs_cache = {}


def distances_from(G, gene):
    """Shortest-path distance from one gene to every other gene."""
    if gene not in _bfs_cache:
        _bfs_cache[gene] = nx.single_source_shortest_path_length(G, gene)
    return _bfs_cache[gene]


def lcc_size(G, genes):
    sub = G.subgraph(genes)
    return max((len(c) for c in nx.connected_components(sub)), default=0)


def zscore(observed, random_values):
    mu, sd = statistics.mean(random_values), statistics.stdev(random_values)
    return (observed - mu) / sd if sd > 0 else 0.0, mu, sd


# ---------------- 3.1 Disease module ----------------
def module_analysis(G, genes_by_disease):
    rng = random.Random(SEED)
    nodes = list(G.nodes())
    rows, random_main = [], None
    for disease, genes in genes_by_disease.items():
        obs = lcc_size(G, genes)
        rand = [lcc_size(G, rng.sample(nodes, len(genes))) for _ in range(N_RANDOM)]
        z, mu, sd = zscore(obs, rand)
        p = (sum(r >= obs for r in rand) + 1) / (N_RANDOM + 1)
        rows.append({"disease": disease, "genes_in_interactome": len(genes),
                     "module_size_LCC": obs, "random_LCC_mean": round(mu, 2),
                     "z_score": round(z, 2), "p_value": round(p, 4)})
        if disease == MAIN_DISEASE:
            random_main = (obs, rand)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "part2_module.csv", index=False)
    print("3.1 DISEASE MODULE (largest connected component)")
    print(table.to_string(index=False), "\n")

    obs, rand = random_main
    plt.figure(figsize=(7, 4))
    plt.hist(rand, bins=range(0, max(max(rand), obs) + 2), color="#9ecae1", edgecolor="white",
             label=f"{N_RANDOM} random gene sets")
    plt.axvline(obs, color="#c0392b", linewidth=2.5, label=f"Breast cancer genes (LCC = {obs})")
    plt.xlabel("Size of largest connected component (LCC)")
    plt.ylabel("Count")
    plt.title("Breast cancer genes form a significant disease module")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "part2_module_lcc.png", dpi=200)
    plt.close()
    return table


# ---------------- 3.2 Disease separation ----------------
def mean_min_distance(G, source_genes, target_genes, exclude_self):
    """For each source gene: distance to the closest target gene. Returns the list."""
    mins = []
    for s in source_genes:
        d = distances_from(G, s)
        candidates = [d[t] for t in target_genes if t in d and not (exclude_self and t == s)]
        if candidates:
            mins.append(min(candidates))
    return mins


def separation(G, A, B):
    d_AA = statistics.mean(mean_min_distance(G, A, A, exclude_self=True))
    d_BB = statistics.mean(mean_min_distance(G, B, B, exclude_self=True))
    d_AB = statistics.mean(mean_min_distance(G, A, B, False) + mean_min_distance(G, B, A, False))
    return d_AA, d_BB, d_AB, d_AB - (d_AA + d_BB) / 2


def separation_analysis(G, genes_by_disease):
    A = genes_by_disease[MAIN_DISEASE]
    rows = []
    for other, B in genes_by_disease.items():
        if other == MAIN_DISEASE:
            continue
        d_AA, d_BB, d_AB, s = separation(G, A, B)
        rows.append({"disease_A": MAIN_DISEASE, "disease_B": other,
                     "shared_genes": len(set(A) & set(B)),
                     "d_AA": round(d_AA, 3), "d_BB": round(d_BB, 3), "d_AB": round(d_AB, 3),
                     "separation_sAB": round(s, 3),
                     "interpretation": "overlapping (s < 0)" if s < 0 else "separated (s >= 0)"})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "part2_separation.csv", index=False)
    print("3.2 DISEASE SEPARATION  (s < 0 = modules overlap, s > 0 = modules are apart)")
    print(table.to_string(index=False), "\n")
    return table


# ---------------- 3.3 Disease–drug proximity ----------------
def degree_bins(G, min_bin_size=100):
    """Group genes with similar degree, so random targets keep a similar degree."""
    by_degree = sorted(G.nodes(), key=G.degree)
    groups = [by_degree[i:i + min_bin_size] for i in range(0, len(by_degree), min_bin_size)]
    if len(groups) > 1 and len(groups[-1]) < min_bin_size:   # merge a small last group
        groups[-2].extend(groups.pop())
    return {n: g for g in groups for n in g}


def proximity_analysis(G, disease_genes):
    rng = random.Random(SEED)
    dist_to_disease = nx.multi_source_dijkstra_path_length(G, set(disease_genes))
    bins = degree_bins(G)
    rows = []
    for drug, targets in DRUGS.items():
        targets = [t for t in targets if t in G]
        if not targets:
            print(f"  {drug}: targets not in interactome, skipped")
            continue
        d_c = statistics.mean(dist_to_disease[t] for t in targets)
        rand = [statistics.mean(dist_to_disease[rng.choice(bins[t])] for t in targets)
                for _ in range(N_RANDOM)]
        z, mu, _ = zscore(d_c, rand)
        rows.append({"drug": drug, "targets": ", ".join(targets),
                     "closest_distance_dc": round(d_c, 2), "random_mean": round(mu, 2),
                     "z_score": round(z, 2),
                     "proximal (z < -0.15)": "yes" if z < -0.15 else "no"})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "part2_drug_proximity.csv", index=False)
    print("3.3 DRUG PROXIMITY to the breast cancer module  (negative z = closer than random)")
    print(table.to_string(index=False), "\n")

    plt.figure(figsize=(8, 4.5))
    colors = ["#c0392b" if z < -0.15 else "#7f8c8d" for z in table.z_score]
    plt.barh(table.drug, table.z_score, color=colors)
    plt.axvline(-0.15, color="black", linestyle="--", linewidth=1, label="threshold z = -0.15")
    plt.axvline(0, color="grey", linewidth=0.8)
    plt.gca().invert_yaxis()
    plt.xlabel("Proximity z-score (negative = closer than random)")
    plt.title("Drug target proximity to the breast cancer module")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "part2_drug_proximity.png", dpi=200)
    plt.close()
    return table


# ---------------- Main ----------------
def main():
    RESULTS.mkdir(exist_ok=True)
    G = load_interactome()

    genes_by_disease = {}
    for disease, genes in DISEASES.items():
        found = [g for g in genes if g in G]
        missing = sorted(set(genes) - set(found))
        genes_by_disease[disease] = found
        print(f"{disease}: {len(found)}/{len(genes)} genes in interactome"
              + (f" (missing: {', '.join(missing)})" if missing else ""))
    print()

    module_analysis(G, genes_by_disease)
    separation_analysis(G, genes_by_disease)
    proximity_analysis(G, genes_by_disease[MAIN_DISEASE])
    print(f"Done. Tables and figures saved in '{RESULTS}/' (files start with part2_).")


if __name__ == "__main__":
    main()
