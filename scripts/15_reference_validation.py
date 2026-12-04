from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import sparse
from scipy.stats import spearmanr

OUT = Path("results/15_Reference_Validation")
OUT.mkdir(exist_ok=True)

print("Loading reference and Xenium data", flush=True)

ref = sc.read_h5ad(
    "data/reference/Travaglini_Lung_Atlas_10x.h5ad"
)

query = sc.read_h5ad(
    "results/14_Annotated/14_Xenium_annotated.h5ad"
)

# Broad reference annotations
def compartment(label):

    label = str(label).lower()

    if "endothelial" in label:
        return "Endothelial"

    if any(x in label for x in [
        "fibroblast", "pericyte",
        "smooth muscle", "mesothelial"
    ]):
        return "Stromal"

    if any(x in label for x in [
        "epithelial", "alveolar type",
        "club cell", "basal cell", "ciliated",
        "goblet", "serous", "mucus secreting",
        "ionocyte", "neuroendocrine"
    ]):
        return "Epithelial"

    if any(x in label for x in [
        "macrophage", "monocyte", "dendritic",
        "lymphocyte", "t cell", "b cell",
        "plasma cell", "natural killer",
        "leukocyte", "mast cell"
    ]):
        return "Immune"

    return "Other"

ref.obs["broad_type"] = ref.obs[
    "cell_type"
].map(compartment)

# Retain lung-associated reference tissue
lung = ref.obs["tissue"].astype(str).str.contains(
    r"lung|bronch|trachea",
    case=False,
    regex=True
)

assert lung.any(), "No lung-associated tissue labels found"

print("\nReference compartments:")
print(ref.obs.loc[lung, "broad_type"].value_counts())

# Match genes by unique symbols
raw = ref.raw

symbols = pd.Index(
    raw.var["feature_name"].astype(str)
)

unique = ~symbols.duplicated(keep=False)

ref_lookup = pd.Series(
    np.arange(len(symbols))[unique],
    index=symbols[unique]
)

shared = query.var_names.intersection(
    ref_lookup.index
)

print("Shared genes:", len(shared), flush=True)

assert len(shared) >= 100

ref_idx = ref_lookup.loc[shared].to_numpy()
query_idx = query.var_names.get_indexer(shared)

# Matched normalization using only shared genes
def normalize_matrix(X):

    X = sparse.csr_matrix(X, dtype=np.float32)

    totals = np.asarray(
        X.sum(axis=1)
    ).ravel()

    factors = np.divide(
        100.0,
        totals,
        out=np.zeros_like(totals),
        where=totals > 0
    )

    X = sparse.diags(factors) @ X
    X = X.tocsr()
    X.data = np.log1p(X.data)

    return X, totals > 0

R, valid_ref = normalize_matrix(
    raw.X[:, ref_idx]
)

Q, valid_query = normalize_matrix(
    query.layers["counts"][:, query_idx]
)

# Donor-balanced reference profiles
reference_profiles = {}

for celltype in [
    "Epithelial", "Endothelial",
    "Stromal", "Immune"
]:

    donor_profiles = []

    for donor in ref.obs["donor_id"].unique():

        mask = (
            lung.to_numpy() &
            valid_ref &
            (ref.obs["broad_type"] == celltype).to_numpy() &
            (ref.obs["donor_id"] == donor).to_numpy()
        )

        if mask.sum() >= 20:

            donor_profiles.append(
                np.asarray(
                    R[mask].mean(axis=0)
                ).ravel()
            )

    assert donor_profiles, f"No profile for {celltype}"

    reference_profiles[celltype] = np.mean(
        donor_profiles,
        axis=0
    )

    print(celltype, "reference donors:",
          len(donor_profiles))

# Compare reference profiles to Xenium clusters
scores = []
metadata = []

clusters = sorted(
    query.obs["final_cluster"].unique(),
    key=int
)

for cluster in clusters:

    mask = (
        query.obs["final_cluster"] == cluster
    ).to_numpy() & valid_query

    profile = np.asarray(
        Q[mask].mean(axis=0)
    ).ravel()

    row = {"Cluster": cluster}

    for celltype, reference in reference_profiles.items():

        row[celltype] = spearmanr(
            profile,
            reference
        )[0]

    scores.append(row)

    provisional = query.obs.loc[
        mask, "cell_type_provisional"
    ].iloc[0]

    metadata.append({
        "Cluster": cluster,
        "Provisional_annotation": provisional,
        "Reference_best_match": max(
            reference_profiles,
            key=lambda c: row[c]
        ),
        "Cells_compared": mask.sum()
    })

scores = pd.DataFrame(scores).set_index("Cluster")
metadata = pd.DataFrame(metadata)

scores.to_csv(
    OUT / "15_Reference_similarity.csv"
)

metadata.to_csv(
    OUT / "15_Reference_comparison.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 10))

im = ax.imshow(
    scores,
    cmap="YlGnBu",
    aspect="auto"
)

ax.set_xticks(range(scores.shape[1]))
ax.set_xticklabels(scores.columns, rotation=45)

ax.set_yticks(range(scores.shape[0]))
ax.set_yticklabels(scores.index)

ax.set_ylabel("Xenium cluster")
ax.set_title("Independent lung atlas comparison")

for i in range(scores.shape[0]):
    for j in range(scores.shape[1]):
        ax.text(
            j, i,
            f"{scores.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

fig.colorbar(im, ax=ax, label="Spearman correlation")

plt.savefig(
    OUT / "15_Reference_similarity.pdf",
    bbox_inches="tight"
)

print("\n===== REFERENCE COMPARISON =====")
print(metadata.to_string(index=False))

print("\n===== COMPLETED =====", flush=True)
