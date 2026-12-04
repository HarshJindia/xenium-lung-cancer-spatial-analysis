from pathlib import Path
import zipfile
import tarfile
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

OUT = Path("results/11_AllMethod_Validation")
OUT.mkdir(parents=True, exist_ok=True)

print("Reading original 10x clustering", flush=True)

archive = Path("data/Xenium_Lung_Cancer.zip")
analysis_tar = Path("data/analysis.tar.gz")

if not analysis_tar.exists():
    with zipfile.ZipFile(archive) as z:
        z.extract("analysis.tar.gz", "data")

with tarfile.open(analysis_tar, "r:gz") as tar:

    candidates = [
        m for m in tar.getmembers()
        if m.isfile()
        and m.name.endswith("/clusters.csv")
        and "graphclust" in m.name.lower()
    ]

    print("Candidate files:",
          [m.name for m in candidates])

    if len(candidates) != 1:
        raise RuntimeError("Graph clustering file is ambiguous")

    native = pd.read_csv(
        tar.extractfile(candidates[0]),
        dtype=str
    )

native.columns = native.columns.str.strip().str.lower()

id_column = next(
    c for c in ["barcode", "cell_id", "cell"]
    if c in native.columns
)

native = native.set_index(id_column)["cluster"]

assert native.index.is_unique

# Combine existing clustering results
labels = pd.read_csv(
    "results/06_Benchmark/06_Cell_cluster_assignments.csv.gz",
    index_col=0,
    dtype=str
)

deep = pd.read_csv(
    "results/09_DeepLearning/10_Embedding_cluster_assignments.csv.gz",
    index_col=0,
    dtype=str
)

deep = deep.rename(columns={
    "pca": "D_PCA",
    "autoencoder": "E_Autoencoder"
})

assert labels.index.is_unique
assert deep.index.is_unique

labels = labels.join(deep)
labels["10x_Original"] = native.reindex(labels.index)

print("Total cells:", len(labels))
print("Complete matched cells:", labels.dropna().shape[0])

labels = labels.dropna()

assert len(labels) > 230000, "Unexpectedly low matching rate"

labels.to_csv(
    OUT / "11_All_cluster_assignments.csv.gz"
)

methods = labels.columns.tolist()

# Pairwise ARI and NMI
ari = pd.DataFrame(
    index=methods,
    columns=methods,
    dtype=float
)

nmi = ari.copy()

for a in methods:
    for b in methods:

        ari.loc[a, b] = adjusted_rand_score(
            labels[a], labels[b]
        )

        nmi.loc[a, b] = normalized_mutual_info_score(
            labels[a], labels[b]
        )

ari.to_csv(OUT / "11_Pairwise_ARI.csv")
nmi.to_csv(OUT / "11_Pairwise_NMI.csv")

summary = pd.DataFrame({
    "Method": methods,
    "Clusters": [
        labels[m].nunique()
        for m in methods
    ],
    "ARI_vs_10x": ari["10x_Original"].values,
    "NMI_vs_10x": nmi["10x_Original"].values
})

summary.to_csv(
    OUT / "11_Validation_metrics.csv",
    index=False
)

# Generate figures
with PdfPages(OUT / "11_Validation_overview.pdf") as pdf:

    fig, axes = plt.subplots(1, 2, figsize=(17, 8))

    for ax, matrix, title in [
        (axes[0], ari, "Adjusted Rand Index"),
        (axes[1], nmi, "Normalized Mutual Information")
    ]:

        im = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        ax.set_xticks(range(len(methods)))
        ax.set_yticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=90)
        ax.set_yticklabels(methods)
        ax.set_title(title)

        for i in range(len(methods)):
            for j in range(len(methods)):
                ax.text(
                    j, i,
                    f"{matrix.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white"
                    if matrix.iloc[i, j] > 0.7
                    else "black"
                )

        fig.colorbar(im, ax=ax, shrink=0.65)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    for method in methods:

        if method == "10x_Original":
            continue

        table = pd.crosstab(
            labels[method],
            labels["10x_Original"],
            normalize="index"
        ) * 100

        table.to_csv(
            OUT / f"11_Correspondence_{method}.csv"
        )

        fig, ax = plt.subplots(figsize=(12, 9))

        im = ax.imshow(
            table,
            cmap="Blues",
            aspect="auto",
            vmin=0,
            vmax=100
        )

        ax.set_xticks(range(table.shape[1]))
        ax.set_xticklabels(table.columns, rotation=90)

        ax.set_yticks(range(table.shape[0]))
        ax.set_yticklabels(table.index)

        ax.set_xlabel("10x cluster")
        ax.set_ylabel(method)

        ax.set_title(
            f"{method} vs. 10x | "
            f"ARI = {ari.loc[method, '10x_Original']:.3f}"
        )

        fig.colorbar(
            im, ax=ax, label="Percentage of cells"
        )

        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

print("\n===== VALIDATION RESULTS =====")
print(summary.to_string(index=False))

print("\n===== COMPLETED =====", flush=True)
