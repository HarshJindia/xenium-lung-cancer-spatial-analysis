from pathlib import Path
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path("results")
sc.settings.n_jobs = 8

print("STEP 1: Loading QC-filtered data", flush=True)
adata = sc.read_h5ad(
    OUT / "02_Xenium_QC_filtered.h5ad"
)

print(adata, flush=True)

print("STEP 2: Gene filtering and normalization", flush=True)
sc.pp.filter_genes(adata, min_cells=20)
adata.layers["counts"] = adata.X.copy()

sc.pp.normalize_total(adata, target_sum=10000)
sc.pp.log1p(adata)

print("STEP 3: PCA", flush=True)
sc.pp.pca(
    adata,
    n_comps=50,
    svd_solver="arpack",
    random_state=42
)

print("STEP 4: Nearest neighbors", flush=True)
sc.pp.neighbors(
    adata,
    n_neighbors=15,
    n_pcs=30,
    random_state=42
)

print("STEP 5: UMAP", flush=True)
sc.tl.umap(
    adata,
    random_state=42
)

print("STEP 6: Leiden clustering", flush=True)
sc.tl.leiden(
    adata,
    resolution=0.6,
    random_state=42,
    n_iterations=2
)

sizes = adata.obs["leiden"].value_counts()

print("\n===== CLUSTER SIZES =====")
print(sizes.to_string())

sizes.rename("Cells").to_csv(
    OUT / "03_Cluster_sizes.csv"
)

print("STEP 7: Saving AnnData", flush=True)

adata.write_h5ad(
    OUT / "03_Xenium_clustered.h5ad",
    compression="gzip"
)

print("STEP 8: Generating figures", flush=True)

with PdfPages(OUT / "03_Clustering_overview.pdf") as pdf:

    # PCA
    fig, ax = plt.subplots(figsize=(9, 5))
    variance = adata.uns["pca"]["variance_ratio"] * 100

    ax.plot(
        np.arange(1, len(variance) + 1),
        variance,
        marker="o",
        markersize=3
    )

    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA variance explained")

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # UMAP
    fig, ax = plt.subplots(figsize=(12, 10))

    sc.pl.umap(
        adata,
        color="leiden",
        size=2,
        legend_loc="on data",
        legend_fontsize=9,
        title="Xenium lung cancer — Leiden clusters",
        show=False,
        ax=ax
    )

    pdf.savefig(fig, bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Spatial cluster distribution
    fig, ax = plt.subplots(figsize=(13, 10))

    xy = adata.obsm["spatial"]
    codes = adata.obs["leiden"].cat.codes.to_numpy()
    palette = np.asarray(adata.uns["leiden_colors"])

    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=palette[codes],
        s=0.5,
        rasterized=True
    )

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Spatial distribution of Leiden clusters")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")

    pdf.savefig(fig, bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Cluster sizes
    fig, ax = plt.subplots(figsize=(11, 6))

    sizes.plot.bar(ax=ax, color="#3976A8")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of cells")
    ax.set_title("Cell count by cluster")

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

print("\n===== COMPLETED =====", flush=True)
print(adata, flush=True)
