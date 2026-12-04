from pathlib import Path
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path("results/14_Annotated")
OUT.mkdir(exist_ok=True)

adata = sc.read_h5ad(
    "results/13_Cell_Annotation/13_Selected_clusters.h5ad"
)

mapping = {
    "0": "T cells",
    "1": "Epithelial",
    "2": "Fibroblast-like",
    "3": "Myeloid",
    "4": "Endothelial",
    "5": "Endothelial",
    "6": "Smooth muscle / perivascular",
    "7": "Airway epithelial",
    "8": "Epithelial",
    "9": "B cells",
    "10": "Alveolar type I-like",
    "11": "Plasma cells",
    "12": "Alveolar type II-like",
    "13": "Mast cells",
    "14": "Cycling epithelial",
    "15": "Unresolved",
    "16": "Neuroendocrine-like"
}

adata.obs["cell_type_provisional"] = pd.Categorical(
    adata.obs["final_cluster"].astype(str).map(mapping)
)

assert adata.obs["cell_type_provisional"].notna().all()

sizes = adata.obs["cell_type_provisional"].value_counts()

print(sizes.to_string())

sizes.to_csv(OUT / "14_Cell_type_counts.csv")

pd.DataFrame(
    list(mapping.items()),
    columns=["Cluster", "Provisional_cell_type"]
).to_csv(
    OUT / "14_Annotation_mapping.csv",
    index=False
)

sc.settings.set_figure_params(vector_friendly=True)

with PdfPages(OUT / "14_Annotated_tissue_maps.pdf") as pdf:

    # Annotated UMAP
    fig, ax = plt.subplots(figsize=(13, 10))

    sc.pl.umap(
        adata,
        color="cell_type_provisional",
        size=2,
        legend_loc="right margin",
        show=False,
        title="Provisional lung cell-type annotations",
        ax=ax
    )

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Spatial map with the corresponding UMAP colors
    fig, ax = plt.subplots(figsize=(15, 10))

    xy = adata.obsm["spatial"]

    codes = adata.obs[
        "cell_type_provisional"
    ].cat.codes.to_numpy()

    palette = np.asarray(
        adata.uns["cell_type_provisional_colors"]
    )

    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=palette[codes],
        s=0.5,
        rasterized=True
    )

    for i, label in enumerate(
        adata.obs["cell_type_provisional"].cat.categories
    ):

        ax.scatter(
            [], [],
            c=palette[i],
            label=label,
            s=35
        )

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_title("Spatial cell-type distribution")

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False
    )

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Cell population composition
    fig, ax = plt.subplots(figsize=(10, 8))

    sizes.sort_values().plot.barh(
        ax=ax,
        color="#3976A8"
    )

    ax.set_xlabel("Number of cells")
    ax.set_title("Provisional cell-type composition")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

adata.write_h5ad(
    OUT / "14_Xenium_annotated.h5ad",
    compression="gzip"
)

print("\n===== COMPLETED =====", flush=True)
