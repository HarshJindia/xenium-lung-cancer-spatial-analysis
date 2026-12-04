from pathlib import Path
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path("results/13_Cell_Annotation")
OUT.mkdir(exist_ok=True)

adata = sc.read_h5ad(
    "results/06_Benchmark/C_Norm100_Scaled.h5ad"
)

labels = pd.read_csv(
    "results/12_Resolution_Benchmark/C_Norm100_Scaled_res0.3.csv.gz",
    index_col=0,
    dtype=str
)["cluster"].reindex(adata.obs_names)

assert labels.notna().all()

clusters = sorted(labels.unique(), key=int)

adata.obs["final_cluster"] = pd.Categorical(
    labels,
    categories=clusters
)

X = adata.X.tocsr()

genes = adata.var_names.to_numpy()
total = np.asarray(X.sum(axis=0)).ravel()

profiles = []
means = []
detected = []

for cluster in clusters:

    print("Processing cluster:", cluster, flush=True)

    sub = X[labels.to_numpy() == cluster]
    n = sub.shape[0]

    sums = np.asarray(sub.sum(axis=0)).ravel()

    mean_in = sums / n
    mean_out = (total - sums) / (adata.n_obs - n)

    pct = np.asarray(
        (sub > 0).mean(axis=0)
    ).ravel() * 100

    table = pd.DataFrame({
        "Cluster": cluster,
        "Gene": genes,
        "Mean_expression": mean_in,
        "Percent_expressing": pct,
        "Expression_difference": mean_in - mean_out
    })

    profiles.append(table)
    means.append(mean_in)
    detected.append(pct)

profiles = pd.concat(profiles, ignore_index=True)

top = profiles[
    (profiles["Percent_expressing"] >= 10) &
    (profiles["Expression_difference"] > 0)
].sort_values(
    "Expression_difference",
    ascending=False
).groupby("Cluster").head(20)

top.to_csv(
    OUT / "13_Top20_markers.csv",
    index=False
)

profiles.to_csv(
    OUT / "13_All_marker_profiles.csv.gz",
    index=False,
    compression="gzip"
)

adata.obs["final_cluster"].value_counts().to_csv(
    OUT / "13_Cluster_sizes.csv"
)

means = np.asarray(means)
detected = np.asarray(detected)

# Broad tissue-compartment markers
panels = {
    "Epithelial": ["EPCAM", "KRT8", "KRT19"],
    "Alveolar": ["SFTPC", "SFTPA1", "AGER", "AQP5"],
    "Endothelial": ["PECAM1", "VWF", "CLDN5"],
    "Fibroblast": ["COL1A1", "DCN", "LUM"],
    "Smooth muscle": ["ACTA2", "TAGLN", "MYH11"],
    "Leukocyte": ["PTPRC"],
    "T cell": ["CD3D", "TRAC"],
    "B cell": ["MS4A1", "CD79A"],
    "Myeloid": ["LST1", "CD68"]
}

selected = [
    g for panel in panels.values()
    for g in panel
    if g in adata.var_names
]

def dotplot(pdf, selected, title):

    positions = adata.var_names.get_indexer(selected)

    m = means[:, positions]
    d = detected[:, positions]

    xx, yy = np.meshgrid(
        np.arange(len(selected)),
        np.arange(len(clusters))
    )

    fig, ax = plt.subplots(
        figsize=(max(14, len(selected) * 0.35), 9)
    )

    dots = ax.scatter(
        xx.ravel(), yy.ravel(),
        s=d.ravel() * 2,
        c=m.ravel(),
        cmap="Reds"
    )

    ax.set_xticks(range(len(selected)))
    ax.set_xticklabels(selected, rotation=90)
    ax.set_yticks(range(len(clusters)))
    ax.set_yticklabels(clusters)
    ax.invert_yaxis()

    ax.set_ylabel("Cluster")
    ax.set_title(title)

    fig.colorbar(
        dots, ax=ax,
        label="Mean log-normalized expression"
    )

    for p in [25, 50, 100]:
        ax.scatter([], [], s=p * 2, color="gray",
                   label=f"{p}%")

    ax.legend(
        title="Cells expressing",
        bbox_to_anchor=(1.15, 1),
        loc="upper left"
    )

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

with PdfPages(OUT / "13_Annotation_overview.pdf") as pdf:

    # UMAP
    sc.settings.set_figure_params(
        vector_friendly=True
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    sc.pl.umap(
        adata,
        color="final_cluster",
        legend_loc="on data",
        size=2,
        title="Selected 17-cluster solution",
        show=False,
        ax=ax
    )

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Spatial map
    fig, ax = plt.subplots(figsize=(13, 9))

    xy = adata.obsm["spatial"]
    codes = adata.obs["final_cluster"].cat.codes
    palette = np.asarray(adata.uns["final_cluster_colors"])

    ax.scatter(
        xy[:, 0], xy[:, 1],
        c=palette[codes],
        s=0.5,
        rasterized=True
    )

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Spatial distribution of 17 clusters")

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

    dotplot(
        pdf, selected,
        "Broad tissue-compartment markers"
    )

    top3 = list(dict.fromkeys(
        top.groupby("Cluster").head(3)["Gene"]
    ))

    dotplot(
        pdf, top3,
        "Top three markers per cluster"
    )

adata.write_h5ad(
    OUT / "13_Selected_clusters.h5ad",
    compression="gzip"
)

print("\n===== COMPLETED =====", flush=True)
