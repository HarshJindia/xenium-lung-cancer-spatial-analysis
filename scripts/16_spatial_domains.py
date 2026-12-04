from pathlib import Path
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

OUT = Path("results/16_Spatial_Domains")
OUT.mkdir(exist_ok=True)

adata = sc.read_h5ad(
    "results/14_Annotated/14_Xenium_annotated.h5ad",
    backed="r"
)

cells = adata.obs[
    ["cell_type_provisional"]
].copy()

cells[["x", "y"]] = adata.obsm["spatial"]

adata.file.close()

def compartment(label):

    if label in [
        "Epithelial",
        "Airway epithelial",
        "Alveolar type I-like",
        "Alveolar type II-like",
        "Cycling epithelial",
        "Neuroendocrine-like"
    ]:
        return "Epithelial"

    if label == "Endothelial":
        return "Endothelial"

    if label in [
        "Fibroblast-like",
        "Smooth muscle / perivascular"
    ]:
        return "Stromal"

    return "Other"

cells["Compartment"] = cells[
    "cell_type_provisional"
].map(compartment)

TILE_SIZE = 200

cells["tile_x"] = (
    cells["x"] // TILE_SIZE
).astype(int)

cells["tile_y"] = (
    cells["y"] // TILE_SIZE
).astype(int)

# Spatial tile composition
tiles = pd.crosstab(
    [cells["tile_x"], cells["tile_y"]],
    cells["Compartment"]
)

tiles["Total_cells"] = tiles.sum(axis=1)

tiles = tiles[tiles["Total_cells"] >= 20].copy()

features = [
    "Epithelial", "Endothelial",
    "Stromal", "Other"
]

proportions = tiles[features].div(
    tiles["Total_cells"],
    axis=0
)

# Hellinger transformation of proportions
X = np.sqrt(proportions.to_numpy())

metrics = []
models = {}

for k in range(3, 8):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)

    models[k] = model

    metrics.append({
        "Domains": k,
        "Silhouette": score
    })

metrics = pd.DataFrame(metrics)

best_k = int(
    metrics.loc[
        metrics["Silhouette"].idxmax(),
        "Domains"
    ]
)

tiles["Domain"] = models[best_k].labels_

print("\n===== DOMAIN BENCHMARK =====")
print(metrics.to_string(index=False))
print("Selected number of domains:", best_k)

tiles.to_csv(OUT / "16_Spatial_tile_assignments.csv")
metrics.to_csv(OUT / "16_Domain_metrics.csv", index=False)

composition = tiles.groupby("Domain")[features].sum()

composition = composition.div(
    composition.sum(axis=1),
    axis=0
) * 100

composition.to_csv(
    OUT / "16_Domain_composition.csv"
)

cells = cells.join(
    tiles[["Domain"]],
    on=["tile_x", "tile_y"]
)

cells[["Domain"]].to_csv(
    OUT / "16_Cell_domain_assignments.csv.gz",
    compression="gzip"
)

with PdfPages(OUT / "16_Spatial_domains.pdf") as pdf:

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        metrics["Domains"],
        metrics["Silhouette"],
        marker="o"
    )

    ax.set_xlabel("Number of domains")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Spatial domain model selection")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 9))

    valid = cells["Domain"].notna()

    dots = ax.scatter(
        cells.loc[valid, "x"],
        cells.loc[valid, "y"],
        c=cells.loc[valid, "Domain"],
        cmap=plt.get_cmap("tab10", best_k),
        vmin=-0.5,
        vmax=best_k-0.5,
        s=0.5,
        rasterized=True
    )

    fig.colorbar(
        dots, ax=ax,
        ticks=range(best_k),
        label="Domain"
    )

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_title("Composition-based spatial tissue domains")

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))

    composition.plot.bar(
        stacked=True,
        ax=ax,
        colormap="Set2"
    )

    ax.set_ylabel("Cellular composition (%)")
    ax.set_title("Structural composition of spatial domains")
    ax.legend(bbox_to_anchor=(1.02, 1))

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

print("\n===== DOMAIN COMPOSITION =====")
print(composition.round(2).to_string())
print("\n===== COMPLETED =====", flush=True)
