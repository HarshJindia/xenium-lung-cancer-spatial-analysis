from pathlib import Path
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = Path("results")
adata = sc.read_h5ad(
    results / "01_Xenium_raw_spatial.h5ad"
)

before = adata.n_obs

keep = (
    (adata.obs["total_counts"] >= 50) &
    (adata.obs["n_genes_by_counts"] >= 30) &
    (adata.obs["cell_area"] >= 10)
)

adata.obs["pass_qc"] = keep

filtered = adata[keep].copy()

after = filtered.n_obs

summary = pd.DataFrame({
    "Metric": [
        "Original cells",
        "Retained cells",
        "Removed cells",
        "Retention percentage"
    ],
    "Value": [
        before,
        after,
        before - after,
        round(after / before * 100, 2)
    ]
})

print(summary.to_string(index=False))
summary.to_csv(results / "02_QC_filtering_summary.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, column, cutoff, title in [
    (axes[0, 0], "total_counts", 50, "Transcripts per cell"),
    (axes[0, 1], "n_genes_by_counts", 30, "Detected genes per cell"),
    (axes[1, 0], "cell_area", 10, "Cell area")
]:
    ax.hist(
        np.log10(adata.obs[column] + 1),
        bins=80,
        color="#3976A8"
    )
    ax.axvline(
        np.log10(cutoff + 1),
        color="red",
        linestyle="--"
    )
    ax.set_title(title)
    ax.set_xlabel("log10(value + 1)")
    ax.set_ylabel("Cells")

xy = adata.obsm["spatial"]

axes[1, 1].scatter(
    xy[:, 0], xy[:, 1],
    c=np.where(keep, "#3976A8", "#D1495B"),
    s=0.4,
    rasterized=True
)

axes[1, 1].set_title("Spatial distribution of QC")
axes[1, 1].set_aspect("equal")
axes[1, 1].invert_yaxis()

plt.tight_layout()
plt.savefig(results / "02_QC_overview.pdf", dpi=300)
plt.close()

filtered.write_h5ad(
    results / "02_Xenium_QC_filtered.h5ad",
    compression="gzip"
)

print("\n===== COMPLETED =====", flush=True)
