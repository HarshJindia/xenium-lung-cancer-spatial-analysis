import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Load original metadata
print("Loading Xenium metadata", flush=True)

cells = pd.read_csv("data/cells.csv.gz")

adata = sc.read_h5ad(
    "results/03_Xenium_clustered.h5ad",
    backed="r"
)

clusters = adata.obs[["leiden"]].copy()
clusters["cell_id"] = clusters.index

adata.file.close()

cells = cells.merge(
    clusters.reset_index(drop=True),
    on="cell_id",
    how="left",
    validate="one_to_one"
)

cells["passed_initial_QC"] = cells["leiden"].notna()

# Calculate technical QC metrics
print("Calculating QC metrics", flush=True)

denominator = cells["total_counts"].replace(0, np.nan)

cells["negative_control_pct"] = 100 * (
    cells["control_probe_counts"] +
    cells["control_codeword_counts"]
) / denominator

cells["unassigned_pct"] = 100 * (
    cells["unassigned_codeword_counts"] / denominator
)

cells["transcript_density"] = (
    cells["transcript_counts"] /
    cells["cell_area"].replace(0, np.nan)
)

cells["nucleus_cell_ratio"] = (
    cells["nucleus_area"] /
    cells["cell_area"].replace(0, np.nan)
)

# Diagnostic flags only; no additional filtering
cells["flag_negative_control"] = (
    cells["negative_control_pct"] > 2.5
)

cells["flag_no_nucleus"] = (
    cells["nucleus_count"] == 0
)

cells["flag_multiple_nuclei"] = (
    cells["nucleus_count"] > 1
)

cells["flag_abnormal_nucleus_ratio"] = (
    cells["nucleus_cell_ratio"] >= 1
)

cells["flag_missing_nucleus_area"] = (
    cells["nucleus_area"].isna()
)

metrics = [
    "transcript_counts",
    "cell_area",
    "nucleus_area",
    "negative_control_pct",
    "unassigned_pct",
    "transcript_density",
    "nucleus_cell_ratio"
]

flags = [
    "flag_negative_control",
    "flag_no_nucleus",
    "flag_multiple_nuclei",
    "flag_abnormal_nucleus_ratio",
    "flag_missing_nucleus_area"
]

# Global summaries
summary = cells[metrics].describe(
    percentiles=[0.01, 0.05, 0.25, 0.5,
                 0.75, 0.95, 0.99]
)

summary.to_csv("results/05_Advanced_QC_summary.csv")

flag_summary = pd.DataFrame({
    "Metric": flags,
    "All_cells": [cells[f].sum() for f in flags],
    "Previously_retained_cells": [
        cells.loc[cells["passed_initial_QC"], f].sum()
        for f in flags
    ]
})

flag_summary.to_csv(
    "results/05_QC_flags.csv",
    index=False
)

print("\n===== QC DISTRIBUTIONS =====")
print(summary.round(3).to_string())

print("\n===== QC FLAGS =====")
print(flag_summary.to_string(index=False))

# Cluster-level technical assessment
retained = cells[cells["passed_initial_QC"]].copy()

grouped = retained.groupby("leiden", observed=True)

cluster_qc = grouped[metrics].median()
cluster_qc["Cells"] = grouped.size()

for f in flags:
    cluster_qc[f + "_pct"] = grouped[f].mean() * 100

cluster_qc.to_csv(
    "results/05_Advanced_QC_by_cluster.csv"
)

cells.to_csv(
    "results/05_Per_cell_QC.csv.gz",
    index=False,
    compression="gzip"
)

# Figures
print("Generating QC figures", flush=True)

with PdfPages("results/05_Advanced_QC_overview.pdf") as pdf:

    # Page 1: Global distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    columns = [
        "transcript_counts",
        "cell_area",
        "nucleus_area",
        "negative_control_pct",
        "transcript_density",
        "nucleus_cell_ratio"
    ]

    for ax, column in zip(axes.flat, columns):
        values = cells[column].dropna()
        values = values[np.isfinite(values)]

        ax.hist(
            np.log1p(values),
            bins=80,
            color="#3976A8"
        )

        ax.set_title(column.replace("_", " ").title())
        ax.set_xlabel("log(1 + value)")
        ax.set_ylabel("Cell count")

    fig.suptitle("Xenium technical QC distributions")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 2: Cluster-level QC
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    for ax, column in zip(axes.flat, columns):
        cluster_qc[column].plot.bar(
            ax=ax,
            color="#3976A8"
        )

        ax.set_title(column.replace("_", " ").title())
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Median")

    fig.suptitle("Technical QC differences across clusters")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 3: Spatial technical QC
    fig, axes = plt.subplots(1, 3, figsize=(19, 7))

    spatial_metrics = [
        "transcript_density",
        "negative_control_pct",
        "nucleus_cell_ratio"
    ]

    for ax, column in zip(axes, spatial_metrics):
        values = cells[column].to_numpy()

        valid = np.isfinite(values)

        upper = np.nanpercentile(
            values[valid], 99
        )

        dots = ax.scatter(
            cells.loc[valid, "x_centroid"],
            cells.loc[valid, "y_centroid"],
            c=values[valid],
            s=0.5,
            cmap="viridis",
            vmin=0,
            vmax=max(upper, 0.00001),
            rasterized=True
        )

        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(column.replace("_", " ").title())

        fig.colorbar(dots, ax=ax, shrink=0.65)

    fig.suptitle("Spatial distribution of technical QC metrics")
    fig.tight_layout()
    pdf.savefig(fig, dpi=300)
    plt.close(fig)

print("\n===== COMPLETED =====", flush=True)
