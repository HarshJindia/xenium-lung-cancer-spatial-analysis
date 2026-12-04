"""Build a spatial AnnData object and perform the initial Xenium QC.

Consolidated from the data-ingestion and filtering steps used in the
portfolio analysis. Input files are public 10x Xenium output files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc


def run(data_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    adata = sc.read_10x_h5(
        data_dir / "cell_feature_matrix.h5",
        gex_only=True,
    )
    adata.var_names_make_unique()

    cells = pd.read_csv(data_dir / "cells.csv.gz").set_index("cell_id")
    if not cells.index.is_unique or not adata.obs_names.is_unique:
        raise ValueError("Cell identifiers must be unique.")
    if set(adata.obs_names) != set(cells.index):
        raise ValueError("Expression matrix and cell metadata do not match.")

    adata.obs = cells.loc[adata.obs_names].copy()
    adata.obsm["spatial"] = adata.obs[
        ["x_centroid", "y_centroid"]
    ].to_numpy()

    # Keep the instrument-reported count separate from gene-expression QC.
    if "total_counts" in adata.obs:
        adata.obs["instrument_total_counts"] = adata.obs["total_counts"].copy()

    sc.pp.calculate_qc_metrics(
        adata, percent_top=None, log1p=False, inplace=True
    )

    metrics = ["total_counts", "n_genes_by_counts", "cell_area", "nucleus_area"]
    adata.obs[metrics].describe(
        percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    ).to_csv(output_dir / "01_QC_summary.csv")

    # Initial thresholds used in the reported analysis.
    keep = (
        (adata.obs["total_counts"] >= 50)
        & (adata.obs["n_genes_by_counts"] >= 30)
        & (adata.obs["cell_area"] >= 10)
    )
    adata.obs["pass_qc"] = keep
    n_before = adata.n_obs
    n_after = int(keep.sum())
    summary = pd.DataFrame(
        {
            "metric": [
                "original_cells",
                "retained_cells",
                "removed_cells",
                "retention_percent",
            ],
            "value": [
                n_before,
                n_after,
                n_before - n_after,
                100 * n_after / n_before,
            ],
        }
    )
    summary.to_csv(output_dir / "02_QC_filtering_summary.csv", index=False)
    print(summary.to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    specifications = [
        (axes[0, 0], "total_counts", 50, "Gene-expression counts"),
        (axes[0, 1], "n_genes_by_counts", 30, "Detected genes per cell"),
        (axes[1, 0], "cell_area", 10, "Cell area"),
    ]
    for ax, field, cutoff, title in specifications:
        ax.hist(np.log10(adata.obs[field] + 1), bins=80, color="#3976A8")
        ax.axvline(np.log10(cutoff + 1), color="#D1495B", linestyle="--")
        ax.set(title=title, xlabel="log10(value + 1)", ylabel="Cells")

    xy = adata.obsm["spatial"]
    axes[1, 1].scatter(
        xy[:, 0], xy[:, 1],
        c=np.where(keep, "#3976A8", "#D1495B"),
        s=0.4, rasterized=True,
    )
    axes[1, 1].set(
        title="Spatial distribution of initial QC",
        xlabel="X (µm)", ylabel="Y (µm)",
    )
    axes[1, 1].set_aspect("equal")
    axes[1, 1].invert_yaxis()

    fig.tight_layout()
    fig.savefig(output_dir / "02_QC_overview.pdf", dpi=200)
    plt.close(fig)

    adata.write_h5ad(
        output_dir / "01_Xenium_raw_spatial.h5ad", compression="gzip"
    )
    adata[keep].copy().write_h5ad(
        output_dir / "02_Xenium_QC_filtered.h5ad", compression="gzip"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
