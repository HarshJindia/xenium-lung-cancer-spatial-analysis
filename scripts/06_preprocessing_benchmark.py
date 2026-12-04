from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

from matplotlib.backends.backend_pdf import PdfPages

OUT = Path("results/06_Benchmark")
OUT.mkdir(parents=True, exist_ok=True)

sc.settings.n_jobs = 8

print("Loading baseline", flush=True)

base = sc.read_h5ad(
    "results/03_Xenium_clustered.h5ad"
)

counts = base.layers["counts"]

baseline_labels = base.obs["leiden"].astype(str)

labels = pd.DataFrame(index=base.obs_names)
labels["A_Original"] = baseline_labels

methods = [
    ("B_Norm100", False),
    ("C_Norm100_Scaled", True)
]

summary = [{
    "Method": "A_Original",
    "Clusters": baseline_labels.nunique(),
    "ARI_vs_baseline": 1.0,
    "NMI_vs_baseline": 1.0
}]

with PdfPages(OUT / "06_Preprocessing_comparison.pdf") as pdf:

    fig, ax = plt.subplots(figsize=(12, 10))

    sc.pl.umap(
        base,
        color="leiden",
        legend_loc="on data",
        title="A: Original workflow",
        size=2,
        show=False,
        ax=ax
    )

    pdf.savefig(fig, bbox_inches="tight", dpi=300)
    plt.close(fig)

    for name, scale in methods:

        print("\nRunning:", name, flush=True)

        adata = sc.AnnData(
            X=counts.copy(),
            obs=base.obs.copy(),
            var=base.var.copy()
        )

        adata.obsm["spatial"] = (
            base.obsm["spatial"].copy()
        )

        print("Normalizing", flush=True)

        sc.pp.normalize_total(
            adata,
            target_sum=100
        )

        sc.pp.log1p(adata)

        if scale:
            print("Scaling", flush=True)

            lognorm = adata.X.copy()

            sc.pp.scale(
                adata,
                zero_center=False
            )

        print("PCA", flush=True)

        sc.pp.pca(
            adata,
            n_comps=50,
            zero_center=True,
            svd_solver="arpack",
            random_state=42
        )

        if scale:
            adata.X = lognorm

        print("Neighbors and UMAP", flush=True)

        sc.pp.neighbors(
            adata,
            n_neighbors=15,
            n_pcs=30,
            random_state=42
        )

        sc.tl.umap(
            adata,
            random_state=42
        )

        sc.tl.leiden(
            adata,
            resolution=0.6,
            random_state=42,
            n_iterations=2
        )

        new_labels = adata.obs["leiden"].astype(str)

        ari = adjusted_rand_score(
            baseline_labels,
            new_labels
        )

        nmi = normalized_mutual_info_score(
            baseline_labels,
            new_labels
        )

        labels[name] = new_labels

        summary.append({
            "Method": name,
            "Clusters": new_labels.nunique(),
            "ARI_vs_baseline": ari,
            "NMI_vs_baseline": nmi
        })

        print(
            f"Clusters: {new_labels.nunique()}, "
            f"ARI: {ari:.4f}, NMI: {nmi:.4f}",
            flush=True
        )

        adata.layers["counts"] = counts.copy()

        adata.write_h5ad(
            OUT / f"{name}.h5ad",
            compression="gzip"
        )

        fig, ax = plt.subplots(figsize=(12, 10))

        sc.pl.umap(
            adata,
            color="leiden",
            legend_loc="on data",
            title=f"{name} | ARI = {ari:.3f}",
            size=2,
            show=False,
            ax=ax
        )

        pdf.savefig(fig, bbox_inches="tight", dpi=300)
        plt.close(fig)

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "06_Benchmark_metrics.csv",
    index=False
)

labels.to_csv(
    OUT / "06_Cell_cluster_assignments.csv.gz",
    compression="gzip"
)

print("\n===== BENCHMARK RESULTS =====")
print(summary.to_string(index=False))

print("\n===== COMPLETED =====", flush=True)
