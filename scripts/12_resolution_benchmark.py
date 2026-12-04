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

OUT = Path("results/12_Resolution_Benchmark")
OUT.mkdir(exist_ok=True)

reference = pd.read_csv(
    "results/11_AllMethod_Validation/11_All_cluster_assignments.csv.gz",
    index_col=0,
    dtype=str
)["10x_Original"]

files = {
    "A_Original":
        "results/03_Xenium_clustered.h5ad",
    "B_Norm100":
        "results/06_Benchmark/B_Norm100.h5ad",
    "C_Norm100_Scaled":
        "results/06_Benchmark/C_Norm100_Scaled.h5ad",
    "D_PCA":
        "results/09_DeepLearning/10_pca_clustered.h5ad",
    "E_Autoencoder":
        "results/09_DeepLearning/10_autoencoder_clustered.h5ad"
}

rows = []

for method, path in files.items():

    print("\n===== METHOD:", method, "=====", flush=True)

    source = sc.read_h5ad(path, backed="r")

    adata = sc.AnnData(
        X=np.zeros((source.n_obs, 1), dtype="float32"),
        obs=source.obs.copy()
    )

    graph = source.obsp["connectivities"].copy()

    source.file.close()

    native = reference.reindex(adata.obs_names)

    assert native.notna().all()

    for resolution in [0.3, 0.6, 0.8, 1.0]:

        print("Resolution:", resolution, flush=True)

        sc.tl.leiden(
            adata,
            adjacency=graph,
            resolution=resolution,
            n_iterations=2,
            random_state=42,
            key_added="seed42"
        )

        sc.tl.leiden(
            adata,
            adjacency=graph,
            resolution=resolution,
            n_iterations=2,
            random_state=123,
            key_added="seed123"
        )

        labels = adata.obs["seed42"].astype(str)

        result = {
            "Method": method,
            "Resolution": resolution,
            "Clusters": labels.nunique(),
            "ARI_vs_10x": adjusted_rand_score(native, labels),
            "NMI_vs_10x": normalized_mutual_info_score(native, labels),
            "Seed_stability": adjusted_rand_score(
                labels,
                adata.obs["seed123"].astype(str)
            )
        }

        rows.append(result)

        print(result, flush=True)

        pd.DataFrame({
            "cluster": labels
        }).to_csv(
            OUT / f"{method}_res{resolution}.csv.gz",
            compression="gzip"
        )

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "12_Resolution_metrics.csv",
    index=False
)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for method, group in df.groupby("Method"):

    group = group.sort_values("Clusters")

    for ax, metric in zip(
        axes,
        ["ARI_vs_10x", "NMI_vs_10x", "Seed_stability"]
    ):

        ax.plot(
            group["Clusters"],
            group[metric],
            marker="o",
            label=method
        )

        ax.set_xlabel("Number of clusters")
        ax.set_ylabel(metric.replace("_", " "))
        ax.axvline(32, linestyle="--", color="gray")

axes[0].legend(fontsize=8)

fig.tight_layout()

plt.savefig(
    OUT / "12_Resolution_benchmark.pdf",
    bbox_inches="tight"
)

print("\n===== RESULTS =====")
print(df.to_string(index=False))
print("\n===== COMPLETED =====", flush=True)
