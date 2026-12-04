from pathlib import Path

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score
)

OUT = Path("results/09_DeepLearning")

sc.settings.n_jobs = 8

base = sc.read_h5ad(
    "results/03_Xenium_clustered.h5ad",
    backed="r"
)

obs = base.obs.copy()
xy = base.obsm["spatial"].copy()
baseline = obs["leiden"].astype(str)

base.file.close()

embeddings = np.load(
    OUT / "Latent_embeddings.npz"
)

split = pd.read_csv(
    OUT / "Spatial_split.csv",
    index_col=0
)

assert split.index.equals(obs.index)

train = split["split"].to_numpy() == "train"
test = split["split"].to_numpy() == "test"

history = pd.read_csv(OUT / "Training_history.csv")
reconstruction = pd.read_csv(
    OUT / "Reconstruction_benchmark.csv"
)

summary = []
assignments = pd.DataFrame(index=obs.index)

with PdfPages(OUT / "10_DeepLearning_evaluation.pdf") as pdf:

    # Training curves
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        history["Epoch"],
        history["Training_loss"],
        label="Training"
    )

    ax.plot(
        history["Epoch"],
        history["Validation_loss"],
        label="Validation"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction loss")
    ax.set_title("Autoencoder learning curves")
    ax.legend()

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Reconstruction comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, metric in zip(
        axes,
        ["Overall_MSE", "Nonzero_MSE", "Zero_MSE"]
    ):

        ax.bar(
            reconstruction["Method"],
            reconstruction[metric],
            color=["#3976A8", "#E07A45"]
        )

        ax.set_title(metric.replace("_", " "))
        ax.set_ylabel("Mean squared error")

    fig.suptitle("Held-out reconstruction performance")

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    for method in ["pca", "autoencoder"]:

        print("Evaluating:", method, flush=True)

        z = embeddings[method]

        # Fit scaling only on training cells
        scaler = StandardScaler()
        scaler.fit(z[train])

        z = scaler.transform(z).astype("float32")

        adata = sc.AnnData(
            X=z,
            obs=obs.copy()
        )

        adata.obsm["spatial"] = xy

        sc.pp.neighbors(
            adata,
            use_rep="X",
            n_neighbors=15,
            random_state=42
        )

        sc.tl.umap(
            adata,
            random_state=42
        )

        sc.tl.leiden(
            adata,
            resolution=0.6,
            n_iterations=2,
            random_state=42,
            key_added="clusters"
        )

        sc.tl.leiden(
            adata,
            resolution=0.6,
            n_iterations=2,
            random_state=123,
            key_added="clusters_seed123"
        )

        labels = adata.obs["clusters"].astype(str)

        assignments[method] = labels

        summary.append({
            "Method": method,
            "Clusters": labels.nunique(),
            "ARI_vs_original": adjusted_rand_score(
                baseline, labels
            ),
            "NMI_vs_original": normalized_mutual_info_score(
                baseline, labels
            ),
            "ARI_leiden_seed_stability": adjusted_rand_score(
                labels,
                adata.obs["clusters_seed123"]
            ),
            "Silhouette_test_cells": silhouette_score(
                z[test],
                labels.to_numpy()[test],
                sample_size=5000,
                random_state=42
            )
        })

        fig, axes = plt.subplots(
            1, 2, figsize=(20, 9)
        )

        sc.pl.umap(
            adata,
            color="clusters",
            legend_loc="on data",
            size=2,
            title=f"{method.upper()} embedding",
            show=False,
            ax=axes[0]
        )

        codes = adata.obs["clusters"].cat.codes.to_numpy()
        palette = np.asarray(adata.uns["clusters_colors"])

        axes[1].scatter(
            xy[:, 0], xy[:, 1],
            c=palette[codes],
            s=0.5,
            rasterized=True
        )

        axes[1].set_aspect("equal")
        axes[1].invert_yaxis()
        axes[1].set_title(
            f"{method.upper()} spatial distribution"
        )

        pdf.savefig(fig, bbox_inches="tight", dpi=300)
        plt.close(fig)

        adata.write_h5ad(
            OUT / f"10_{method}_clustered.h5ad",
            compression="gzip"
        )

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "10_Embedding_metrics.csv",
    index=False
)

assignments.to_csv(
    OUT / "10_Embedding_cluster_assignments.csv.gz",
    compression="gzip"
)

print("\n===== EMBEDDING BENCHMARK =====")
print(summary.to_string(index=False))

print("\nPCA vs Autoencoder ARI:",
      adjusted_rand_score(
          assignments["pca"],
          assignments["autoencoder"]
      ))

print("\n===== COMPLETED =====", flush=True)
