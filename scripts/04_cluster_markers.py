import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

adata = sc.read_h5ad("results/03_Xenium_clustered.h5ad")

X = adata.X.tocsr()
clusters = adata.obs["leiden"].cat.categories
genes = adata.var_names.to_numpy()
total = np.asarray(X.sum(axis=0)).ravel()

tables = []
mean_profiles = []
detection_profiles = []

for cluster in clusters:
    print("Processing cluster:", cluster, flush=True)

    idx = adata.obs["leiden"].to_numpy() == cluster
    sub = X[idx]
    n = sub.shape[0]

    sums = np.asarray(sub.sum(axis=0)).ravel()
    means = sums / n
    rest = (total - sums) / (adata.n_obs - n)

    detected = np.asarray(
        (sub > 0).mean(axis=0)
    ).ravel() * 100

    table = pd.DataFrame({
        "Cluster": cluster,
        "Gene": genes,
        "Mean_expression": means,
        "Percent_expressing": detected,
        "Mean_expression_difference": means - rest
    })

    top = table[
        (table["Percent_expressing"] >= 10) &
        (table["Mean_expression_difference"] > 0)
    ].sort_values(
        "Mean_expression_difference",
        ascending=False
    ).head(20)

    tables.append(top)
    mean_profiles.append(means)
    detection_profiles.append(detected)

markers = pd.concat(tables, ignore_index=True)

markers.to_csv(
    "results/04_Top20_cluster_markers.csv",
    index=False
)

qc = adata.obs.groupby("leiden", observed=True)[
    ["total_counts", "n_genes_by_counts", "cell_area"]
].median()

qc.to_csv("results/04_Cluster_QC.csv")

selected = list(dict.fromkeys(
    markers.groupby("Cluster", sort=False)
    .head(3)["Gene"]
))

positions = adata.var_names.get_indexer(selected)
means = np.asarray(mean_profiles)[:, positions]
detected = np.asarray(detection_profiles)[:, positions]

xx, yy = np.meshgrid(
    np.arange(len(selected)),
    np.arange(len(clusters))
)

fig, ax = plt.subplots(
    figsize=(max(15, len(selected) * 0.35), 8)
)

dots = ax.scatter(
    xx.ravel(),
    yy.ravel(),
    s=detected.ravel() * 2,
    c=means.ravel(),
    cmap="Reds"
)

ax.set_xticks(np.arange(len(selected)))
ax.set_xticklabels(selected, rotation=90)
ax.set_yticks(np.arange(len(clusters)))
ax.set_yticklabels(clusters)
ax.invert_yaxis()
ax.set_ylabel("Leiden cluster")
ax.set_title("Cluster marker expression")

fig.colorbar(
    dots, ax=ax,
    label="Mean log-normalized expression"
)

for pct in [25, 50, 100]:
    ax.scatter([], [], s=pct * 2,
               color="gray", label=f"{pct}%")

ax.legend(
    title="Cells expressing",
    loc="upper left",
    bbox_to_anchor=(1.15, 1)
)

plt.savefig(
    "results/04_Cluster_marker_dotplot.pdf",
    bbox_inches="tight"
)

print("\n===== COMPLETED =====", flush=True)
