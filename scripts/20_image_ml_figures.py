from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    confusion_matrix
)

OUT = Path("results/18_ImageML")

pred = pd.read_csv(OUT / "19_Test_predictions.csv")
metrics = pd.read_csv(OUT / "19_Model_benchmark.csv")
history = pd.read_csv(OUT / "19_Training_history.csv")

y = pred["True_label"].to_numpy()

models = {
    "GradientBoosting": {
        "column": "GradientBoosting_probability",
        "color": "#3976A8"
    },
    "CNN": {
        "column": "CNN_probability",
        "color": "#E07A45"
    }
}

with PdfPages(OUT / "20_ImageML_final_evaluation.pdf") as pdf:

    # Page 1: PR and ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for name, config in models.items():

        prob = pred[config["column"]]
        row = metrics.set_index("Model").loc[name]

        precision, recall, _ = precision_recall_curve(
            y, prob
        )

        axes[0].plot(
            recall, precision,
            label=f"{name}: AP={row.Average_precision:.3f}",
            color=config["color"],
            linewidth=2
        )

        fpr, tpr, _ = roc_curve(y, prob)

        axes[1].plot(
            fpr, tpr,
            label=f"{name}: AUC={row.ROC_AUC:.3f}",
            color=config["color"],
            linewidth=2
        )

    axes[0].axhline(
        y.mean(), color="gray",
        linestyle="--", label="Random baseline"
    )

    axes[0].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-recall curves"
    )

    axes[1].plot([0, 1], [0, 1], "--", color="gray")

    axes[1].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curves"
    )

    for ax in axes:
        ax.legend()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 2: Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    rows = []

    for ax, (name, config) in zip(axes, models.items()):

        threshold = metrics.set_index("Model").loc[
            name, "Validation_selected_threshold"
        ]

        calls = (
            pred[config["column"]] >= threshold
        ).astype(int)

        cm = confusion_matrix(y, calls, labels=[0, 1])

        im = ax.imshow(cm, cmap="Blues")

        for i in range(2):
            for j in range(2):

                ax.text(
                    j, i, f"{cm[i,j]:,}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white"
                    if cm[i,j] > cm.max()/2
                    else "black"
                )

        ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
        ax.set_yticks([0, 1], ["Not flagged", "Flagged"])

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed QC flag")
        ax.set_title(name)

        tn, fp, fn, tp = cm.ravel()

        rows.append({
            "Model": name,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

    pd.DataFrame(rows).to_csv(
        OUT / "20_Confusion_matrices.csv",
        index=False
    )

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 3: Metric comparison
    fig, ax = plt.subplots(figsize=(11, 6))

    columns = [
        "Average_precision",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1"
    ]

    metrics.set_index("Model")[columns].T.plot.bar(
        ax=ax,
        color=["#3976A8", "#E07A45"]
    )

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title("Held-out image classification benchmark")
    ax.tick_params(axis="x", rotation=0)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # Page 4: CNN learning curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        history["Epoch"],
        history["Training_loss"],
        marker="o",
        color="#3976A8"
    )

    axes[0].set(
        xlabel="Epoch",
        ylabel="Weighted training loss",
        title="CNN training loss"
    )

    axes[1].plot(
        history["Epoch"],
        history["Validation_AP"],
        marker="o",
        color="#E07A45"
    )

    axes[1].set(
        xlabel="Epoch",
        ylabel="Average precision",
        title="Validation performance"
    )

    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

print("===== COMPLETED =====")
print(OUT / "20_ImageML_final_evaluation.pdf")
