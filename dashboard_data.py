"""Load and validate the public aggregate benchmark tables only."""
from pathlib import Path

import pandas as pd


REPORTS = Path(__file__).resolve().parent / "reports"
TABLES = {
    "qc": "qc_summary.csv",
    "resolution": "resolution_benchmark.csv",
    "expression": "autoencoder_metrics.csv",
    "domains": "domain_composition.csv",
    "image_splits": "image_split_counts.csv",
    "image_qc": "image_qc_metrics.csv",
}


def confusion_scores(tn, fp, fn, tp):
    """Compute threshold-dependent classification metrics from counts."""
    if min(tn, fp, fn, tp) < 0:
        raise ValueError("Confusion counts must be nonnegative")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def validate_results(tables):
    qc = tables["qc"].set_index("Metric")["Value"]
    if qc["Retained_cells"] + qc["Removed_cells"] != qc["Original_cells"]:
        raise ValueError("QC cell totals do not agree")

    res = tables["resolution"]
    if res.duplicated(["Method", "Resolution"]).any():
        raise ValueError("Duplicate clustering configuration")
    if not res["ARI_vs_10x"].between(-1, 1).all():
        raise ValueError("Invalid adjusted Rand index")
    if not res["NMI_vs_10x"].between(0, 1).all():
        raise ValueError("Invalid normalized mutual information")

    domains = tables["domains"].drop(columns="Domain")
    if (domains.lt(0).any().any() or (domains.sum(axis=1) - 100).abs().gt(0.03).any()):
        raise ValueError("Domain composition must sum to approximately 100%")

    splits = tables["image_splits"].set_index("Split")
    for row in tables["image_qc"].itertuples(index=False):
        if row.TN + row.FP + row.FN + row.TP != row.Test_cells:
            raise ValueError("Confusion counts do not match test size")
        if row.TP + row.FN != row.Test_positive_cells:
            raise ValueError("Confusion counts do not match test positives")
        if row.Test_cells != splits.loc["test"].sum():
            raise ValueError("Image split size does not agree")
        if row.Test_positive_cells != splits.loc["test", "Flagged"]:
            raise ValueError("Image split positive count does not agree")
        computed = confusion_scores(row.TN, row.FP, row.FN, row.TP)
        observed = (row.Precision, row.Recall, row.F1)
        if any(abs(a - b) > 2e-6 for a, b in zip(computed, observed)):
            raise ValueError("Threshold metrics do not match confusion counts")


def load_results(root=REPORTS):
    tables = {name: pd.read_csv(Path(root) / filename) for name, filename in TABLES.items()}
    validate_results(tables)
    return tables
