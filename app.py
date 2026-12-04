"""Interactive exploration of the completed Xenium aggregate benchmarks."""
import pandas as pd
import streamlit as st

from dashboard_data import REPORTS, load_results

st.set_page_config(page_title="Xenium lung cancer benchmark", layout="wide")


@st.cache_data
def get_results():
    return load_results()


tables = get_results()
qc = tables["qc"].set_index("Metric")["Value"]
st.title("Xenium lung cancer: spatial transcriptomics and ML")
st.caption("Public 10x Xenium Prime 5K data | Harshit Jindia | Exploratory single-specimen analysis")

view = st.sidebar.radio(
    "View", ["Overview", "Clustering benchmark", "Expression ML", "Spatial morphology", "Image QC"]
)
st.sidebar.download_button(
    "Download scientific report (PDF)",
    (REPORTS / "Xenium_Lung_Cancer_ML_Scientific_Report.pdf").read_bytes(),
    file_name="Xenium_Lung_Cancer_ML_Scientific_Report.pdf",
    mime="application/pdf",
)
st.sidebar.caption("All interactive charts use aggregate results from completed runs. No raw cell matrices or checkpoints are required.")


def table(frame):
    st.dataframe(frame, hide_index=True, use_container_width=True)


if view == "Overview":
    a, b, c = st.columns(3)
    a.metric("Cells retained", f"{qc['Retained_cells']:,}")
    b.metric("QC retention", f"{100 * qc['Retained_cells'] / qc['Original_cells']:.2f}%")
    c.metric("Clustering configurations", len(tables["resolution"]))
    st.subheader("Analysis overview")
    st.write("Preprocessing and quality control; five method comparisons; held-out expression reconstruction; broad tissue annotation; microscopy alignment; and image-based QC classification.")
    st.image(str(REPORTS / "figures" / "annotated_umap.png"), caption="Provisional cell annotations from the completed analysis.")
    table(tables["qc"])
    st.info("One tissue specimen and a targeted gene panel. Results are descriptive and do not establish clinical accuracy.")

elif view == "Clustering benchmark":
    st.header("Normalization, embedding and resolution")
    df = tables["resolution"]
    options = df["Method"].unique().tolist()
    chosen = st.multiselect("Workflows", options, default=options)
    metric = st.selectbox("Metric", ["ARI_vs_10x", "NMI_vs_10x", "Seed_stability", "Clusters"])
    subset = df[df["Method"].isin(chosen)]
    if subset.empty:
        st.warning("Select at least one workflow to display results.")
    else:
        st.line_chart(subset.pivot(index="Resolution", columns="Method", values=metric))
        table(subset)
    st.caption("The native Xenium clustering is a comparison partition, not ground truth. Stability compares two Leiden seeds on the same graph.")

elif view == "Expression ML":
    st.header("PCA versus PyTorch autoencoder")
    df = tables["expression"]
    metric = st.selectbox("Held-out reconstruction metric", ["Overall_MSE", "Nonzero_MSE", "Zero_MSE"])
    st.bar_chart(df.set_index("Method")[metric])
    base = df.set_index("Method").loc["PCA", metric]
    ae = df.set_index("Method").loc["Autoencoder", metric]
    st.metric("Relative reduction in error", f"{100 * (base - ae) / base:.2f}%")
    table(df)
    st.caption("Reconstruction was evaluated on 39,072 held-out spatially grouped cells. The clustering metrics are exploratory; clustering used the full tissue graph.")

elif view == "Spatial morphology":
    st.header("Composition-based tissue domains")
    st.image(str(REPORTS / "figures" / "dapi_spatial_domains.png"), caption="DAPI morphology and spatial-domain overlay.")
    df = tables["domains"]
    domain = st.selectbox("Domain", df["Domain"].tolist())
    composition = df.set_index("Domain").loc[domain]
    st.bar_chart(composition.rename("Composition (%)"))
    table(df)
    st.caption("Four descriptive domains; K-means silhouette 0.470. Domain numbers are arbitrary. They are not pathological diagnoses.")

else:
    st.header("Image-based segmentation QC flags")
    df = tables["image_qc"]
    metric = st.selectbox("Test metric", ["Average_precision", "ROC_AUC", "Precision", "Recall", "F1"])
    st.bar_chart(df.set_index("Model")[metric])
    st.image(str(REPORTS / "figures" / "image_qc_curves.png"), caption="Held-out precision-recall and ROC curves.")
    table(df)
    model = st.selectbox("Confusion matrix", df["Model"].tolist())
    row = df.set_index("Model").loc[model]
    cm = pd.DataFrame(
        [[row.TN, row.FP], [row.FN, row.TP]],
        columns=["Predicted not flagged", "Predicted flagged"],
        index=["Observed not flagged", "Observed flagged"],
    ).astype(int)
    st.dataframe(cm, use_container_width=True)
    st.subheader("Spatial data splits")
    table(tables["image_splits"])
    st.warning("The CNN's average precision is higher, but recall is low at the validation-selected threshold. The labels are algorithmic QC flags, not independently verified errors.")
