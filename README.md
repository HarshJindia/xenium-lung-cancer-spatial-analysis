# Xenium Lung Cancer: Spatial Transcriptomics & Deep Learning

![CI](https://github.com/HarshJindia/xenium-lung-cancer-spatial-analysis/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C)
![Data](https://img.shields.io/badge/data-public-brightgreen)

A reproducible computational biology project examining preprocessing, clustering and nonlinear representation learning on a public human lung adenocarcinoma Xenium dataset. The goal is to evaluate how analytical choices affect spatial transcriptomics results, rather than treating a single UMAP or clustering configuration as ground truth.

**Project status:** core computational analysis complete; analysis scripts, aggregate results, scientific report and interactive dashboard are available. Model training and evaluation were performed on an HPC cluster.

## Explore the project

- [Open the live Streamlit dashboard](https://xenium-lung-cancer-harshjindia.streamlit.app/)
- [Scientific report (PDF)](reports/Xenium_Lung_Cancer_ML_Scientific_Report.pdf)
- [Reproduction guide](docs/reproduce.md)
- [Selected figures](reports/figures/)
- [Aggregate benchmark tables](reports/)

### Interactive dashboard

[Launch the interactive dashboard](https://xenium-lung-cancer-harshjindia.streamlit.app/) directly in your browser, without installing anything.

The Streamlit app displays the actual QC, clustering, autoencoder, morphology and image-classification results. It runs from small aggregate tables, without downloading the Xenium archive or training any models.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use Python 3.12 for the dashboard. The full scientific pipeline uses separate analysis and GPU environments described in the reproduction guide.

## Dataset

- Platform: 10x Genomics Xenium Prime 5K, human lung adenocarcinoma (FFPE)
- Original dataset: **278,328 cells × 5,001 measured genes**
- After initial QC: **257,430 cells** (92.49% retained)
- Features retained after minimum-detection filtering: 4,996

Source: [10x Genomics public dataset](https://www.10xgenomics.com/datasets/xenium-human-lung-cancer-post-xenium-technote) (Experiment 2, CC BY 4.0). This is a single tissue specimen, not a patient cohort.

## Progress

| Stage | Status |
|---|---|
| Data ingestion, spatial coordinates and technical QC | Complete |
| Normalization and clustering sensitivity analysis | Complete |
| Native 10x clustering comparison | Complete |
| PyTorch autoencoder and held-out PCA benchmark | Complete |
| Provisional broad tissue annotation and reference comparison | Complete |
| Exploratory spatial tissue domains | Complete |
| Microscopy integration and image-based ML | Complete |
| Scientific report and reproducibility package | Complete |
| Lightweight interactive dashboard and CI checks | Deployed; CI passing |

## Computational results

### Preprocessing benchmark

Five clustering workflows were compared with the native Xenium graph-based clustering using adjusted Rand index (ARI) and normalized mutual information (NMI).

| Workflow | Clusters | ARI vs. 10x | NMI vs. 10x |
|---|---:|---:|---:|
| Standard Scanpy baseline | 15 | 0.483 | 0.679 |
| Alternative library-size normalization | 15 | 0.456 | 0.666 |
| Alternative normalization with scaling | 26 | 0.521 | 0.709 |
| PCA embedding | 13 | 0.402 | 0.649 |
| Autoencoder embedding | 16 | 0.452 | 0.664 |

The vendor's 32-cluster solution is a comparison baseline, not independently established biological ground truth. The project also evaluated 20 combinations of method and clustering resolution, with two Leiden seeds per configuration.

### Deep learning benchmark

A PyTorch autoencoder trained on spatially separated training blocks was compared against PCA using the same 30-dimensional latent space and 39,072 held-out cells.

| Held-out reconstruction metric | PCA | Autoencoder |
|---|---:|---:|
| Overall MSE | 0.464477 | 0.453875 |
| Nonzero-entry MSE | 6.232730 | 6.072648 |
| Zero-entry MSE | 0.085547 | 0.084765 |

The autoencoder achieved a **2.28% reduction in overall reconstruction error** in this experiment. This result does not establish clinical accuracy or generalization to other patients.

### Spatial tissue analysis and reference comparison

The 17-cluster solution at resolution 0.3 was selected for its stability (seed ARI 0.842). A donor-balanced normal lung atlas comparison used 4,966 shared genes. All 16 previously labeled clusters agreed with their broad reference compartment, with one unresolved cluster retained. Four exploratory composition-based spatial domains were identified (silhouette 0.470) and visually compared with DAPI morphology.

![DAPI morphology and composition-based tissue domains](reports/figures/dapi_spatial_domains.png)

### Image-based QC classification

A second deep learning task used 242,991 cell-centered DAPI image patches. The classical gradient-boosting baseline used 12 intensity and texture features; a PyTorch CNN learned from the images directly. Both were evaluated on the same spatially grouped test set of 36,868 patches (2.89% flagged), with thresholds selected using validation only.

| Metric | Gradient boosting | CNN |
|---|---:|---:|
| Average precision | 0.0833 | **0.1965** |
| ROC-AUC | 0.7474 | **0.7987** |
| Precision | 7.55% | **47.96%** |
| Recall | **45.35%** | 13.24% |
| F1 | 0.1294 | **0.2075** |

The CNN achieved 2.36× higher average precision than the classical baseline, while recall remained limited. The target is a union of segmentation-related QC flags, not independently verified segmentation errors.

Download the aggregate [clustering resolution benchmark](reports/resolution_benchmark.csv) and [image QC benchmark](reports/image_qc_metrics.csv).

## Methods and reproducibility

Python, Scanpy, AnnData, NumPy, SciPy, pandas, scikit-learn, Matplotlib, PyTorch and SLURM. Model training used an NVIDIA A100 GPU.

The first released workflow component is [`scripts/01_initial_qc.py`](scripts/01_initial_qc.py), consolidated from the data-ingestion and QC steps used in the analysis. With the extracted `cell_feature_matrix.h5` and `cells.csv.gz` in `data/` and a Python environment containing Scanpy, pandas, NumPy, SciPy, h5py and Matplotlib:

```bash
python scripts/01_initial_qc.py --data-dir data --output-dir results
```

This produces the QC summaries, QC overview PDF, and raw and filtered AnnData objects.

The original Ascend scripts for the preprocessing stage are now available. Run from the repository root after preparing the data with the initial script:

```bash
# Optional: repeat the original, separate QC filtering stage
python scripts/02_quality_control.py

# Baseline clustering, descriptive profiles and technical QC
python scripts/03_clustering.py
python scripts/04_cluster_markers.py
python scripts/05_Xenium_advanced_QC.py

# Alternative normalization and scaling workflows
python scripts/06_preprocessing_benchmark.py
```

The clustering stages additionally require scikit-learn, umap-learn, pynndescent, python-igraph and leidenalg. Use a compute node with adequate RAM and CPU resources for the full dataset. The scripts use relative paths and store intermediate outputs under `results/`.

The deep learning, spatial-domain and image-analysis scripts are also included. See the [reproduction guide](docs/reproduce.md) for their complete run order, environment specifications and input requirements. Large datasets, checkpoints and generated intermediates are excluded from version control.

### Automated checks

```bash
python -m unittest discover -s tests -v
```

The tests validate aggregate metrics and exercise the interactive dashboard. GitHub Actions also checks Python and shell script syntax. Full-data training and analysis are not part of this lightweight CI test suite.

## References

- 10x Genomics. *Post-Xenium Technical Note: Xenium v1 and Xenium Prime 5K for FFPE Human Lung Cancer* (2024). [Dataset](https://www.10xgenomics.com/datasets/xenium-human-lung-cancer-post-xenium-technote).
- *Optimizing Xenium In Situ data utility by quality assessment and best-practice analysis workflows*. Nature Methods (2025). [DOI](https://doi.org/10.1038/s41592-025-02617-2).
- Travaglini et al. *A molecular cell atlas of the human lung from single cell RNA sequencing*. Nature (2020). [DOI](https://doi.org/10.1038/s41586-020-2922-4).

## Limitations

This project uses one public human tissue specimen and measured panel genes, not whole-transcriptome data. Results are exploratory; broad annotation agreement and spatial-block reconstruction metrics are not substitutes for independent patient-level validation. The image QC target uses algorithmic flags rather than independently verified labels, and the CNN's selected operating point has low recall.
