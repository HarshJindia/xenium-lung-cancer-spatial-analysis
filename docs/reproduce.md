# Reproducing the analysis

The scripts are the original analysis stages executed on an HPC cluster, except for `01_initial_qc.py`, which consolidates the original import and QC steps. They use relative paths; run them from the repository root. The gap at step 07 reflects the historical numbering, not a missing dependency.

## Data preparation

Obtain **Experiment 2 (Xenium Prime 5K)** from the [10x public dataset page](https://www.10xgenomics.com/datasets/xenium-human-lung-cancer-post-xenium-technote). The archive is approximately 22.6 GB. Save it as `data/Xenium_Lung_Cancer.zip` and extract the required files:

```bash
mkdir -p data/reference results/09_DeepLearning
unzip -n data/Xenium_Lung_Cancer.zip -d data \
  cell_feature_matrix.h5 cells.csv.gz \
  morphology_focus/morphology_focus_0000.ome.tif
```

The reference analysis uses the public **Krasnow Lab Human Lung Cell Atlas, 10X** from the [CELLxGENE collection](https://cellxgene.cziscience.com/collections/5d445965-6f1a-4b68-ba3a-b8f765155d3a). Download the H5AD asset and save it at `data/reference/Travaglini_Lung_Atlas_10x.h5ad`. The analysis used the asset with 65,662 observations and 24,769 genes. The native 10x clustering comparison extracts `analysis.tar.gz` from the original archive itself.

Raw data, expression matrices, model weights and image patches are deliberately not committed. The user-visible report and dashboard use aggregate results only.

## Environments

The original scientific run used two separate Python environments, Python 3.9.21 for Scanpy and Python 3.10.20 with PyTorch 2.8.0/CUDA 12.8 for GPU training. The provided dependency files specify compatible environments, not a complete historical package lock. Use a compute node rather than a shared login node for major stages. The original runs used up to 64 GB of requested CPU memory and one NVIDIA A100 GPU for training.

Example setup outside an HPC cluster (with an appropriate CUDA-capable machine for training):

```bash
python3.9 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
python3.10 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements-ml.txt
```

On the HPC cluster, the original shell wrappers use the `pytorch/2.8.0` module. Set `XENIUM_BASE_PYTHON` to the analysis Python executable before using `09_deep_learning.sh`. Request an authorized compute allocation and a GPU when appropriate; account names and institution-specific job submission settings are not bundled.

## Execution order

### Expression preprocessing (analysis environment)

```bash
python scripts/01_initial_qc.py
python scripts/02_quality_control.py  # optional repeat of the separate QC stage
python scripts/03_clustering.py
python scripts/04_cluster_markers.py
python scripts/05_Xenium_advanced_QC.py
python scripts/06_preprocessing_benchmark.py
mkdir -p results/09_DeepLearning
python scripts/09_prepare_ml.py
```

Step 01 produces both raw and initially filtered spatial AnnData objects. Step 02 is retained for provenance and may be repeated on the raw object. Step 05 records technical flags but does not additionally filter cells.

### Representation learning (ML environment with GPU)

```bash
python scripts/09_train_autoencoder.py
```

`08_ml_gpu_check.sh` is an optional cluster-specific environment check. The original `09_deep_learning.sh` performs data preparation and training in the respective environments; do not additionally run both stages if using that wrapper.

### Benchmark and tissue analysis (analysis environment)

```bash
python scripts/10_evaluate_embeddings.py
python scripts/11_all_method_validation.py
python scripts/12_resolution_benchmark.py
python scripts/13_final_cluster_markers.py
python scripts/14_cell_type_annotation.py
python scripts/15_reference_validation.py
python scripts/16_spatial_domains.py
python scripts/17_morphology_overlay.py
python scripts/18_prepare_image_ml.py
```

Step 14 contains the provisional annotations used for this specific dataset; do not treat them as portable labels for other specimens. Step 16 is an exploratory composition-based spatial benchmark. Step 17 reads the first DAPI focus image; the JPEG2000 decoder is supplied by `imagecodecs` in the analysis environment.

### Image-model training (ML environment with GPU)

```bash
python scripts/19_train_image_models.py
```

The equivalent HPC wrapper is `19_train_image_models.sh`.

### Image-model figures (analysis environment)

```bash
python scripts/20_image_ml_figures.py
```

All stages write local outputs under `results/`. The published aggregate tables in `reports/` are rounded transcriptions of the completed runs; the report and selected figures come from those outputs. The dashboard does not run the scientific pipeline or train models.

## Lightweight validation

The dashboard and its tests can run without the original data, GPU, Scanpy or PyTorch:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m streamlit run app.py
```

GitHub Actions checks script syntax, aggregate result consistency, and the Streamlit views. These checks do not reproduce the full scientific run; model performance and annotation remain limited to the single public specimen.
