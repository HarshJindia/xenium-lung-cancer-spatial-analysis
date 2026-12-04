from pathlib import Path
import tifffile
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/18_ImageML")
OUT.mkdir(exist_ok=True)

PATCH = 64
HALF = PATCH // 2
PIXEL_SIZE = 0.425
BLOCK_SIZE = 1000

print("Loading image", flush=True)

with tifffile.TiffFile(
    "data/morphology_focus/morphology_focus_0000.ome.tif"
) as tif:

    image = tif.pages[0].pages[0].asarray()

print("Image shape:", image.shape, flush=True)

# Reuse the spatial split from the autoencoder
meta = pd.read_csv(
    "results/09_DeepLearning/Spatial_split.csv",
    index_col=0
)

qc = pd.read_csv(
    "results/05_Per_cell_QC.csv.gz"
).set_index("cell_id")

flags = [
    "flag_no_nucleus",
    "flag_multiple_nuclei",
    "flag_abnormal_nucleus_ratio",
    "flag_missing_nucleus_area"
]

assert qc.index.is_unique
assert meta.index.is_unique

meta = meta.join(qc[flags])

assert meta[flags].notna().all().all()

meta["QC_flag"] = meta[flags].any(axis=1).astype(int)

# Coordinates in the downsampled DAPI image
px = np.floor(meta["x"] / PIXEL_SIZE).astype(int)
py = np.floor(meta["y"] / PIXEL_SIZE).astype(int)

meta["pixel_x"] = px
meta["pixel_y"] = py

# Full patch must fit inside the image
valid = (
    (px >= HALF) &
    (px + HALF <= image.shape[1]) &
    (py >= HALF) &
    (py + HALF <= image.shape[0])
)

# Avoid patch overlap across spatial block boundaries
buffer = HALF * PIXEL_SIZE + PIXEL_SIZE

rx = meta["x"] % BLOCK_SIZE
ry = meta["y"] % BLOCK_SIZE

valid &= (
    (rx >= buffer) &
    (rx <= BLOCK_SIZE - buffer) &
    (ry >= buffer) &
    (ry <= BLOCK_SIZE - buffer)
)

meta = meta.loc[valid].copy()

meta["patch_index"] = np.arange(len(meta))

print("Patches retained:", len(meta))

summary = pd.crosstab(
    meta["split"],
    meta["QC_flag"]
)

print("\n===== DATASET DISTRIBUTION =====")
print(summary.to_string())

summary.to_csv(
    OUT / "18_Dataset_distribution.csv"
)

meta.to_csv(
    OUT / "18_Patch_metadata.csv.gz",
    compression="gzip"
)

# Store patches in a memory-mapped array
patches = np.lib.format.open_memmap(
    OUT / "18_DAPI_patches.npy",
    mode="w+",
    dtype=np.uint16,
    shape=(len(meta), PATCH, PATCH)
)

for i, row in enumerate(
    meta[["pixel_x", "pixel_y"]].itertuples(index=False)
):

    x, y = int(row.pixel_x), int(row.pixel_y)

    patches[i] = image[
        y-HALF:y+HALF,
        x-HALF:x+HALF
    ]

    if i % 25000 == 0:
        print("Extracted:", i, flush=True)

patches.flush()

# Preview training patches
rng = np.random.default_rng(42)

fig, axes = plt.subplots(
    2, 6, figsize=(14, 5)
)

for row, label in enumerate([0, 1]):

    candidates = meta.loc[
        (meta["split"] == "train") &
        (meta["QC_flag"] == label),
        "patch_index"
    ].to_numpy()

    chosen = rng.choice(
        candidates,
        size=min(6, len(candidates)),
        replace=False
    )

    for ax in axes[row]:
        ax.axis("off")

    for ax, i in zip(axes[row], chosen):

        patch = patches[i]

        ax.imshow(
            patch,
            cmap="gray",
            vmin=0,
            vmax=max(1, np.percentile(patch, 99.5))
        )

        ax.set_title(
            "Flagged" if label else "Not flagged"
        )

fig.suptitle("Example cell-centered DAPI patches")
fig.tight_layout()

plt.savefig(
    OUT / "18_DAPI_patch_examples.pdf",
    bbox_inches="tight",
    dpi=200
)

print("\n===== COMPLETED =====", flush=True)
