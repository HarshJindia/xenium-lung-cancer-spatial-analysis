from pathlib import Path
import tifffile
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

OUT = Path("results/17_Morphology")
OUT.mkdir(exist_ok=True)

# Load downsampled DAPI image
with tifffile.TiffFile(
    "data/morphology_focus/morphology_focus_0000.ome.tif"
) as tif:

    height, width = tif.pages[0].shape
    image = tif.pages[0].pages[3].asarray()

pixel_size = 0.2125

width_um = width * pixel_size
height_um = height * pixel_size

extent = [0, width_um, height_um, 0]

print("Image dimensions in microns:",
      width_um, height_um)

# Load spatial coordinates
coords = pd.read_csv(
    "data/cells.csv.gz",
    usecols=["cell_id", "x_centroid", "y_centroid"]
).set_index("cell_id")

domains = pd.read_csv(
    "results/16_Spatial_Domains/16_Cell_domain_assignments.csv.gz",
    index_col=0
)

cells = domains.join(coords)

assert cells[
    ["x_centroid", "y_centroid"]
].notna().all().all()

inside = (
    cells["x_centroid"].between(0, width_um) &
    cells["y_centroid"].between(0, height_um)
)

print("Cells inside image:", inside.sum())
print("Cells outside image:", (~inside).sum())

valid = cells["Domain"].notna() & inside

cells = cells.loc[valid].copy()

upper = np.percentile(image[image > 0], 99.5)

colors = {
    0: "#E69F00",
    1: "#56B4E9",
    2: "#009E73",
    3: "#CC79A7"
}

names = {
    0: "Endothelial-enriched",
    1: "Other populations",
    2: "Stromal-enriched",
    3: "Epithelial-enriched"
}

def background(ax):

    ax.imshow(
        image,
        cmap="gray",
        extent=extent,
        vmin=0,
        vmax=upper
    )

    ax.set_aspect("equal")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")

def overlay(ax):

    background(ax)

    for domain, color in colors.items():

        sub = cells[cells["Domain"] == domain]

        ax.scatter(
            sub["x_centroid"],
            sub["y_centroid"],
            color=color,
            s=0.8,
            alpha=0.55,
            rasterized=True
        )

legend = [
    Patch(color=colors[i], label=f"D{i}: {names[i]}")
    for i in colors
]

with PdfPages(OUT / "17_DAPI_spatial_overlay.pdf") as pdf:

    fig, axes = plt.subplots(
        1, 2, figsize=(20, 9)
    )

    background(axes[0])
    axes[0].set_title("DAPI morphology")

    overlay(axes[1])
    axes[1].set_title("Spatial tissue domains")

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        frameon=False
    )

    fig.subplots_adjust(bottom=0.15)

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Representative region selected by cell density
    bins = cells.groupby([
        cells["x_centroid"] // 400,
        cells["y_centroid"] // 400
    ]).size()

    tx, ty = bins.idxmax()

    cx, cy = tx * 400 + 200, ty * 400 + 200

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 7)
    )

    background(axes[0])
    overlay(axes[1])

    for ax in axes:

        ax.set_xlim(
            max(0, cx - 500),
            min(width_um, cx + 500)
        )

        ax.set_ylim(
            min(height_um, cy + 500),
            max(0, cy - 500)
        )

    axes[0].set_title("DAPI: representative region")
    axes[1].set_title("Domain overlay")

    pdf.savefig(fig, bbox_inches="tight", dpi=200)
    plt.close(fig)

pd.DataFrame({
    "Metric": [
        "Image_width_um",
        "Image_height_um",
        "Cells_inside_image",
        "Cells_outside_image",
        "Cells_with_domain_overlay"
    ],
    "Value": [
        width_um,
        height_um,
        inside.sum(),
        (~inside).sum(),
        len(cells)
    ]
}).to_csv(
    OUT / "17_Image_alignment_QC.csv",
    index=False
)

print("\n===== COMPLETED =====", flush=True)
