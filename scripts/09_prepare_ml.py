import scanpy as sc
import pandas as pd
from scipy.sparse import save_npz

OUT = "results/09_DeepLearning"

adata = sc.read_h5ad(
    "results/03_Xenium_clustered.h5ad"
)

save_npz(
    f"{OUT}/Expression.npz",
    adata.X.tocsr().astype("float32")
)

metadata = pd.DataFrame(
    adata.obsm["spatial"],
    index=adata.obs_names,
    columns=["x", "y"]
)

metadata.to_csv(f"{OUT}/Metadata.csv")

pd.Series(adata.var_names).to_csv(
    f"{OUT}/Genes.csv",
    index=False
)

print("Exported:", adata.shape, flush=True)
