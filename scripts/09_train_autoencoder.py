from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from scipy.sparse import load_npz
from sklearn.model_selection import GroupShuffleSplit
from sklearn.decomposition import PCA

OUT = Path("results/09_DeepLearning")

SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

rng = np.random.default_rng(SEED)
device = torch.device("cuda")

assert torch.cuda.is_available()

X = load_npz(OUT / "Expression.npz").tocsr()
meta = pd.read_csv(OUT / "Metadata.csv", index_col=0)

print("Expression matrix:", X.shape, flush=True)

# Spatial block splitting
blocks = (
    (meta["x"] // 1000).astype(int).astype(str) + "_" +
    (meta["y"] // 1000).astype(int).astype(str)
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=SEED
)

trainval, test = next(
    splitter.split(meta, groups=blocks)
)

splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.18,
    random_state=SEED
)

tr, va = next(
    splitter2.split(
        meta.iloc[trainval],
        groups=blocks.iloc[trainval]
    )
)

train = trainval[tr]
val = trainval[va]

meta["split"] = ""
meta.iloc[train, meta.columns.get_loc("split")] = "train"
meta.iloc[val, meta.columns.get_loc("split")] = "validation"
meta.iloc[test, meta.columns.get_loc("split")] = "test"

meta.to_csv(OUT / "Spatial_split.csv")

print("Training cells:", len(train))
print("Validation cells:", len(val))
print("Testing cells:", len(test))

# Autoencoder architecture
class Autoencoder(nn.Module):

    def __init__(self, n_features):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(n_features, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 30)
        )

        self.decoder = nn.Sequential(
            nn.Linear(30, 128),
            nn.ReLU(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, n_features)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = Autoencoder(X.shape[1]).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

criterion = nn.MSELoss()
batch_size = 1024

def batches(indices):
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]

def tensor(indices):
    return torch.from_numpy(
        X[indices].toarray()
    ).to(device)

def evaluate(indices):
    model.eval()
    total = 0

    with torch.no_grad():
        for idx in batches(indices):
            x = tensor(idx)
            loss = criterion(model(x), x)
            total += loss.item() * len(idx)

    return total / len(indices)

# Training
history = []
best_loss = float("inf")
patience = 0

print("\n===== TRAINING AUTOENCODER =====", flush=True)

for epoch in range(1, 31):

    model.train()
    total = 0

    for idx in batches(rng.permutation(train)):

        x = tensor(idx)

        optimizer.zero_grad()

        reconstructed = model(x)
        loss = criterion(reconstructed, x)

        loss.backward()
        optimizer.step()

        total += loss.item() * len(idx)

    train_loss = total / len(train)
    val_loss = evaluate(val)

    history.append({
        "Epoch": epoch,
        "Training_loss": train_loss,
        "Validation_loss": val_loss
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train: {train_loss:.6f} | "
        f"Validation: {val_loss:.6f}",
        flush=True
    )

    pd.DataFrame(history).to_csv(
        OUT / "Training_history.csv",
        index=False
    )

    if val_loss < best_loss:
        best_loss = val_loss
        patience = 0

        torch.save(
            model.state_dict(),
            OUT / "Autoencoder.pt"
        )

    else:
        patience += 1

    if patience >= 5:
        print("Early stopping", flush=True)
        break

model.load_state_dict(
    torch.load(
        OUT / "Autoencoder.pt",
        map_location=device,
        weights_only=True
    )
)

# Train PCA using the same training cells
print("\n===== TRAINING PCA =====", flush=True)

pca = PCA(
    n_components=30,
    svd_solver="randomized",
    random_state=SEED,
    iterated_power=3
)

pca.fit(X[train].toarray())

joblib.dump(pca, OUT / "PCA_model.joblib")

# Compare reconstruction on held-out cells
results = []

for method in ["PCA", "Autoencoder"]:

    squared_error = 0.0
    nonzero_error = 0.0
    zero_error = 0.0

    n_all = 0
    n_nonzero = 0
    n_zero = 0

    model.eval()

    for idx in batches(test):

        original = X[idx].toarray()

        if method == "PCA":
            prediction = pca.inverse_transform(
                pca.transform(original)
            )

        else:
            with torch.no_grad():
                prediction = model(
                    torch.from_numpy(original).to(device)
                ).cpu().numpy()

        error = (prediction - original) ** 2
        mask = original != 0

        squared_error += error.sum(dtype=np.float64)
        nonzero_error += error[mask].sum(dtype=np.float64)
        zero_error += error[~mask].sum(dtype=np.float64)

        n_all += error.size
        n_nonzero += mask.sum()
        n_zero += (~mask).sum()

    results.append({
        "Method": method,
        "Test_cells": len(test),
        "Latent_dimensions": 30,
        "Overall_MSE": squared_error / n_all,
        "Nonzero_MSE": nonzero_error / n_nonzero,
        "Zero_MSE": zero_error / n_zero
    })

results = pd.DataFrame(results)

results.to_csv(
    OUT / "Reconstruction_benchmark.csv",
    index=False
)

print(results.to_string(index=False), flush=True)

# Generate embeddings for all cells
print("\n===== EXPORTING EMBEDDINGS =====", flush=True)

ae_latent = np.empty((X.shape[0], 30), dtype=np.float32)
pca_latent = np.empty((X.shape[0], 30), dtype=np.float32)

model.eval()

with torch.no_grad():

    for idx in batches(np.arange(X.shape[0])):

        x = X[idx].toarray()

        ae_latent[idx] = model.encoder(
            torch.from_numpy(x).to(device)
        ).cpu().numpy()

        pca_latent[idx] = pca.transform(x)

np.savez_compressed(
    OUT / "Latent_embeddings.npz",
    autoencoder=ae_latent,
    pca=pca_latent
)

print("\n===== COMPLETED =====", flush=True)
