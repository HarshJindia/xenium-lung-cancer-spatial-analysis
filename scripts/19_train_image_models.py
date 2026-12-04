from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

OUT = Path("results/18_ImageML")

SEED = 42
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda")
assert torch.cuda.is_available()

images = np.load(OUT / "18_DAPI_patches.npy")

meta = pd.read_csv(
    OUT / "18_Patch_metadata.csv.gz",
    index_col=0
)

assert len(images) == len(meta)

y = meta["QC_flag"].to_numpy()

train = np.where(meta["split"] == "train")[0]
val = np.where(meta["split"] == "validation")[0]
test = np.where(meta["split"] == "test")[0]

pos_weight = (
    (y[train] == 0).sum() /
    (y[train] == 1).sum()
)

print("Positive class weight:", pos_weight, flush=True)

# =====================================================
# 1. CLASSICAL ML IMAGE FEATURES
# =====================================================

print("\n===== EXTRACTING IMAGE FEATURES =====", flush=True)

features = []

for start in range(0, len(images), 512):

    x = np.log1p(
        images[start:start+512].astype(np.float32)
    ) / np.log1p(65535)

    mean = x.mean(axis=(1, 2))
    std = x.std(axis=(1, 2))
    maximum = x.max(axis=(1, 2))

    quantiles = np.percentile(
        x, [25, 50, 75, 90, 99],
        axis=(1, 2)
    ).T

    center = x[:, 16:48, 16:48].mean(
        axis=(1, 2)
    )

    grad_x = np.abs(
        np.diff(x, axis=2)
    ).mean(axis=(1, 2))

    grad_y = np.abs(
        np.diff(x, axis=1)
    ).mean(axis=(1, 2))

    batch_features = np.column_stack([
        mean, std, maximum,
        quantiles, center,
        center - mean,
        grad_x, grad_y
    ])

    features.append(batch_features)

features = np.concatenate(features)

np.save(OUT / "19_Image_features.npy", features)

print("Feature matrix:", features.shape)

# =====================================================
# 2. CLASSICAL ML BASELINE
# =====================================================

print("\n===== TRAINING GRADIENT BOOSTING =====", flush=True)

weights = np.where(
    y[train] == 1,
    pos_weight,
    1.0
)

gb = HistGradientBoostingClassifier(
    max_iter=100,
    max_leaf_nodes=31,
    learning_rate=0.1,
    early_stopping=False,
    random_state=SEED
)

gb.fit(
    features[train],
    y[train],
    sample_weight=weights
)

joblib.dump(gb, OUT / "19_GradientBoosting.joblib")

gb_val = gb.predict_proba(features[val])[:, 1]
gb_test = gb.predict_proba(features[test])[:, 1]

# =====================================================
# 3. CNN
# =====================================================

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),

            nn.Linear(64 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)

model = CNN().to(device)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        pos_weight,
        dtype=torch.float32,
        device=device
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

BATCH_SIZE = 256

def batches(indices):

    for start in range(0, len(indices), BATCH_SIZE):
        yield indices[start:start+BATCH_SIZE]

def get_images(idx):

    x = torch.from_numpy(
        images[idx].astype(np.float32)
    ).to(device)

    x = torch.log1p(x) / np.log1p(65535)

    return x.unsqueeze(1)

def predict(indices):

    model.eval()
    probabilities = []

    with torch.no_grad():

        for idx in batches(indices):

            p = torch.sigmoid(
                model(get_images(idx))
            )

            probabilities.extend(
                p.cpu().numpy()
            )

    return np.asarray(probabilities)

print("\n===== TRAINING CNN =====", flush=True)

history = []
best_ap = -1
patience = 0

for epoch in range(1, 21):

    model.train()
    total_loss = 0

    for idx in batches(rng.permutation(train)):

        x = get_images(idx)

        target = torch.from_numpy(
            y[idx].astype(np.float32)
        ).to(device)

        optimizer.zero_grad()

        loss = criterion(
            model(x), target
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(idx)

    val_prob = predict(val)

    ap = average_precision_score(
        y[val], val_prob
    )

    history.append({
        "Epoch": epoch,
        "Training_loss": total_loss / len(train),
        "Validation_AP": ap
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Loss: {total_loss/len(train):.5f} | "
        f"Validation AP: {ap:.5f}",
        flush=True
    )

    pd.DataFrame(history).to_csv(
        OUT / "19_Training_history.csv",
        index=False
    )

    if ap > best_ap:

        best_ap = ap
        patience = 0

        torch.save(
            model.state_dict(),
            OUT / "19_CNN.pt"
        )

    else:
        patience += 1

    if patience >= 5:
        print("Early stopping", flush=True)
        break

model.load_state_dict(
    torch.load(
        OUT / "19_CNN.pt",
        map_location=device,
        weights_only=True
    )
)

cnn_val = predict(val)
cnn_test = predict(test)

# =====================================================
# 4. HELD-OUT EVALUATION
# =====================================================

def evaluate(name, validation_prob, test_prob):

    # Choose the threshold using validation only
    p, r, thresholds = precision_recall_curve(
        y[val], validation_prob
    )

    f1 = 2 * p[:-1] * r[:-1] / np.maximum(
        p[:-1] + r[:-1], 1e-10
    )

    threshold = thresholds[np.argmax(f1)]

    prediction = (
        test_prob >= threshold
    ).astype(int)

    return {
        "Model": name,
        "Test_cells": len(test),
        "Test_positive_cells": int(y[test].sum()),
        "Test_prevalence": y[test].mean(),
        "Average_precision": average_precision_score(
            y[test], test_prob
        ),
        "ROC_AUC": roc_auc_score(
            y[test], test_prob
        ),
        "Precision": precision_score(
            y[test], prediction, zero_division=0
        ),
        "Recall": recall_score(
            y[test], prediction, zero_division=0
        ),
        "F1": f1_score(
            y[test], prediction, zero_division=0
        ),
        "Validation_selected_threshold": threshold
    }

results = pd.DataFrame([
    evaluate("GradientBoosting", gb_val, gb_test),
    evaluate("CNN", cnn_val, cnn_test)
])

results.to_csv(
    OUT / "19_Model_benchmark.csv",
    index=False
)

pd.DataFrame({
    "Cell_ID": meta.index[test],
    "True_label": y[test],
    "GradientBoosting_probability": gb_test,
    "CNN_probability": cnn_test
}).to_csv(
    OUT / "19_Test_predictions.csv",
    index=False
)

print("\n===== MODEL BENCHMARK =====")
print(results.to_string(index=False))

print("\n===== COMPLETED =====", flush=True)
