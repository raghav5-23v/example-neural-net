import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from network import Adam, Network

parser = argparse.ArgumentParser()
parser.add_argument("--hidden", type=int, default=64)
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--batch", type=int, default=128)
parser.add_argument("--learning_rate", type=float, default=0.002)
args = parser.parse_args()

# The platform puts the prepared data in one folder and collects the model from another.
data = Path(os.environ["SM_CHANNEL_DATASET"])
model_dir = Path(os.environ["SM_MODEL_DIR"])

# The schema says which column to predict.
schema = json.loads((data / "schema.json").read_text())
target = next(
    field["key"]
    for field in schema["fields"]
    if field["key"] in schema["itemFields"] and field.get("role", "answer") == "answer"
)


def read(name):
    with (data / name).open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if row[target] != ""]
    columns = [c for c in rows[0] if c not in ("item_id", target)]
    x = np.array([[float(row[c]) for c in columns] for row in rows])
    y = np.array([float(row[target]) for row in rows])
    return columns, x, y


columns, x, y = read("train.csv")
_, val_x, val_y = read("val.csv")

# Predict on a small scale and convert back afterwards: a net struggles to output 450,000.
centre, width = y.mean(), y.std() or 1.0
scaled_y = (y - centre) / width

network = Network(len(columns), args.hidden)
adam = Adam(network.parameters(), args.learning_rate)
rng = np.random.default_rng(0)
best_error, best = np.inf, None

for epoch in range(1, args.epochs + 1):
    order = rng.permutation(len(x))
    for start in range(0, len(x), args.batch):
        rows = order[start : start + args.batch]
        adam.step(network.gradients(x[rows], scaled_y[rows]))

    errors = network.predict(val_x) * width + centre - val_y
    rmse = float(np.sqrt((errors**2).mean()))
    print(f"epoch {epoch}: validation RMSE {rmse:,.0f}", flush=True)
    if rmse < best_error:
        best_error, best = rmse, [p.copy() for p in network.parameters()]
        best_errors = errors

# Whatever is left in model_dir is the trained model; predict.py gets it back later.
np.savez(model_dir / "network.npz", *best)
(model_dir / "about.json").write_text(
    json.dumps({"target": target, "columns": columns, "hidden": args.hidden, "centre": centre, "width": width})
)

r2 = 1 - (best_errors**2).sum() / ((val_y - val_y.mean()) ** 2).sum()
metrics = [
    {"key": "rmse", "label": "RMSE", "value": best_error, "higherIsBetter": False},
    {"key": "mae", "label": "MAE", "value": float(np.abs(best_errors).mean()), "higherIsBetter": False},
    {"key": "r2", "label": "R²", "value": float(r2), "higherIsBetter": True},
]
(model_dir / "metrics.json").write_text(json.dumps(metrics))
