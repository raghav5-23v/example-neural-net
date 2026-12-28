import argparse
import csv
import json
from pathlib import Path

import numpy as np

from network import Network

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", type=Path, required=True)
parser.add_argument("--items", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

# Rebuild the network from what train.py saved.
about = json.loads((args.model_dir / "about.json").read_text())
network = Network(len(about["columns"]), about["hidden"])
with np.load(args.model_dir / "network.npz") as saved:
    for parameter, name in zip(network.parameters(), saved.files):
        parameter[...] = saved[name]

# The rows to answer, prepared exactly as the training rows were.
schema = json.loads((args.items / "schema.json").read_text())
with (args.items / "prepared.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))
x = np.array([[float(row[c]) for c in about["columns"]] for row in rows])
answers = network.predict(x) * about["width"] + about["centre"]
# A whole-number column takes only whole-number answers; the platform refuses 452600.7.
types = {field["key"]: field["type"] for field in schema["fields"]}
whole = types[about["target"]] == "integer"

# One answer per row, in the platform's label format.
args.output.mkdir(parents=True, exist_ok=True)
with (args.output / "labels.jsonl").open("w") as out:
    for row, answer in zip(rows, answers):
        label = {
            "spec": "trainingobjects.label/1.1",
            "schema": {"name": schema["name"], "version": schema["version"]},
            "item": {"type": "table_row", "ref": {"id": row["item_id"]}},
            "source": {"type": "model", "name": "scratch-net"},
            "fields": {about["target"]: round(float(answer)) if whole else float(answer)},
        }
        out.write(json.dumps(label) + "\n")
