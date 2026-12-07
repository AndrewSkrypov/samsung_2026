import argparse
import csv
import json
from pathlib import Path

import numpy as np

from simulate import SEED, sample

ROOT = Path(__file__).resolve().parent


def messages(source, windows, run):
    groups = {name: [] for name in windows}
    with source.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["window"] in groups:
                groups[row["window"]].append(row)
    missing = [name for name, rows in groups.items() if not rows]
    if missing:
        raise ValueError("Нет окон: " + ", ".join(missing))
    for name, rows in groups.items():
        for index, row in enumerate(rows):
            yield dict(window=f"{run}-{name}", station=row["station"], index=index, total=len(rows),
                       second=int(row["second"]), role=row["role"], event=row["event"])


def drift_messages(run, series):
    rng = np.random.default_rng(SEED + 1)
    for group in ("reference", "control", "changed"):
        probabilities = (.40, .29, .31) if group == "changed" else (.61, .39, 0)
        for i in range(160):
            name = f"{run}-{group}-{i:03d}"
            _, events = sample(rng, name, probabilities, faults=False)
            if group in series:
                for index, event in enumerate(events):
                    yield dict(event, index=index, total=len(events), series=f"{run}-{group}")


def main():
    parser = argparse.ArgumentParser(description="События тестовых окон в формате JSONL")
    parser.add_argument("--csv", type=Path, default=ROOT / "data/raw.csv")
    parser.add_argument("--run", default="check")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--window", nargs="+")
    mode.add_argument("--drift", choices=("control", "changed"), nargs="+")
    args = parser.parse_args()
    selected = (drift_messages(args.run, args.drift) if args.drift else
                messages(args.csv, args.window or ["test-0005"], args.run))
    for message in selected:
        print(json.dumps(message, separators=(",", ":")))


if __name__ == "__main__":
    main()
