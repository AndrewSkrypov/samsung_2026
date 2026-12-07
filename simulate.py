import csv
from pathlib import Path

import numpy as np

from journal import FEATURES, describe, threshold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 20261201
RAW_FIELDS = ("window", "second", "station", "role", "event")
STATIONS = ("HMI-01", "HMI-02", "HMI-03")
EVENTS = ("view", "ack", "setpoint", "denied")
SCENARIOS = ("обычное", "серия отказов", "частые настройки")


def sample(rng, window, station_probabilities=(.61, .39, 0), faults=True):
    station = str(rng.choice(STATIONS, p=station_probabilities))
    scenario = str(rng.choice(SCENARIOS, p=(.80, .10, .10))) if faults else SCENARIOS[0]
    count = int(rng.poisson(12) + 2)
    weights = rng.dirichlet([18, 4, 1.8, 1.2])
    if scenario == SCENARIOS[1]:
        weights = rng.dirichlet([10, 3, 2, 7])
    elif scenario == SCENARIOS[2]:
        weights = rng.dirichlet([10, 3, 8, 1])
    codes = rng.choice(EVENTS, count, p=weights)
    seconds = np.sort(rng.integers(0, 300, count))
    roles = rng.choice(("operator", "engineer"), count, p=(.84, .16))
    events = [
        dict(zip(RAW_FIELDS, (window, int(second), station, str(role), str(code))))
        for second, role, code in zip(seconds, roles, codes, strict=True)
    ]
    return scenario, events


def export(name, fields, records):
    with (DATA / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw, windows = [], []
    for split, size in (("train", 800), ("test", 400)):
        for i in range(size):
            window = f"{split}-{i:04d}"
            scenario, events = sample(rng, window)
            features = describe(events)
            raw.extend(events)
            windows.append(dict(window=window, split=split, scenario=scenario,
                                rule=int(threshold(features)), **features))
    export("raw.csv", RAW_FIELDS, raw)
    export("windows.csv", ("window", "split", "scenario", "rule", *FEATURES), windows)

    drift = []
    rng = np.random.default_rng(SEED + 1)
    for group in ("reference", "control", "changed"):
        probabilities = (.40, .29, .31) if group == "changed" else (.61, .39, 0)
        for i in range(160):
            _, events = sample(rng, i, probabilities, faults=False)
            drift.append(dict(group=group, window_index=i, value=STATIONS.index(events[0]["station"])))
    export("drift.csv", ("group", "window_index", "value"), drift)


if __name__ == "__main__":
    main()
