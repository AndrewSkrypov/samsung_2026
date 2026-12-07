from collections import Counter

FEATURES = [
    "events", "denied", "setpoint", "ack", "engineer_share",
    "denied_share", "setpoint_share", "active_minutes",
]


def describe(events):
    count = len(events)
    if not count:
        raise ValueError("В окне нет событий")
    kinds = Counter(row["event"] for row in events)
    return {
        "events": count,
        "denied": kinds["denied"],
        "setpoint": kinds["setpoint"],
        "ack": kinds["ack"],
        "engineer_share": sum(row["role"] == "engineer" for row in events) / count,
        "denied_share": kinds["denied"] / count,
        "setpoint_share": kinds["setpoint"] / count,
        "active_minutes": len({int(row["second"]) // 60 for row in events}),
    }


def threshold(features):
    return features["denied"] >= 4
