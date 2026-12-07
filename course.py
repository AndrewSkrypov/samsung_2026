from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from journal import FEATURES
from simulate import SEED

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
CONFIG = json.loads((ROOT / "topic.json").read_text(encoding="utf-8"))


def dump_json(data, path):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    windows = pd.read_csv(DATA / "windows.csv", encoding="utf-8-sig")
    raw = pd.read_csv(DATA / "raw.csv", encoding="utf-8-sig")
    if windows["window"].duplicated().any() or set(windows["window"]) != set(raw["window"]):
        raise ValueError("Исходные записи и таблица окон должны иметь одинаковые идентификаторы")
    if set(windows["split"]) != {"train", "test"}:
        raise ValueError("Ожидаются два непересекающихся набора train и test")
    windows["target"] = (windows["scenario"] != "обычное").astype(int)
    cols = ["window", "scenario", "rule", *FEATURES, "target"]
    for part in ("train", "test"):
        windows.loc[windows["split"] == part, cols].to_csv(DATA / f"{part}.csv", index=False)


def scores(y, guess):
    tn, fp, fn, tp = confusion_matrix(y, guess, labels=[0, 1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "f1": float(f1_score(y, guess, zero_division=0)),
        "precision": float(precision_score(y, guess, zero_division=0)),
        "recall": float(recall_score(y, guess, zero_division=0)),
    }


def train():
    OUT.mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment(CONFIG["experiment"])
    df = pd.read_csv(DATA / "train.csv")
    x, y = df[FEATURES], df["target"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    forest = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {"n_estimators": [80, 120], "max_depth": [5, None], "min_samples_leaf": [2, 4, 8]},
        scoring="f1", cv=cv, n_jobs=1,
    )
    with mlflow.start_run(run_name="Сравнение моделей на обучающих окнах") as parent:
        mlflow.log_params({"seed": SEED, "cv_folds": 5, "train_windows": len(df)})
        mlflow.set_tag("train_sha256", sha256(DATA / "train.csv"))
        with mlflow.start_run(run_name="RandomForest + GridSearchCV", nested=True):
            forest.fit(x, y)
            mlflow.log_params(forest.best_params_)
            mlflow.log_metric("cv_f1", forest.best_score_)
            cv_table = pd.DataFrame(forest.cv_results_)
            cv_table[["param_n_estimators", "param_max_depth", "param_min_samples_leaf", "mean_test_score", "std_test_score"]].to_csv(
                OUT / "grid_scores.csv", index=False,
            )
            mlflow.log_artifact(str(OUT / "grid_scores.csv"))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 60, 140, step=20),
                "max_depth": trial.suggest_int("max_depth", 2, 4),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.20, log=True),
            }
            with mlflow.start_run(run_name=f"GBC trial {trial.number}", nested=True):
                value = float(np.mean(cross_val_score(
                    GradientBoostingClassifier(random_state=SEED, **params), x, y,
                    cv=cv, scoring="f1", n_jobs=1,
                )))
                mlflow.log_params(params)
                mlflow.log_metric("cv_f1", value)
            return value

        study.optimize(objective, n_trials=10, n_jobs=1)
        study.trials_dataframe().to_csv(OUT / "optuna_scores.csv", index=False)
        mlflow.log_artifact(str(OUT / "optuna_scores.csv"))
        choices = [
            ("Случайный лес", float(forest.best_score_), forest.best_params_, forest.best_estimator_),
            ("Градиентный бустинг", float(study.best_value), study.best_params,
             GradientBoostingClassifier(random_state=SEED, **study.best_params)),
        ]
        name, score, params, chosen = max(choices, key=lambda item: item[1])
        chosen.fit(x, y)
        joblib.dump(chosen, OUT / "model.joblib", compress=3)
        table = [{"model": label, "cv_f1": s, "params": p} for label, s, p, _ in choices]
        mlflow.log_params({"chosen_family": type(chosen).__name__, **params})
        mlflow.log_metric("chosen_cv_f1", score)
        logged = mlflow.sklearn.log_model(
            chosen, name="model", signature=infer_signature(x, chosen.predict(x)),
            input_example=x.head(3), pip_requirements=["scikit-learn==" + __import__("sklearn").__version__],
        )
        version = mlflow.register_model(logged.model_uri, CONFIG["registry"])
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(CONFIG["registry"], "candidate", version.version)
        registered = mlflow.sklearn.load_model(f"models:/{CONFIG['registry']}@candidate")
        if not np.array_equal(registered.predict(x.head(20)), chosen.predict(x.head(20))):
            raise RuntimeError("Решения модели из реестра расходятся с локальными")
        dump_json({
            "winner": name, "best_cv_f1": score, "candidates": table,
            "model_registry": CONFIG["registry"], "model_version": version.version,
            "run_id": parent.info.run_id, "train_sha256": sha256(DATA / "train.csv"),
        }, OUT / "training.json")


def evaluate():
    df = pd.read_csv(DATA / "test.csv")
    chosen = joblib.load(OUT / "model.joblib")
    guess = chosen.predict(df[FEATURES])
    df["score"] = chosen.predict_proba(df[FEATURES])[:, 1]
    df["alert"] = guess
    df[["window", "scenario", "target", "rule", "score", "alert"]].to_csv(OUT / "predictions.csv", index=False)
    dump_json({
        "n": len(df),
        "rule": scores(df["target"], df["rule"]),
        "model": scores(df["target"], guess),
        "by_scenario": {
            name: {"n": len(group), "rule": int(group["rule"].sum()), "model": int(group["alert"].sum())}
            for name, group in df.groupby("scenario")
        },
        "test_sha256": sha256(DATA / "test.csv"),
    }, OUT / "evaluation.json")


def monitor():
    OUT.mkdir(exist_ok=True)
    vals = pd.read_csv(DATA / "drift.csv", encoding="utf-8-sig")
    column = CONFIG["column"]
    numerical = CONFIG["method"] == "ks"
    definition = (DataDefinition(numerical_columns=[column]) if numerical
                  else DataDefinition(categorical_columns=[column]))
    if numerical:
        vals[column] = vals["value"].astype(float)
    else:
        vals[column] = vals["value"].map({0: "HMI-01", 1: "HMI-02", 2: "HMI-03"})
    reference = Dataset.from_pandas(vals.loc[vals["group"] == "reference", [column]], definition)
    results = {}
    files = ("evidently_control", "evidently_changed")
    for group, file in zip(("control", "changed"), files):
        current = Dataset.from_pandas(vals.loc[vals["group"] == group, [column]], definition)
        snapshot = Report([ValueDrift(column=column, method=CONFIG["method"], threshold=CONFIG["threshold"])]).run(current, reference)
        snapshot.save_html(str(OUT / (file + ".html")))
        record = snapshot.dict()["metrics"][0]
        dump_json(record, OUT / (file + ".json"))
        results[group] = record["value"]
    dump_json(results, OUT / "drift_summary.json")


if __name__ == "__main__":
    commands = {"prepare": prepare, "train": train, "evaluate": evaluate, "monitor": monitor}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=commands)
    args = parser.parse_args()
    commands[args.stage]()
