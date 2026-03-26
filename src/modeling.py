from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance


@dataclass
class TrainedModels:
    logistic: Pipeline
    boosting: Pipeline
    feature_columns: List[str]
    metrics_by_year: pd.DataFrame
    feature_importance: pd.DataFrame



def build_model_pipelines(feature_columns: List[str]) -> Dict[str, Pipeline]:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    pre = ColumnTransformer([
        ("num", numeric_pipe, feature_columns),
    ], remainder="drop")

    logistic = Pipeline([
        ("prep", pre),
        ("model", LogisticRegression(max_iter=5000, C=0.7)),
    ])
    boosting = Pipeline([
        ("prep", pre),
        ("model", GradientBoostingClassifier(random_state=42)),
    ])
    return {"logistic": logistic, "boosting": boosting}



def walk_forward_validation(games: pd.DataFrame, feature_columns: List[str], first_test_year: int | None = None) -> pd.DataFrame:
    years = sorted(games["YEAR"].unique())
    if first_test_year is None:
        first_test_year = max(min(years) + 3, years[0] + 1)

    rows = []
    for year in years:
        if year < first_test_year:
            continue
        train = games[games["YEAR"] < year].copy()
        test = games[games["YEAR"] == year].copy()
        if train.empty or test.empty:
            continue

        models = build_model_pipelines(feature_columns)
        X_train = train[feature_columns]
        y_train = train["TEAM_A_WIN"]
        X_test = test[feature_columns]
        y_test = test["TEAM_A_WIN"]

        for name, pipe in models.items():
            pipe.fit(X_train, y_train)
            proba = pipe.predict_proba(X_test)[:, 1]
            pred = (proba >= 0.5).astype(int)
            try:
                auc = roc_auc_score(y_test, proba)
            except ValueError:
                auc = np.nan
            rows.append(
                {
                    "year": year,
                    "model": name,
                    "log_loss": log_loss(y_test, proba, labels=[0, 1]),
                    "brier": brier_score_loss(y_test, proba),
                    "accuracy": accuracy_score(y_test, pred),
                    "auc": auc,
                    "n_games": len(test),
                }
            )
    return pd.DataFrame(rows)



def fit_final_models(games: pd.DataFrame, feature_columns: List[str]) -> TrainedModels:
    metrics_by_year = walk_forward_validation(games, feature_columns)

    X = games[feature_columns]
    y = games["TEAM_A_WIN"]
    models = build_model_pipelines(feature_columns)
    for pipe in models.values():
        pipe.fit(X, y)

    feature_importance = compute_feature_importance(models["boosting"], X, y, feature_columns)
    return TrainedModels(
        logistic=models["logistic"],
        boosting=models["boosting"],
        feature_columns=feature_columns,
        metrics_by_year=metrics_by_year,
        feature_importance=feature_importance,
    )



def ensemble_predict_proba(trained: TrainedModels, X: pd.DataFrame, logistic_weight: float = 0.4, boosting_weight: float = 0.6) -> np.ndarray:
    p1 = trained.logistic.predict_proba(X[trained.feature_columns])[:, 1]
    p2 = trained.boosting.predict_proba(X[trained.feature_columns])[:, 1]
    return logistic_weight * p1 + boosting_weight * p2



def compute_feature_importance(boosting_pipe: Pipeline, X: pd.DataFrame, y: pd.Series, feature_columns: List[str]) -> pd.DataFrame:
    result = permutation_importance(boosting_pipe, X[feature_columns], y, n_repeats=5, random_state=42, scoring="neg_log_loss")
    imp = pd.DataFrame({
        "feature": feature_columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    return imp



def save_model_outputs(trained: TrainedModels, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trained.metrics_by_year.to_csv(output_dir / "model_metrics_by_year.csv", index=False)
    trained.feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    summary = {
        "feature_columns": trained.feature_columns,
        "avg_metrics": trained.metrics_by_year.groupby("model")[["log_loss", "brier", "accuracy", "auc"]].mean().round(4).to_dict(orient="index")
        if not trained.metrics_by_year.empty else {},
    }
    (output_dir / "model_summary.json").write_text(json.dumps(summary, indent=2))
