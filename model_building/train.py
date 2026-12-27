
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

TARGET = "ProdTaken"


def train_and_evaluate(artifact_dir, model_path, tracking_uri):

    artifact_dir = Path(artifact_dir)
    model_path = Path(model_path)

    # --------------------------------------------------------
    # 1. LOAD TRAIN AND TEST DATA
    # --------------------------------------------------------

    train = pd.read_csv(artifact_dir / "train.csv")
    test = pd.read_csv(artifact_dir / "test.csv")

    if TARGET not in train.columns or TARGET not in test.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    if y_train.nunique() < 2:
        raise ValueError("Training data must contain both target classes.")

    print("Training shape:", train.shape)
    print("Testing shape:", test.shape)

    # --------------------------------------------------------
    # 2. IDENTIFY FEATURE TYPES
    # --------------------------------------------------------

    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    print("\nNumerical Features:", numeric_features)
    print("Categorical Features:", categorical_features)

    # --------------------------------------------------------
    # 3. NUMERICAL PREPROCESSING
    # --------------------------------------------------------

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # --------------------------------------------------------
    # 4. CATEGORICAL PREPROCESSING
    # --------------------------------------------------------

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # --------------------------------------------------------
    # 5. COMBINE PREPROCESSING
    # --------------------------------------------------------

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # --------------------------------------------------------
    # 6. RANDOM FOREST CLASSIFIER
    # --------------------------------------------------------

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    # --------------------------------------------------------
    # 7. HYPERPARAMETER TUNING
    # --------------------------------------------------------

    param_grid = {
        "classifier__n_estimators": [150, 250],
        "classifier__max_depth": [None, 10, 12],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    # --------------------------------------------------------
    # 8. MLFLOW EXPERIMENT TRACKING
    # --------------------------------------------------------

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(
        "VisitWithUs-Wellness-Purchase"
    )

    with mlflow.start_run(
        run_name="RandomForest-GridSearch"
    ) as run:

        # Train model
        print("\nStarting Hyperparameter Tuning...")

        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        # ----------------------------------------------------
        # 9. MODEL PREDICTION
        # ----------------------------------------------------

        y_pred = best_model.predict(X_test)

        y_prob = best_model.predict_proba(X_test)[:, 1]

        # ----------------------------------------------------
        # 10. EVALUATION METRICS
        # ----------------------------------------------------

        metrics = {
            "accuracy": float(
                accuracy_score(y_test, y_pred)
            ),

            "precision": float(
                precision_score(
                    y_test, y_pred, zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_test, y_pred, zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_test, y_pred, zero_division=0
                )
            ),

            "roc_auc": float(
                roc_auc_score(y_test, y_prob)
            )
        }

        # ----------------------------------------------------
        # 11. LOG PARAMETERS AND METRICS
        # ----------------------------------------------------

        mlflow.log_params({
            str(k): str(v)
            for k, v in search.best_params_.items()
        })

        mlflow.log_param(
            "model_type",
            "RandomForestClassifier"
        )

        mlflow.log_param(
            "cross_validation",
            "StratifiedKFold-3"
        )

        mlflow.log_metric(
            "best_cv_f1",
            float(search.best_score_)
        )

        mlflow.log_metrics(metrics)

        # ----------------------------------------------------
        # 12. SAVE TRAINED MODEL
        # ----------------------------------------------------

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(best_model, model_path)

        mlflow.log_artifact(str(model_path))

        # ----------------------------------------------------
        # 13. SAVE EXPERIMENT RESULTS
        # ----------------------------------------------------

        results = {
            "model": "RandomForestClassifier",

            "best_parameters": {
                k: (None if v is None else v)
                for k, v in search.best_params_.items()
            },

            "best_cv_f1": float(search.best_score_),

            "test_metrics": metrics,

            "classification_report": classification_report(
                y_test,
                y_pred,
                zero_division=0,
                output_dict=True
            )
        }

        results_path = (
            artifact_dir / "experiment_results.json"
        )

        with open(results_path, "w") as f:
            json.dump(results, f, indent=4)

        mlflow.log_artifact(str(results_path))

        run_id = run.info.run_id

        # ----------------------------------------------------
        # 14. DISPLAY RESULTS
        # ----------------------------------------------------

        print("\nBest Parameters:")
        print(search.best_params_)

        print("\nBest Cross-Validation F1 Score:")
        print(search.best_score_)

        print("\nTest Evaluation Metrics:")
        print(json.dumps(metrics, indent=4))

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                y_pred,
                zero_division=0
            )
        )

        print("\nMLflow Run ID:", run_id)

    return best_model, metrics, search.best_params_, y_test, y_pred


# ============================================================
# 15. EXECUTION FROM COMMAND LINE
# ============================================================

if __name__ == "__main__":

    root = Path(__file__).resolve().parents[1]

    train_and_evaluate(
        root / "artifacts",
        root / "deployment" / "wellness_purchase_model.joblib",
        f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    )
