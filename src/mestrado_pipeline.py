from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


@dataclass
class ExperimentConfig:
    dataset_paths: List[Path]
    target_column: str
    random_state: int = 42
    reject_threshold: float = 0.60


def build_model_pool(size: int = 10) -> Dict[str, ClassifierMixin]:
    """Cria um conjunto de 10 ou 20 modelos base para comparação."""
    all_models: Dict[str, ClassifierMixin] = {
        "logreg_l2": LogisticRegression(max_iter=500),
        "logreg_l1": LogisticRegression(max_iter=500, penalty="l1", solver="liblinear"),
        "rf_200": RandomForestClassifier(n_estimators=200, random_state=42),
        "extra_trees": ExtraTreesClassifier(n_estimators=250, random_state=42),
        "knn_5": KNeighborsClassifier(n_neighbors=5),
        "knn_11": KNeighborsClassifier(n_neighbors=11),
        "gaussian_nb": GaussianNB(),
        "bernoulli_nb": BernoulliNB(),
        "complement_nb": ComplementNB(),
        "dt_gini": DecisionTreeClassifier(random_state=42),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=42),
        "mlp_small": MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42),
        "mlp_mid": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42),
        "sgd_hinge": SGDClassifier(loss="hinge", random_state=42),
        "sgd_log": SGDClassifier(loss="log_loss", random_state=42),
        "linear_svc": LinearSVC(random_state=42),
        "rf_balanced": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ),
        "rf_shallow": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42
        ),
        "logreg_balanced": LogisticRegression(max_iter=500, class_weight="balanced"),
        "knn_distance": KNeighborsClassifier(n_neighbors=9, weights="distance"),
    }

    if size not in (10, 20):
        raise ValueError("Escolha size=10 ou size=20")

    selected_keys = list(all_models.keys())[:size]
    return {key: all_models[key] for key in selected_keys}


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )


def probability_output(model: ClassifierMixin, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)

    if hasattr(model, "decision_function"):
        logits = model.decision_function(x)
        if logits.ndim == 1:
            logits = np.vstack([-logits, logits]).T
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    preds = model.predict(x)
    classes = np.unique(preds)
    out = np.zeros((len(preds), len(classes)))
    for idx, cls in enumerate(classes):
        out[:, idx] = (preds == cls).astype(float)
    return out


def apply_reject_option(
    probabilities: np.ndarray, classes: Sequence[str], threshold: float
) -> Tuple[np.ndarray, float]:
    confidence = probabilities.max(axis=1)
    labels = np.array(classes)[probabilities.argmax(axis=1)].astype(object)
    rejected_mask = confidence < threshold
    labels[rejected_mask] = "REJECT"
    reject_rate = rejected_mask.mean()
    return labels, reject_rate


def majority_vote(predictions: List[np.ndarray]) -> np.ndarray:
    stacked = np.vstack(predictions).T
    voted = []
    for row in stacked:
        values, counts = np.unique(row, return_counts=True)
        voted.append(values[np.argmax(counts)])
    return np.array(voted)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    accepted_mask = y_pred != "REJECT"
    if accepted_mask.sum() == 0:
        return {"accuracy": 0.0, "f1_macro": 0.0}

    y_true_accepted = y_true[accepted_mask]
    y_pred_accepted = y_pred[accepted_mask]
    return {
        "accuracy": float(accuracy_score(y_true_accepted, y_pred_accepted)),
        "f1_macro": float(f1_score(y_true_accepted, y_pred_accepted, average="macro")),
    }


def run_single_dataset(
    dataset_path: Path,
    target_column: str,
    model_pool_size: int,
    reject_threshold: float,
    random_state: int,
) -> Dict[str, Dict[str, float]]:
    df = pd.read_csv(dataset_path)
    if target_column not in df.columns:
        raise ValueError(f"Coluna alvo '{target_column}' não existe em {dataset_path}")

    x = df.drop(columns=[target_column])
    y = df[target_column].astype(str).values

    x_train, x_tmp, y_train, y_tmp = train_test_split(
        x, y, test_size=0.4, random_state=random_state, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=0.5, random_state=random_state, stratify=y_tmp
    )

    preprocessor = build_preprocessor(x)
    x_train_t = preprocessor.fit_transform(x_train)
    x_val_t = preprocessor.transform(x_val)
    x_test_t = preprocessor.transform(x_test)

    models = build_model_pool(model_pool_size)
    fitted_models: Dict[str, ClassifierMixin] = {}
    val_accuracies: Dict[str, float] = {}

    for name, model in models.items():
        fitted = clone(model)
        fitted.fit(x_train_t, y_train)
        fitted_models[name] = fitted
        val_accuracies[name] = accuracy_score(y_val, fitted.predict(x_val_t))

    results: Dict[str, Dict[str, float]] = {}

    for name, model in fitted_models.items():
        proba = probability_output(model, x_test_t)
        pred_reject, reject_rate = apply_reject_option(
            proba, classes=model.classes_, threshold=reject_threshold
        )
        metrics = evaluate(y_test, pred_reject)
        metrics["reject_rate"] = float(reject_rate)
        results[f"individual::{name}"] = metrics

    # Ensemble simples: média das probabilidades
    probas = [probability_output(model, x_test_t) for model in fitted_models.values()]
    simple_ensemble_proba = np.mean(np.stack(probas, axis=0), axis=0)
    simple_pred, simple_reject = apply_reject_option(
        simple_ensemble_proba,
        classes=next(iter(fitted_models.values())).classes_,
        threshold=reject_threshold,
    )
    simple_metrics = evaluate(y_test, simple_pred)
    simple_metrics["reject_rate"] = float(simple_reject)
    results["ensemble_simples"] = simple_metrics

    # Combinação majoritária
    indiv_predictions = [model.predict(x_test_t) for model in fitted_models.values()]
    majority_pred = majority_vote(indiv_predictions)
    majority_confidence = np.mean(
        [pred == majority_pred for pred in indiv_predictions], axis=0
    )
    majority_pred_with_reject = majority_pred.astype(object)
    majority_pred_with_reject[majority_confidence < reject_threshold] = "REJECT"
    majority_metrics = evaluate(y_test, majority_pred_with_reject)
    majority_metrics["reject_rate"] = float((majority_confidence < reject_threshold).mean())
    results["combinacao_majoritaria"] = majority_metrics

    # Plugin (meta-modelo): regressão logística sobre probabilidades no conjunto de validação
    val_meta_features = np.hstack([probability_output(model, x_val_t) for model in fitted_models.values()])
    test_meta_features = np.hstack(
        [probability_output(model, x_test_t) for model in fitted_models.values()]
    )

    plugin = LogisticRegression(max_iter=400)
    plugin.fit(val_meta_features, y_val)
    plugin_proba = plugin.predict_proba(test_meta_features)
    plugin_pred, plugin_reject = apply_reject_option(
        plugin_proba, classes=plugin.classes_, threshold=reject_threshold
    )
    plugin_metrics = evaluate(y_test, plugin_pred)
    plugin_metrics["reject_rate"] = float(plugin_reject)
    results["plugin"] = plugin_metrics

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline inicial para experimentos do mestrado")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Lista com os caminhos dos datasets (idealmente 30 bases)",
    )
    parser.add_argument("--target", required=True, help="Nome da coluna alvo")
    parser.add_argument("--pool-size", type=int, choices=[10, 20], default=10)
    parser.add_argument("--reject-threshold", type=float, default=0.60)
    parser.add_argument("--output", default="results/benchmark.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_paths = [Path(p) for p in args.datasets]

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for path in dataset_paths:
        all_results[path.name] = run_single_dataset(
            dataset_path=path,
            target_column=args.target,
            model_pool_size=args.pool_size,
            reject_threshold=args.reject_threshold,
            random_state=42,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resultados salvos em: {output}")


if __name__ == "__main__":
    main()
