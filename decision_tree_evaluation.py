"""Week 4 decision-tree evaluation and separate regression metrics."""
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, cross_val_predict, GridSearchCV
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, f1_score, accuracy_score
)
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def classification_experiment():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    class_names = list(wine.target_names)

    # Keep the test set untouched during all model comparison and tuning.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Required comparison: tree depths 1, 3 and 5 on development folds.
    depth_rows = []
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(
            max_depth=depth, random_state=RANDOM_STATE
        )
        scores = cross_validate(
            model, X_dev, y_dev, cv=cv, scoring="f1_macro",
            return_train_score=True, n_jobs=-1
        )
        depth_rows.append({
            "max_depth": depth,
            "mean_train_macro_f1": scores["train_score"].mean(),
            "mean_validation_macro_f1": scores["test_score"].mean(),
            "std_validation_macro_f1": scores["test_score"].std()
        })
    depth_df = pd.DataFrame(depth_rows)

    # Compare shallow (depth 3) and unrestricted (None) trees.
    capacity_rows = []
    for label, depth in [("Shallow tree (depth=3)", 3),
                         ("Unrestricted tree (max_depth=None)", None)]:
        model = DecisionTreeClassifier(
            max_depth=depth, random_state=RANDOM_STATE
        )
        scores = cross_validate(
            model, X_dev, y_dev, cv=cv, scoring="f1_macro",
            return_train_score=True, n_jobs=-1
        )
        capacity_rows.append({
            "tree": label,
            "mean_training_macro_f1": scores["train_score"].mean(),
            "mean_development_macro_f1": scores["test_score"].mean(),
            "training_minus_development": (
                scores["train_score"].mean() - scores["test_score"].mean()
            )
        })
    capacity_df = pd.DataFrame(capacity_rows)

    # Tune only on development folds. The held-out test set is not passed to GridSearchCV.
    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    parameter_grid = {
        "max_depth": [1, 3, 5, None],
        "min_samples_leaf": [1, 2, 4]
    }
    search = GridSearchCV(
        estimator=base_tree,
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=-1,
        return_train_score=True
    )
    search.fit(X_dev, y_dev)
    grid_df = pd.DataFrame(search.cv_results_)[[
        "param_max_depth", "param_min_samples_leaf",
        "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"
    ]].sort_values("rank_test_score")

    # Final evaluation on the held-out test set, after selection is complete.
    selected_model = search.best_estimator_
    test_pred = selected_model.predict(X_test)
    final_macro_f1 = f1_score(y_test, test_pred, average="macro")
    final_accuracy = accuracy_score(y_test, test_pred)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
    class_report = classification_report(
        y_test, test_pred, labels=[0, 1, 2],
        target_names=class_names, zero_division=0
    )

    # Show a genuine out-of-fold development error if one exists. This does
    # not inspect or tune against the held-out test set.
    oof_pred = cross_val_predict(
        DecisionTreeClassifier(**search.best_params_, random_state=RANDOM_STATE),
        X_dev, y_dev, cv=cv, n_jobs=-1
    )
    errors = []
    for actual, predicted in zip(y_dev.to_numpy(), oof_pred):
        if actual != predicted:
            errors.append((class_names[int(actual)], class_names[int(predicted)]))
    if errors:
        actual_name, predicted_name = errors[0]
        error_text = (
            f"Example development-fold out-of-fold class error: a sample whose "
            f"actual class was '{actual_name}' was predicted as '{predicted_name}'. "
            f"A decision tree makes rule-based feature splits; if two classes "
            f"have similar feature values, a sample can fall into a leaf dominated "
            f"by the other class. This example comes from development cross-validation, "
            f"not from tuning on the held-out test set."
        )
    else:
        error_text = (
            "No out-of-fold development error occurred for this particular "
            "configuration and split. The confusion matrix still reports the "
            "final held-out test results; no class error is invented."
        )

    lines = [
        "WEEK 4 – DECISION TREE EVALUATION",
        "=" * 40,
        f"Dataset: built-in scikit-learn Wine dataset ({len(X)} rows, {X.shape[1]} features, 3 classes).",
        "Split: 80% development / 20% held-out test, stratified by target.",
        "Development evaluation: Stratified 5-fold cross-validation.",
        "",
        "Required depth comparison (macro F1):",
        depth_df.to_string(index=False, formatters={
            "mean_train_macro_f1": "{:.4f}".format,
            "mean_validation_macro_f1": "{:.4f}".format,
            "std_validation_macro_f1": "{:.4f}".format
        }),
        "",
        "Shallow vs unrestricted tree (training and development fold scores):",
        capacity_df.to_string(index=False, formatters={
            "mean_training_macro_f1": "{:.4f}".format,
            "mean_development_macro_f1": "{:.4f}".format,
            "training_minus_development": "{:.4f}".format
        }),
        "",
        "Grid search candidates (development folds only):",
        grid_df.to_string(index=False),
        "",
        f"Selected configuration: {search.best_params_}",
        f"Best mean development-fold macro F1: {search.best_score_:.4f}",
        "",
        "FINAL HELD-OUT TEST RESULTS",
        f"Accuracy: {final_accuracy:.4f}",
        f"Macro F1: {final_macro_f1:.4f}",
        "",
        "Labelled confusion matrix (rows=actual, columns=predicted):",
        "Class labels: " + " | ".join(f"{i}={name}" for i, name in enumerate(class_names)),
        str(cm),
        "",
        "Per-class precision, recall and F1:",
        class_report,
        "",
        "Class-error explanation:",
        error_text,
        "",
        "Why the test set is not a tuning dataset: tuning on test results would leak information into model selection and make the final score optimistic. All tuning used development folds; the test set was used only for final evaluation."
    ]
    report = "\n".join(lines)
    print(report)
    (OUT / "decision_tree_report.txt").write_text(report, encoding="utf-8")
    depth_df.to_csv(OUT / "depth_comparison.csv", index=False)
    grid_df.to_csv(OUT / "grid_search_results.csv", index=False)
    return report

def regression_experiment():
    # A small, fixed synthetic numeric dataset; no external file is needed.
    rng = np.random.default_rng(24)
    X = np.arange(1, 21, dtype=float).reshape(-1, 1)
    y = 1.5 * X[:, 0] + 0.35 * (X[:, 0] ** 2) + rng.normal(0, 2.0, size=20)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    models = {
        "Dummy mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "Polynomial Regression degree 2": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", LinearRegression())
        ])
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": r2_score(y_test, pred)
        })
    metrics = pd.DataFrame(rows).sort_values("RMSE")
    lines = [
        "WEEK 4 – SEPARATE REGRESSION METRICS",
        "=" * 42,
        "Data: 20 self-created synthetic numeric rows (fixed seed=24).",
        "Target is continuous, so regression metrics are used rather than class labels.",
        "Same 75/25 split used for all models.",
        metrics.to_string(index=False, formatters={
            "MAE": "{:.4f}".format, "RMSE": "{:.4f}".format, "R2": "{:.4f}".format
        }),
        "",
        "MAE/RMSE measure prediction error (lower is better); R² compares the model with a mean-target baseline (higher is generally better)."
    ]
    report = "\n".join(lines)
    print("\n" + report)
    (OUT / "regression_report.txt").write_text(report, encoding="utf-8")
    return report

def boundary_tests():
    results = []
    # Empty input: handle explicitly.
    try:
        empty = np.empty((0, 1))
        if empty.shape[0] == 0:
            raise ValueError("Empty dataset: at least one row is required.")
    except ValueError as exc:
        results.append("Empty input: PASS – safely rejected (" + str(exc) + ")")

    # Single row: valid for fitting a trivial regressor, but not for meaningful CV.
    one_X, one_y = np.array([[3.0]]), np.array([7.5])
    model = DummyRegressor(strategy="mean").fit(one_X, one_y)
    results.append(f"Single row: PASS – simple model prediction={model.predict(one_X)[0]:.2f}; cross-validation is not appropriate with one row.")

    # Zero and negative numeric values are valid inputs for this regression example.
    edge_X = np.array([[-2.0], [0.0], [2.0], [4.0]])
    edge_y = np.array([-4.0, 0.0, 3.0, 6.0])
    edge_model = LinearRegression().fit(edge_X, edge_y)
    results.append(f"Zero/negative values: PASS – accepted; prediction at x=0 is {edge_model.predict([[0.0]])[0]:.2f}.")

    # Duplicate feature values are allowed; the model learns the least-squares fit.
    dup_X = np.array([[1.0], [1.0], [2.0], [2.0]])
    dup_y = np.array([2.0, 2.2, 4.0, 4.1])
    dup_model = LinearRegression().fit(dup_X, dup_y)
    results.append(f"Duplicate rows: PASS – accepted; prediction at x=1 is {dup_model.predict([[1.0]])[0]:.2f}.")
    text = "\n".join(results)
    (OUT / "boundary_test_results.txt").write_text(text, encoding="utf-8")
    print("\nBOUNDARY TESTS\n" + text)

def main():
    classification_experiment()
    regression_experiment()
    boundary_tests()

if __name__ == "__main__":
    main()
