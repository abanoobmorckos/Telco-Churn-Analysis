"""Train and compare churn models.

Usage:  python src/model.py   (after src/clean_data.py)
Writes: reports/model_metrics.csv, reports/top_drivers.csv, reports/figures/07-08_*.png,
        models/churn_logreg.joblib
"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "telco_clean.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

SEED = 42
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Partner", "Dependents",
           "PhoneService", "PaperlessBilling"]
CATEGORICAL = ["gender", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
               "PaymentMethod"]


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("prep", preprocessor()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "Logistic Regression (balanced)": Pipeline([
            ("prep", preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "Random Forest (balanced)": Pipeline([
            ("prep", preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           class_weight="balanced_subsample",
                                           random_state=SEED, n_jobs=-1)),
        ]),
    }


def evaluate(name, model, X_train, y_train, X_test, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "model": name,
        "cv_roc_auc_mean": cv_auc.mean(),
        "cv_roc_auc_std": cv_auc.std(),
        "test_roc_auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def top_drivers(model, n=10):
    names = model.named_steps["prep"].get_feature_names_out()
    names = [x.split("__", 1)[1] for x in names]
    coefs = model.named_steps["clf"].coef_[0]
    drivers = pd.DataFrame({"feature": names, "coefficient": coefs})
    # Odds ratio for a one-unit change: one standard deviation for numeric columns,
    # being in that category (vs. not) for one-hot columns
    drivers["odds_ratio"] = np.exp(drivers["coefficient"]).round(3)
    drivers["direction"] = drivers["coefficient"].map(lambda c: "raises churn" if c > 0 else "lowers churn")
    drivers = drivers.reindex(drivers["coefficient"].abs().sort_values(ascending=False).index)
    return drivers.head(n).round({"coefficient": 3})


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(CLEAN_PATH)
    X = df[NUMERIC + CATEGORICAL]
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"train: {len(X_train):,} rows (churn {y_train.mean():.1%}), "
          f"test: {len(X_test):,} rows (churn {y_test.mean():.1%})")

    models = build_models()
    results = pd.DataFrame([evaluate(name, m, X_train, y_train, X_test, y_test)
                            for name, m in models.items()])
    results.round(3).to_csv(REPORTS / "model_metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(results.round(3).to_string(index=False))

    final = models["Logistic Regression (balanced)"]
    drivers = top_drivers(final)
    drivers.to_csv(REPORTS / "top_drivers.csv", index=False)
    print(drivers.to_string(index=False))
    joblib.dump(final, MODELS / "churn_logreg.joblib")

    # Confusion matrix of the final model
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(final, X_test, y_test, display_labels=["Stayed", "Churned"],
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title("Logistic Regression (balanced)\nconfusion matrix, test set")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # ROC curves of all models
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_title("ROC curves, test set")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "08_roc_curves.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
