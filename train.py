"""Train and evaluate credit default models for Nova Bank Credit Risk."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import ENGINEERED_FEATURES, add_features

DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"

FEATURE_LABELS = {
    "person_age": "Age",
    "person_income": "Yearly income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Years employed",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan / income ratio",
    "cb_person_default_on_file": "Previous default",
    "cb_person_cred_hist_length": "Credit history length",
    "interest_burden": "Interest burden",
    "employment_to_age": "Employment / age ratio",
    "credit_history_to_age": "Credit history / age ratio",
}


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    raw_rows = len(raw)

    df = raw.drop_duplicates().copy()
    duplicates_removed = raw_rows - len(df)

    invalid_age_removed = int((df["person_age"] > 100).sum())
    df = df[df["person_age"] <= 100].copy()

    invalid_emp_capped = int((df["person_emp_length"] > 60).sum())
    df.loc[df["person_emp_length"] > 60, "person_emp_length"] = np.nan

    stats = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates_removed,
        "invalid_age_removed": invalid_age_removed,
        "invalid_emp_capped": invalid_emp_capped,
        "clean_rows": len(df),
        "default_rate": float(df["loan_status"].mean()),
    }
    return df, stats


def build_pipeline(clf, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features, validate=False)),
            ("prep", preprocessor),
            ("clf", clf),
        ]
    )


def binary_metrics(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    total_defaults = tp + fn
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": float(fbeta_score(y_true, preds, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "miss_rate": float(fn / total_defaults) if total_defaults else 0.0,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def extract_feature_importance(pipeline: Pipeline, num_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    if hasattr(clf, "feature_importances_"):
        raw_imp = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        raw_imp = np.abs(clf.coef_[0])
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    feature_names = prep.get_feature_names_out()
    grouped: dict[str, float] = {}
    for name, score in zip(feature_names, raw_imp):
        if name.startswith("num__"):
            base = name.removeprefix("num__")
        elif name.startswith("cat__"):
            remainder = name.removeprefix("cat__")
            base = next((c for c in cat_cols if remainder.startswith(f"{c}_")), remainder)
        else:
            base = name
        label = FEATURE_LABELS.get(base, base)
        grouped[label] = grouped.get(label, 0.0) + float(score)

    total = sum(grouped.values()) or 1.0
    imp_df = (
        pd.DataFrame(
            [{"Feature": k, "Importance": v / total} for k, v in grouped.items()]
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df


def downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 250) -> tuple[list[float], list[float]]:
    if len(fpr) <= max_points:
        return fpr.round(5).tolist(), tpr.round(5).tolist()
    idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return fpr[idx].round(5).tolist(), tpr[idx].round(5).tolist()


def main() -> None:
    df, stats = load_and_clean(DATA_PATH)
    X = df.drop(columns="loan_status")
    y = df["loan_status"]

    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols] + list(ENGINEERED_FEATURES)

    # 60% train / 20% validation / 20% test stratified split (after removing duplicates)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )

    stats.update(
        {
            "train_rows": len(X_train),
            "val_rows": len(X_val),
            "test_rows": len(X_test),
            "test_defaults": int(y_test.sum()),
            "test_non_defaults": int((y_test == 0).sum()),
        }
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }

    rows = []
    fitted = {}
    val_aucs = {}
    roc_curves = {}

    for name, clf in candidates.items():
        pipe = build_pipeline(clf, num_cols, cat_cols)
        pipe.fit(X_train, y_train)

        val_probs = pipe.predict_proba(X_val)[:, 1]
        test_probs = pipe.predict_proba(X_test)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probs))
        val_aucs[name] = val_auc

        m_test = binary_metrics(y_test, test_probs, threshold=0.50)
        rows.append(
            {
                "Model": name,
                "Accuracy": m_test["accuracy"],
                "Precision": m_test["precision"],
                "Recall": m_test["recall"],
                "F1": m_test["f1"],
                "ROC-AUC": m_test["roc_auc"],
                "Val ROC-AUC": val_auc,
            }
        )

        fpr, tpr, _ = roc_curve(y_test, test_probs)
        fpr_ds, tpr_ds = downsample_roc(fpr, tpr)
        roc_curves[name] = {"fpr": fpr_ds, "tpr": tpr_ds, "auc": round(m_test["roc_auc"], 4)}
        fitted[name] = (pipe, val_probs, test_probs)

    results = pd.DataFrame(rows).round(4)
    # Select best model strictly using validation ROC-AUC (no test-set leakage)
    best_name = max(val_aucs, key=val_aucs.get)
    best_model, best_val_probs, best_test_probs = fitted[best_name]

    # Sweep thresholds on validation split to pick optimal F2 threshold
    # (F2 weights recall 2x over precision to reduce missed defaulters)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve_rows = []
    for t in grid:
        preds = (best_val_probs >= t).astype(int)
        rec = float(recall_score(y_val, preds, zero_division=0))
        curve_rows.append(
            {
                "Threshold": float(t),
                "Precision": float(precision_score(y_val, preds, zero_division=0)),
                "Recall": rec,
                "F1": float(f1_score(y_val, preds, zero_division=0)),
                "F2": float(fbeta_score(y_val, preds, beta=2, zero_division=0)),
                "Miss rate": 1.0 - rec,
            }
        )
    threshold_curve = pd.DataFrame(curve_rows).round(4)
    best_row = threshold_curve.loc[threshold_curve["F2"].idxmax()]
    chosen_threshold = float(best_row["Threshold"])

    # Evaluate final model on held-out test set at default (0.50) and chosen threshold
    default_metrics = binary_metrics(y_test, best_test_probs, threshold=0.50)
    tuned_metrics = binary_metrics(y_test, best_test_probs, threshold=chosen_threshold)
    cm_default = confusion_matrix(y_test, (best_test_probs >= 0.50).astype(int))
    cm_tuned = confusion_matrix(y_test, (best_test_probs >= chosen_threshold).astype(int))

    low_cutoff = round(chosen_threshold * 0.5, 2)
    risk_bands = {"low_max": low_cutoff, "high_min": chosen_threshold}

    # Test-set actual default rate within each risk band (for transparent UI context)
    band_stats = {
        "Low": {
            "share": float((best_test_probs < low_cutoff).mean()),
            "default_rate": float(y_test[best_test_probs < low_cutoff].mean()) if (best_test_probs < low_cutoff).any() else 0.0,
        },
        "Medium": {
            "share": float(((best_test_probs >= low_cutoff) & (best_test_probs < chosen_threshold)).mean()),
            "default_rate": float(y_test[(best_test_probs >= low_cutoff) & (best_test_probs < chosen_threshold)].mean())
            if ((best_test_probs >= low_cutoff) & (best_test_probs < chosen_threshold)).any()
            else 0.0,
        },
        "High": {
            "share": float((best_test_probs >= chosen_threshold).mean()),
            "default_rate": float(y_test[best_test_probs >= chosen_threshold].mean())
            if (best_test_probs >= chosen_threshold).any()
            else 0.0,
        },
    }

    feat_imp = extract_feature_importance(best_model, num_cols, cat_cols)

    artifact = {
        "model": best_model,
        "name": best_name,
        "threshold": chosen_threshold,
        "default_threshold": 0.50,
        "threshold_strategy": "Max F2 on validation split (recall weighted 2x over precision)",
        "risk_bands": risk_bands,
        "band_stats": band_stats,
        "results": results,
        "best_metrics_default": default_metrics,
        "best_metrics_tuned": tuned_metrics,
        "cm_default": cm_default,
        "cm": cm_tuned,
        "roc_curves": roc_curves,
        "threshold_curve": threshold_curve,
        "feature_importance": feat_imp,
        "dataset_info": stats,
        "feature_columns": list(X.columns),
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)

    print("Data cleaning:", stats)
    print("\nModel comparison (test set @ 0.50 threshold):")
    print(results.to_string(index=False))
    print(f"\nBest model (by validation ROC-AUC): {best_name}")
    print(f"Chosen threshold (validation max F2): {chosen_threshold:.2f}")
    print(
        f"Test @ 0.50 -> Acc: {default_metrics['accuracy']:.4f}, "
        f"Prec: {default_metrics['precision']:.4f}, Rec: {default_metrics['recall']:.4f}, "
        f"F1: {default_metrics['f1']:.4f}, F2: {default_metrics['f2']:.4f}, "
        f"FN: {default_metrics['fn']} ({default_metrics['miss_rate']:.1%} missed), FP: {default_metrics['fp']}"
    )
    print(
        f"Test @ {chosen_threshold:.2f} -> Acc: {tuned_metrics['accuracy']:.4f}, "
        f"Prec: {tuned_metrics['precision']:.4f}, Rec: {tuned_metrics['recall']:.4f}, "
        f"F1: {tuned_metrics['f1']:.4f}, F2: {tuned_metrics['f2']:.4f}, "
        f"FN: {tuned_metrics['fn']} ({tuned_metrics['miss_rate']:.1%} missed), FP: {tuned_metrics['fp']}"
    )
    print("\nFeature importance (aggregated):")
    print(feat_imp.to_string(index=False))
    print("\nRisk bands on test set:", band_stats)


if __name__ == "__main__":
    main()
