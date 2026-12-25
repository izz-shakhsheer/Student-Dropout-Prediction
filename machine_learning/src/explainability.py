
# Explainability functions for saved machine learning models

import joblib
import pandas as pd
import shap

from pathlib import Path
from scipy.sparse import issparse

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

from data_preparation import load_and_split_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_PATH = PROJECT_ROOT / "saved_models"

SAMPLE_SIZE = 100


def load_model(model_name):
    model_path = MODELS_PATH / f"{model_name}.joblib"
    return joblib.load(model_path)


def get_shap_importance(model_name):

    model = load_model(model_name)

    X_train, X_test, y_train, y_test = load_and_split_data()
    X_sample = X_test.iloc[:SAMPLE_SIZE]

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample)

    if issparse(X_transformed):
        X_transformed = X_transformed.toarray()

    X_transformed = X_transformed.astype("float64")

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer(X_transformed)

    dropout_index = list(classifier.classes_).index("Dropout")
    values = shap_values.values[:, :, dropout_index]

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": abs(values).mean(axis=0)
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    return importance_df.head(15)


def get_permutation_importance(model_name):

    model = load_model(model_name)

    X_train, X_test, y_train, y_test = load_and_split_data()

    X_sample = X_test.iloc[:SAMPLE_SIZE]
    y_sample = y_test.iloc[:SAMPLE_SIZE]

    dropout_scorer = make_scorer(
        f1_score,
        pos_label="Dropout"
    )

    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring=dropout_scorer,
        n_repeats=3,
        random_state=42,
        n_jobs=1
    )

    importance_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Importance": result.importances_mean,
        "Std": result.importances_std
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    return importance_df.head(15)
