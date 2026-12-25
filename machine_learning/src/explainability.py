
# Explainability functions for saved machine learning models

import joblib
import pandas as pd
import numpy as np
import shap

from pathlib import Path

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer

from machine_learning.src.data_preparation import load_and_split_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_PATH = PROJECT_ROOT / "saved_models"

SAMPLE_SIZE = 100
BACKGROUND_SIZE = 30
TOP_FEATURES = 5


def load_model(model_name):
    model_path = MODELS_PATH / f"{model_name}.joblib"
    return joblib.load(model_path)


def get_dropout_class_info(model):
    classifier = model.named_steps["classifier"]
    classes = list(classifier.classes_)

    if "Dropout" in classes:
        dropout_class = "Dropout"
    elif 1 in classes:
        dropout_class = 1
    else:
        raise ValueError("Dropout class was not found in the model.")

    dropout_index = classes.index(dropout_class)

    return dropout_class, dropout_index


def get_dropout_explainer(model):

    X_train, X_test, y_train, y_test = load_and_split_data()

    background = X_train.sample(
        n=min(BACKGROUND_SIZE, len(X_train)),
        random_state=42
    )

    dropout_class, dropout_index = get_dropout_class_info(model)

    def predict_dropout_probability(data):
        probabilities = model.predict_proba(data)
        return probabilities[:, dropout_index]

    masker = shap.maskers.Independent(background)

    explainer = shap.PermutationExplainer(
        predict_dropout_probability,
        masker
    )

    return explainer, X_test, predict_dropout_probability


def get_shap_values(model_name, sample_size=SAMPLE_SIZE):

    model = load_model(model_name)

    explainer, X_test, predict_function = get_dropout_explainer(model)

    X_sample = X_test.iloc[:sample_size].copy()

    shap_values = explainer(
        X_sample,
        max_evals=2 * X_sample.shape[1] + 1
    )

    return X_sample, shap_values


def get_shap_importance(model_name):

    X_sample, shap_values = get_shap_values(model_name)

    values = shap_values.values

    importance_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Importance": np.abs(values).mean(axis=0),
        "Mean SHAP": values.mean(axis=0)
    })

    importance_df["Direction"] = importance_df["Mean SHAP"].apply(
        lambda value:
            "Increases Dropout probability"
            if value > 0
            else "Decreases Dropout probability"
            if value < 0
            else "No average effect"
    )

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    return importance_df.head(TOP_FEATURES).reset_index(drop=True)


def get_shap_interpretation(model_name):

    importance_df = get_shap_importance(model_name)

    model = load_model(model_name)
    classifier = model.named_steps["classifier"]

    dropout_class, _ = get_dropout_class_info(model)

    lines = [
        f"Model: {model_name.replace('_', ' ').title()}",
        f"Target class: {dropout_class}",
        "",
        "SHAP Interpretation:",
        "The following features have the highest average impact "
        "on the model's predicted Dropout probability:",
        ""
    ]

    for _, row in importance_df.iterrows():

        direction = row["Direction"]

        lines.append(
            f"- {row['Feature']}: {direction}. "
            f"Mean absolute SHAP value = "
            f"{row['Importance']:.5f}."
        )

    positive_count = (
        importance_df["Mean SHAP"] > 0
    ).sum()

    negative_count = (
        importance_df["Mean SHAP"] < 0
    ).sum()

    lines.extend([
        "",
        f"Among the top {len(importance_df)} features, "
        f"{positive_count} have a positive average SHAP effect "
        f"and {negative_count} have a negative average SHAP effect.",
        "",
        "Note: SHAP describes the model's behavior, not causal "
        "relationships. The average direction may differ from "
        "the effect on an individual student."
    ])

    return "\n".join(lines)


def get_permutation_importance(model_name):

    model = load_model(model_name)

    X_train, X_test, y_train, y_test = load_and_split_data()

    X_sample = X_test.iloc[:SAMPLE_SIZE]
    y_sample = y_test.iloc[:SAMPLE_SIZE].copy()

    dropout_class, _ = get_dropout_class_info(model)
    classifier = model.named_steps["classifier"]

    # Match target labels to the model's training labels.
    if 1 in list(classifier.classes_):
        y_sample = y_sample.map({
            "Non-Dropout": 0,
            "Dropout": 1
        })
        positive_class = 1
    else:
        positive_class = "Dropout"

    dropout_scorer = make_scorer(
        f1_score,
        pos_label=positive_class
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

    return importance_df.head(TOP_FEATURES).reset_index(drop=True)


def get_local_explanation(model_name, student_data):

    model = load_model(model_name)

    explainer, _, predict_function = get_dropout_explainer(model)

    shap_values = explainer(
        student_data,
        max_evals=2 * student_data.shape[1] + 1
    )

    values = shap_values.values[0]

    explanation_df = pd.DataFrame({
        "Feature": student_data.columns,
        "Student Value": student_data.iloc[0].values,
        "Impact": values
    })

    explanation_df["Direction"] = explanation_df["Impact"].apply(
        lambda value:
            "Increases Dropout probability"
            if value > 0
            else "Decreases Dropout probability"
            if value < 0
            else "No effect"
    )

    explanation_df["Absolute Impact"] = explanation_df["Impact"].abs()

    explanation_df = explanation_df.sort_values(
        by="Absolute Impact",
        ascending=False
    )

    return explanation_df.head(TOP_FEATURES).reset_index(drop=True)

def get_shap_analysis(model_name):

    X_sample, shap_values = get_shap_values(model_name)

    values = shap_values.values

    importance_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Importance": np.abs(values).mean(axis=0),
        "Mean SHAP": values.mean(axis=0)
    })

    importance_df["Direction"] = importance_df["Mean SHAP"].apply(
        lambda value:
            "Increases Dropout probability" if value > 0
            else "Decreases Dropout probability" if value < 0
            else "No average effect"
    )

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(TOP_FEATURES).reset_index(drop=True)

    positive = (importance_df["Mean SHAP"] > 0).sum()
    negative = (importance_df["Mean SHAP"] < 0).sum()

    interpretation = [
        f"Model: {model_name.replace('_', ' ').title()}",
        "Target: Dropout",
        "",
        "Interpretation:",
        "The following features have the highest average impact "
        "on the model's predicted Dropout probability:",
        ""
    ]

    for _, row in importance_df.iterrows():
        interpretation.append(
            f"- {row['Feature']}: {row['Direction']}. "
            f"Mean absolute SHAP value: {row['Importance']:.5f}."
        )

    interpretation.extend([
        "",
        f"{positive} of the top features have a positive average "
        f"SHAP contribution, while {negative} have a negative "
        "average contribution.",
        "",
        "SHAP explains model behavior, not causation. "
        "The direction represents the average contribution "
        "across the evaluated sample and may differ for an "
        "individual student."
    ])

    return importance_df, "\n".join(interpretation)
