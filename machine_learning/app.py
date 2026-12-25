
# Streamlit - Student Dropout Prediction Application

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
# Project Directory
project_root = Path(__file__).resolve().parent

# Dataset Selection
st.sidebar.title("Dataset")

available_datasets = ["data.csv"]

selected_dataset = st.sidebar.selectbox(
    "Select a Dataset:",
    available_datasets
)

# Load Selected Dataset
data_path = project_root / "dataset" / selected_dataset

df = pd.read_csv(data_path, sep=";")
df.columns = df.columns.str.strip()

# Create Binary Target
df["Target_Binary"] = df["Target"].apply(
    lambda x: "Dropout" if x == "Dropout" else "Non-Dropout"
)

# Sidebar Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Section:",
    [
        "Dashboard",
        "Data Exploration",
        "Preprocessing",
        "Model Evaluation",
        "Model Prediction",
        "Feature Importance"
    ]
)

# Main Title
st.title("🎓 Student Dropout Prediction")
st.caption("Interactive Machine Learning System")
st.divider()

# Dashboard
if page == "Dashboard":
    st.header("Dashboard")

    st.header("Dashboard")

    st.write(
        "Welcome to the Student Dropout Prediction System. "
        "This application uses machine learning to predict "
        "student dropout risk."
    )

    # Main Statistics
    total_students = len(df)
    model_features = 30
    required_models = 5

    saved_models_dir = project_root / "saved_models"

    model_names = [
        "naive_bayes",
        "decision_tree",
        "random_forest",
        "svm",
        "xgboost"
    ]

    available_models = sum(
        (saved_models_dir / f"{model}.joblib").exists()
        for model in model_names
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", f"{total_students:,}")
    col2.metric("Model Features", model_features)
    col3.metric("Required Models", required_models)
    col4.metric(
        "Available Models",
        f"{available_models}/{required_models}"
    )

    st.divider()

    # Project Overview
    st.subheader("Project Overview")

    st.write(
        "The goal of this project is to build an interactive "
        "machine learning system that analyzes student data "
        "and predicts whether a student is likely to drop out."
    )

    # Class Distribution
    st.subheader("Student Distribution")

    target_counts = df["Target_Binary"].value_counts()

    col1, col2 = st.columns(2)

    col1.metric(
        "Dropout Students",
        f"{target_counts.get('Dropout', 0):,}"
    )

    col2.metric(
        "Non-Dropout Students",
        f"{target_counts.get('Non-Dropout', 0):,}"
    )

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.pie(
        target_counts,
        labels=target_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.axis("equal")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Machine Learning Models
    st.subheader("Machine Learning Models")

    models = [
        "Naive Bayes",
        "Decision Tree",
        "Random Forest",
        "SVM",
        "XGBoost"
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.write("Models included in this project:")

        for model in models:
            st.write(f"• {model}")

    with col2:
        st.write("Project Progress")
        st.progress(available_models / required_models)
        st.write(
            f"{available_models} out of "
            f"{required_models} models available."
        )

# Data Exploration
elif page == "Data Exploration":

    st.header("Data Exploration")

    # Remove Second Semester Features
    second_sem_columns = [
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)"
    ]

    features_df = df.drop(
        columns=["Target", "Target_Binary"] + second_sem_columns
    )

    # Dataset Statistics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Original Features", "36")
    col3.metric("Model Features", f"{features_df.shape[1]}")

    # Dataset Preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    # Dataset Information
    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.metric("Number of Rows", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])

    # Class Distribution
    st.subheader("Class Distribution")

    target_counts = df["Target_Binary"].value_counts()

    target_percentages = (
        df["Target_Binary"].value_counts(normalize=True) * 100
    )

    distribution_df = pd.DataFrame({
        "Number of Students": target_counts,
        "Percentage (%)": target_percentages.round(2)
    })

    st.dataframe(distribution_df, use_container_width=True)

    # Pie Chart
    fig, ax = plt.subplots(figsize=(6, 4))

    ax.pie(
        target_counts,
        labels=target_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.axis("equal")

    st.pyplot(fig)
    plt.close(fig)

    # Missing Values
    st.subheader("Missing Values")

    missing_count = df.isnull().sum().sum()
    st.metric("Total Missing Values", missing_count)

    missing_df = df.isnull().sum()
    missing_df = missing_df[missing_df > 0]

    if missing_df.empty:
        st.success("No missing values found.")
    else:
        st.dataframe(missing_df, use_container_width=True)

    # Duplicate Rows
    st.subheader("Duplicate Records")

    duplicate_count = df.duplicated().sum()
    st.metric("Total Duplicate Rows", duplicate_count)

    if duplicate_count == 0:
        st.success("No duplicate records found.")
    else:
        st.warning(f"Found {duplicate_count} duplicate records.")

    # Feature Names
    st.subheader("Feature Names")
    st.write(features_df.columns.tolist())

# Preprocessing
elif page == "Preprocessing":

    st.header("Preprocessing")

    st.write(
        "This section explains how the dataset is prepared "
        "before training machine learning models."
    )

    # Feature Categories
    st.subheader("Feature Categories")

    categorical_features = [
        "Marital status", "Application mode", "Course",
        "Previous qualification", "Nacionality",
        "Mother's qualification", "Father's qualification",
        "Mother's occupation", "Father's occupation"
    ]

    binary_features = [
        "Daytime/evening attendance", "Displaced",
        "Educational special needs", "Debtor",
        "Tuition fees up to date", "Gender",
        "Scholarship holder", "International"
    ]

    ordinal_features = ["Application order"]

    numerical_features = [
        col for col in df.drop(
            columns=[
                "Target",
                "Target_Binary",
                "Curricular units 2nd sem (credited)",
                "Curricular units 2nd sem (enrolled)",
                "Curricular units 2nd sem (evaluations)",
                "Curricular units 2nd sem (approved)",
                "Curricular units 2nd sem (grade)",
                "Curricular units 2nd sem (without evaluations)"
            ]
        ).columns
        if col not in categorical_features
        and col not in binary_features
        and col not in ordinal_features
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Categorical Features", len(categorical_features))
    col2.metric("Binary Features", len(binary_features))
    col3.metric("Numerical Features", len(numerical_features))
    col4.metric("Ordinal Features", len(ordinal_features))

    # Categorical Encoding
    st.subheader("Categorical Encoding")
    st.write(
        "OneHotEncoder is used to convert categorical features "
        "into numerical values."
    )

    # Numerical Scaling
    st.subheader("Numerical Scaling")
    st.write(
        "StandardScaler is used to normalize numerical features "
        "so they have a similar scale."
    )

    # Binary Features
    st.subheader("Binary Features")
    st.write(
        "Binary features are passed through without modification."
    )

    # Ordinal Features
    st.subheader("Ordinal Features")
    st.write(
        "Ordinal features are passed through while preserving "
        "their natural order."
    )

    # Missing Values
    st.subheader("Missing Values")
    st.write(
        f"Total missing values in dataset: {df.isnull().sum().sum()}"
    )


# Model Evaluation

elif page == "Model Evaluation":

    st.header("Model Evaluation")

    st.write(
        "This section compares the performance of all five "
        "machine learning models using cross-validation and test results."
    )

    # Load Model Results
    model_files = {
        "Naive Bayes": "naive_bayes_results.csv",
        "Decision Tree": "decision_tree_results.csv",
        "Random Forest": "random_forest_results.csv",
        "SVM": "svm_results.csv",
        "XGBoost": "xgboost_results.csv"
    }

    results_dir = project_root / "results"
    results_list = []

    for model_name, file_name in model_files.items():

        file_path = results_dir / file_name

        if file_path.exists():
            model_df = pd.read_csv(file_path)
            results_list.append(model_df)
        else:
            st.warning(f"Results file not found: {file_name}")

    if results_list:

        results_df = pd.concat(results_list, ignore_index=True)

        # Performance Comparison
        st.subheader("Model Performance Comparison")

        comparison_columns = [
            "Model",
            "CV Accuracy Mean",
            "CV Accuracy Std",
            "CV F1 Mean",
            "CV F1 Std",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "ROC-AUC"
        ]

        comparison_df = results_df[comparison_columns].copy()

        percentage_columns = [
            "CV Accuracy Mean",
            "CV Accuracy Std",
            "CV F1 Mean",
            "CV F1 Std",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "ROC-AUC"
        ]

        comparison_df[percentage_columns] = (
            comparison_df[percentage_columns] * 100
        ).round(2)

        comparison_df = comparison_df.rename(columns={
            "CV Accuracy Mean": "CV Accuracy Mean (%)",
            "CV Accuracy Std": "CV Accuracy Std (%)",
            "CV F1 Mean": "CV F1 Mean (%)",
            "CV F1 Std": "CV F1 Std (%)",
            "Test Accuracy": "Test Accuracy (%)",
            "Test Precision": "Test Precision (%)",
            "Test Recall": "Test Recall (%)",
            "Test F1": "Test F1 (%)",
            "ROC-AUC": "ROC-AUC (%)"
        })

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "CV = 5-Fold Stratified Cross Validation. "
            "Std = Standard Deviation."
        )

        st.divider()

        # Overall Best Model
        st.subheader("Overall Best Model")

        best_model = results_df.loc[
            results_df["Test F1"].idxmax()
        ]

        st.success(
            f"🏆 {best_model['Model']} is the overall best model."
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Best Model",
            best_model["Model"]
        )

        col2.metric(
            "Test F1-Score",
            f"{best_model['Test F1'] * 100:.2f}%"
        )

        st.write(
            f"{best_model['Model']} was selected because it achieved "
            f"the highest Test F1-Score among the five models "
            f"({best_model['Test F1'] * 100:.2f}%). "
            "F1-Score balances Precision and Recall, making it "
            "the selected metric for identifying the best model."
        )

        st.divider()

        # Best Hyperparameters
        st.subheader("Best Hyperparameters")

        for _, row in results_df.iterrows():

            with st.expander(f"{row['Model']} - Best Parameters"):
                st.code(str(row["Best Parameters"]))

        st.divider()

        # Confusion Matrix
        st.subheader("Confusion Matrix")

        selected_model = st.selectbox(
            "Select a Model:",
            results_df["Model"].tolist()
        )

        selected_results = results_df[
            results_df["Model"] == selected_model
        ].iloc[0]

        tn = int(selected_results["TN"])
        fp = int(selected_results["FP"])
        fn = int(selected_results["FN"])
        tp = int(selected_results["TP"])

        fig, ax = plt.subplots(figsize=(6, 4))

        matrix = [
            [tn, fp],
            [fn, tp]
        ]

        ax.imshow(matrix)

        ax.set_title(f"{selected_model} - Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Non-Dropout", "Dropout"])

        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Non-Dropout", "Dropout"])

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, matrix[i][j],
                    ha="center",
                    va="center",
                    fontsize=14
                )

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}"
        )

        st.divider()

        # ROC Curve
        st.subheader("ROC Curve")

        from sklearn.metrics import roc_curve, roc_auc_score
        from machine_learning.src.data_preparation import load_and_split_data
        from machine_learning.src.explainability import load_model

        model_files_by_name = {
            "Naive Bayes": "naive_bayes",
            "Decision Tree": "decision_tree",
            "Random Forest": "random_forest",
            "SVM": "svm",
            "XGBoost": "xgboost"
        }

        _, X_test, _, y_test = load_and_split_data()
        selected_pipeline = load_model(model_files_by_name[selected_model])

        class_labels = list(selected_pipeline.named_steps["classifier"].classes_)
        positive_class = "Dropout" if "Dropout" in class_labels else 1
        positive_index = class_labels.index(positive_class)

        y_test_series = pd.Series(y_test, index=X_test.index)
        if positive_class == "Dropout":
            y_true = (y_test_series == "Dropout").astype(int)
        else:
            numeric_targets = pd.to_numeric(y_test_series, errors="coerce")
            if numeric_targets.isna().any():
                y_true = (y_test_series == "Dropout").astype(int)
            else:
                y_true = (numeric_targets == positive_class).astype(int)

        y_scores = selected_pipeline.predict_proba(X_test)[:, positive_index]
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        auc_score = roc_auc_score(y_true, y_scores)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(fpr, tpr, label=f"{selected_model} (AUC = {auc_score:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
        ax.set_title(f"{selected_model} - ROC Curve")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        st.divider()

    else:
        st.error("No model results files were found.")

# Model Prediction

elif page == "Model Prediction":

    st.header("Model Prediction")

    from machine_learning.src.data_preparation import load_and_split_data
    from machine_learning.src.explainability import (
        load_model,
        get_local_explanation
    )

    X_train, X_test, y_train, y_test = load_and_split_data()

    models = {
        "Naive Bayes": "naive_bayes",
        "Decision Tree": "decision_tree",
        "Random Forest": "random_forest",
        "XGBoost": "xgboost",
        "SVM": "svm"
    }

    selected_model = st.selectbox(
        "Select Model",
        list(models.keys())
    )

    student_ids = X_test.index.tolist()

    selected_student = st.selectbox(
        "Select Student Record Number",
        student_ids
    )

    if st.button("Predict Student Outcome"):

        model_name = models[selected_model]
        model = load_model(model_name)

        student_data = X_test.loc[[selected_student]]

        prediction = model.predict(student_data)[0]
        probabilities = model.predict_proba(student_data)[0]

        classes = list(model.named_steps["classifier"].classes_)

        if 1 in classes:
            dropout_index = classes.index(1)
            non_dropout_index = classes.index(0)
        else:
            dropout_index = classes.index("Dropout")
            non_dropout_index = classes.index("Non-Dropout")

        dropout_probability = probabilities[dropout_index]
        non_dropout_probability = probabilities[non_dropout_index]

        if prediction == 1 or prediction == "Dropout":
            result = "Dropout"
        else:
            result = "Non-Dropout"

        st.subheader("Prediction Result")

        if result == "Dropout":
            st.error("Prediction: Dropout")
        else:
            st.success("Prediction: Non-Dropout")

        col1, col2 = st.columns(2)

        col1.metric(
            "Dropout Probability",
            f"{dropout_probability:.2%}"
        )

        col2.metric(
            "Non-Dropout Probability",
            f"{non_dropout_probability:.2%}"
        )

        with st.expander("View Student Information"):

            st.subheader(f"Student Record Number: {selected_student}")

            student_info = student_data.iloc[0]
            columns = st.columns(2)

            for i, (feature, value) in enumerate(student_info.items()):
                with columns[i % 2]:
                    st.markdown(f"**{feature}**")
                    st.write(value)
                    st.divider()

        st.divider()

        st.subheader("Local Explanation")

        st.write(
            "The following features explain the factors "
            "influencing this student's prediction."
        )

        with st.spinner("Generating individual explanation..."):

            explanation_df = get_local_explanation(
                model_name,
                student_data
            )

        st.subheader("Top 5 Influential Features")

        st.dataframe(
            explanation_df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Feature Impact")

        chart_data = explanation_df.set_index("Feature")["Impact"]

        st.bar_chart(chart_data)

        st.info(
            "Positive SHAP impact increases the model's "
            "Dropout probability, while negative impact "
            "decreases it. These are model explanations, "
            "not proof of real-world causation."
        )



elif page == "Feature Importance":

    st.header("Feature Importance")

    from machine_learning.src.explainability import (
        get_shap_analysis,
        get_permutation_importance
    )

    # Best Model Results
    st.subheader("Best Model Performance")

    st.success("XGBoost is the best model based on Test F1-Score.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "85.02%")
    col2.metric("Test F1-Score", "74.78%")
    col3.metric("ROC-AUC", "90.08%")

    st.divider()

    # Model Selection
    st.subheader("Model Explanation")

    models = {
        "Naive Bayes": "naive_bayes",
        "Decision Tree": "decision_tree",
        "Random Forest": "random_forest",
        "XGBoost": "xgboost",
        "SVM": "svm"
    }

    selected_model = st.selectbox(
        "Select Model",
        list(models.keys()),
        index=3
    )

    model_name = models[selected_model]

    selected_method = st.selectbox(
        "Select Explanation Method",
        ["SHAP", "Permutation Importance"]
    )

    if st.button("Generate Explanation"):

        with st.spinner("Generating model explanation..."):

            if selected_method == "SHAP":

                importance_df, interpretation = get_shap_analysis(
                    model_name
                )

                st.subheader("Top 5 Important Features")

                st.dataframe(
                    importance_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Feature Importance Chart")

                chart_data = importance_df.set_index(
                    "Feature"
                )["Importance"]

                st.bar_chart(chart_data)

                st.subheader("Written Interpretation")

                st.info(interpretation)

            else:

                importance_df = get_permutation_importance(
                    model_name
                )

                st.subheader("Top 5 Important Features")

                st.dataframe(
                    importance_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Feature Importance Chart")

                chart_data = importance_df.set_index(
                    "Feature"
                )["Importance"]

                st.bar_chart(chart_data)

                st.info(
                    "Permutation Importance measures how much "
                    "the model's F1-Score decreases when a feature "
                    "is randomly shuffled. Higher values indicate "
                    "greater importance. Negative values indicate "
                    "that shuffling the feature improved the score."
                )
