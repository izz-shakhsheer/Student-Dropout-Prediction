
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

# Load Dataset
project_root = Path(__file__).resolve().parent
data_path = project_root / "dataset" / "data.csv"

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

    st.write(
        "Welcome to the Student Dropout Prediction System. "
        "This application uses machine learning to predict "
        "student dropout risk."
    )

    # Main Statistics
    total_students = len(df)
    model_features = 30
    required_models = 5
    available_models = 4

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", f"{total_students:,}")
    col2.metric("Model Features", model_features)
    col3.metric("Required Models", required_models)
    col4.metric("Available Models", f"{available_models}/{required_models}")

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
        st.write(f"{available_models} out of {required_models} models available.")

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

# Model Prediction
elif page == "Model Prediction":
    st.header("Model Prediction")

# Feature Importance
elif page == "Feature Importance":
    st.header("Feature Importance")
