# Student Dropout Prediction

An interactive Machine Learning system for predicting student dropout risk using multiple classification models.

## Project Overview

This project aims to predict whether a student is likely to graduate or drop out based on academic, demographic, and financial information.

The system uses five Machine Learning classification algorithms and provides an interactive Streamlit application for data exploration, model evaluation, prediction, and model explainability.

## Dataset

- **Dataset:** Student Dropout Prediction
- **Source:** Kaggle / Open-source academic dataset
- **Number of Records:** 4,424 students
- **Original Features:** 36 input features and 1 target column.
- **Features Used for Training:** 30 input features after excluding second-semester features.
- **Target Classes:** Dropout and Non-Dropout.

Second-semester features were excluded to avoid data leakage.

## Data Preprocessing

The preprocessing pipeline includes:

- Handling categorical features using One-Hot Encoding.
- Scaling numerical features using StandardScaler.
- Preserving binary and ordinal features.
- Splitting the dataset into 70% training and 30% testing.
- Using stratified sampling with `random_state=42`.
- Fitting preprocessing steps on training data only.

## Machine Learning Models

Five classification models were implemented:

1. Naive Bayes
2. Decision Tree
3. Random Forest
4. XGBoost
5. Support Vector Machine (SVM)

Hyperparameter tuning was performed using cross-validation.

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve and ROC-AUC
- 5-Fold Stratified Cross-Validation

**Best Performing Model: XGBoost**

XGBoost achieved the highest Test F1-Score of approximately **74.78%**.

## Model Explainability

SHAP (SHapley Additive exPlanations) was used to explain model predictions.

The application provides:

- Global Feature Importance.
- Local explanations for individual student predictions.
- Positive and negative SHAP contributions.

These explanations describe model behavior and do not establish real-world causation.

## Streamlit Application

The application includes six sections:

1. **Dashboard:** Overview of the dataset and available models.
2. **Data Exploration:** Dataset dimensions, distributions, and visualizations.
3. **Preprocessing:** Overview of data preprocessing operations.
4. **Model Evaluation:** Model comparison and performance metrics.
5. **Model Prediction:** Predicting student dropout risk for individual student records.
6. **Feature Importance:** Global model explanations using SHAP.

The current application uses the provided `data.csv` dataset.

## Project Structure

```text
Student-Dropout-Prediction/
│
├── README.md
├── requirements.txt
│
└── machine_learning/
    ├── app.py
    ├── dataset/
    │   └── data.csv
    ├── models/
    │   ├── naive_bayes.ipynb
    │   ├── decision_tree.ipynb
    │   ├── random_forest.ipynb
    │   ├── xgboost.ipynb
    │   └── svm.ipynb
    ├── notebooks/
    │   ├── data_preparation.ipynb
    │   └── preprocessing.ipynb
    ├── results/
    │   ├── naive_bayes_results.csv
    │   ├── decision_tree_results.csv
    │   ├── random_forest_results.csv
    │   ├── xgboost_results.csv
    │   └── svm_results.csv
    ├── saved_models/
    │   ├── naive_bayes.joblib
    │   ├── decision_tree.joblib
    │   ├── random_forest.joblib
    │   ├── xgboost.joblib
    │   └── svm.joblib
    └── src/
        ├── data_preparation.py
        ├── evaluation.py
        └── explainability.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/izz-shakhsheer/Student-Dropout-Prediction.git

cd Student-Dropout-Prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

From the project root directory, run:

```bash
streamlit run machine_learning/app.py
```

The application will open in your web browser.

## Saved Models

The trained models are stored in the `machine_learning/saved_models/` directory as Joblib files.

The application loads these saved models for prediction without requiring retraining.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib
- Joblib

---

**Course:** Machine Learning (10672311)  
**University:** An-Najah National University  
**Semester:** First Semester – Fall 2026