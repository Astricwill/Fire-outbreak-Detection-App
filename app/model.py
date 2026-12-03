"""
Functions for training, evaluating, and predicting with the fire detection model.
Includes Decision Tree model and techniques to prevent overfitting.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def train_model(df, use_cross_validation=True):
    """
    Trains a Decision Tree model with anti-overfitting techniques.
    Args:
        df: DataFrame with features and target
        use_cross_validation: Whether to use cross-validation for evaluation
    Returns: model, X_test, y_test, y_pred, cv_scores (if use_cross_validation=True)
    """
    # Drop non-numeric columns (like 'DATE and Time') if present
    drop_cols = ["CLASS_LABEL"]
    if "DATE and Time" in df.columns:
        drop_cols.append("DATE and Time")
    X = df.drop(columns=drop_cols)
    y = df["CLASS_LABEL"]
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # No scaling needed for Decision Tree
    model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cv_scores = None
    if use_cross_validation:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    return model, X_test, y_test, y_pred, cv_scores

def evaluate_model(y_test, y_pred, cv_scores=None):
    """
    Comprehensive model evaluation with overfitting detection.
    """
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred)
    overfitting_info = ""
    if cv_scores is not None:
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        overfitting_info = f"""
        Cross-Validation Results:
        - Mean CV Accuracy: {cv_mean:.3f} (+/- {cv_std:.3f})
        - Test Accuracy: {accuracy:.3f}
        - Overfitting Check: {'Potential overfitting' if accuracy > cv_mean + cv_std else 'No significant overfitting detected'}
        """
    return accuracy, report, cm, overfitting_info

def predict_fire(model, new_data):
    """
    Predict fire outbreak (0 or 1) for new sensor input.
    new_data: a DataFrame with one row
    """
    new_data = new_data.fillna(0)  # Fill any NaNs with 0
    prediction = model.predict(new_data)
    return prediction[0]

def dataset_overview(df):
    """
    Returns class balance and number of unique rows in the dataset.
    """
    class_counts = df['CLASS_LABEL'].value_counts()
    unique_rows = df.drop_duplicates().shape[0]
    total_rows = df.shape[0]
    return class_counts, unique_rows, total_rows

def plot_confusion_matrix(cm, title="Confusion Matrix"):
    """
    Plot confusion matrix with better visualization.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Fire', 'Fire'],
                yticklabels=['No Fire', 'Fire'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    return plt.gcf()
