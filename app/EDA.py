"""
Visualization functions for Exploratory Data Analysis (EDA) of the fire detection dataset.
"""

import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

def plot_fire_alarm_distribution(df):
    """
    Plot the distribution of fire alarm labels (0 vs 1).
    """
    st.subheader("Fire Alarm Distribution")
    counts = df['CLASS_LABEL'].value_counts()
    fig, ax = plt.subplots()
    sns.barplot(x=counts.index, y=counts.values, palette="Reds", ax=ax)
    ax.set_xlabel("Fire Alarm (0 = No Fire, 1 = Fire)")
    ax.set_ylabel("Count")
    st.pyplot(fig)

def plot_sensor_histograms(df, features):
    """
    Plot histograms for selected sensor features.
    """
    st.subheader("Sensor Data Distributions")
    for feature in features:
        if feature in df.columns:
            fig, ax = plt.subplots()
            sns.histplot(df[feature], kde=True, bins=30, color="skyblue", ax=ax)
            ax.set_title(f"Distribution of {feature}")
            st.pyplot(fig)

def plot_correlation_heatmap(df):
    """
    Plot a correlation heatmap of the sensor features.
    """
    st.subheader("Correlation Heatmap")
    numeric_df = df.select_dtypes(include='number')
    fig, ax = plt.subplots(figsize=(12, 8))
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)