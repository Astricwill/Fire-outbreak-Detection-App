"""
Streamlit web application for fire outbreak detection using sensor data.
Provides Exploratory Data Analysis (EDA), model training/evaluation, and live fire prediction features.
"""

import streamlit as st
from app.data_loader import load_data
from app.EDA import plot_fire_alarm_distribution, plot_sensor_histograms, plot_correlation_heatmap
from app.model import train_model, evaluate_model, predict_fire, dataset_overview, plot_confusion_matrix


def run_app():
    st.title("Fire Outbreak Detection App")
    st.write("Using sensor data to analyze and detect potential fire outbreaks.")

    # Sidebar navigation
    menu = [
        "Exploratory Data Analysis",
        "Model Training & Evaluation",
        "Live Fire Prediction"
    ]
    choice = st.sidebar.selectbox("Choose a section", menu)

    # Load and clean the dataset
    if choice == "Exploratory Data Analysis":
        df = load_data("data/ourDataSheet.csv", logger=st.write)
    else:
        df = load_data("data/ourDataSheet.csv")
    st.success("Data loaded successfully!")

    # --- Exploratory Data Analysis (EDA) ---
    if choice == "Exploratory Data Analysis":
        st.header("Exploratory Data Analysis (EDA)")
        # Show dataset shape and class balance
        st.write(f"Dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")
        class_counts, unique_rows, total_rows = dataset_overview(df)
        st.subheader("Class Balance")
        st.write(f"No Fire (0): {class_counts.get(0, 0)}")
        st.write(f"Fire (1): {class_counts.get(1, 0)}")
        st.bar_chart(class_counts)
        st.write(f"Unique rows: {unique_rows} / {total_rows}")
        # Data preview
        st.subheader("Sample of the Dataset")
        num_rows = st.slider("Select number of rows to preview", 5, 4000, 10)
        st.dataframe(df.head(num_rows))
        # Visualizations
        plot_fire_alarm_distribution(df)
        features = ['Temperature[C]', 'Humidity[%]', 'TVOC[ppb]', 'eCO2[ppm]', 'Raw H2', 'Raw Ethanol']
        plot_sensor_histograms(df, features)
        plot_correlation_heatmap(df)

    # --- Model Training & Evaluation ---
    elif choice == "Model Training & Evaluation":
        st.header("Train and Evaluate Fire Detection Model")
        with st.spinner("Training Decision Tree model..."):
            model, X_test, y_test, y_pred, cv_scores = train_model(df, use_cross_validation=True)
            accuracy, report, cm, overfitting_info = evaluate_model(y_test, y_pred, cv_scores)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Model Accuracy", f"{accuracy:.3f}")
            st.write("**Model Type:** Decision Tree")
        with col2:
            if cv_scores is not None:
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                st.metric("Cross-Validation Accuracy", f"{cv_mean:.3f} ± {cv_std:.3f}")
        st.subheader("Overfitting Analysis")
        st.write(overfitting_info)
        st.subheader("Confusion Matrix")
        fig = plot_confusion_matrix(cm, "Decision Tree Confusion Matrix")
        st.pyplot(fig)
        st.subheader("Detailed Classification Report")
        st.text(report)

    # --- Real-time Fire Prediction Simulator ---
    elif choice == "Live Fire Prediction":
        st.header("Real-time Fire Detection Simulator")
        st.write("Enter live sensor values to detect possible fire outbreak:")
        t1 = st.number_input("T1 (Temperature 1)", 0.0, 100.0, 25.0)
        h1 = st.number_input("H1 (Humidity 1)", 0.0, 100.0, 40.0)
        s1 = st.number_input("S1 (Smoke 1)", 0.0, 1000.0, 0.0)
        g1 = st.number_input("G1 (Gas 1)", 0.0, 1000.0, 0.0)
        f1 = st.number_input("F1 (Flame 1)", 0.0, 1000.0, 0.0)
        l1 = st.number_input("L1 (Light 1)", 0.0, 1000.0, 0.0)
        input_data = {
            'T1': [t1],
            'H1': [h1],
            'S1': [s1],
            'G1': [g1],
            'F1': [f1],
            'L1': [l1]
        }
        input_df = df.drop(columns=["CLASS_LABEL"]).iloc[:0].copy()
        for col in input_data:
            input_df[col] = input_data[col]
        model, _, _, _, _ = train_model(df, use_cross_validation=False)
        if st.button("Predict Fire Alarm"):
            result = predict_fire(model, input_df)
            if result == 1:
                st.error("Fire Detected!")
            else:
                st.success("No Fire Detected.")
        st.subheader("Simulate Fire Prediction from Dataset Row")
        row_index = st.number_input("Choose a dataset row index", min_value=0, max_value=len(df)-1, value=0)
        row_data = df.drop(columns=["CLASS_LABEL"]).iloc[[row_index]]
        if "DATE and Time" in row_data.columns:
            row_data = row_data.drop(columns=["DATE and Time"])
        true_label = df["CLASS_LABEL"].iloc[row_index]
        pred = predict_fire(model, row_data)
        st.write("Input Sensor Data:")
        st.dataframe(row_data)
        st.write(f"Model Prediction: {'FIRE' if pred == 1 else 'No Fire'}")
        st.write(f"True Label (from dataset): {'FIRE' if true_label == 1 else 'No Fire'}")
        if pred == true_label:
            st.success("Prediction is correct!")
        else:
            st.error("Prediction is incorrect.")

