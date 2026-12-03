# Fire Outbreak Detection App

A machine learning-powered application for detecting potential fire outbreaks using sensor data. This project provides an interactive web-based interface for data exploration, model training, evaluation, and real-time fire prediction.

## Features

- **Data Loading & Cleaning:** Automatically loads and preprocesses a large sensor dataset.
- **Exploratory Data Analysis (EDA):** Visualizes fire alarm distribution, sensor data histograms, and feature correlations.
- **Model Training & Evaluation:** Trains a Decision Tree Classifier to predict fire outbreaks and displays accuracy and classification metrics.
- **Live Fire Prediction:** Simulates real-time fire detection by allowing users to input sensor values and receive instant predictions.
- **User-Friendly GUI:** Built with Streamlit for easy interaction and visualization.

## Dataset

The app uses a sensor dataset (`data/ourDataSheet.csv`) with the following key features (columns):

- `DATE and Time`: Timestamp of the sensor reading
- `T1`, `T2`, `T3`, `T4`: Temperature sensor readings
- `H1`, `H2`, `H3`, `H4`: Humidity sensor readings
- `S1`, `S2`, `S3`, `S4`: Smoke sensor readings
- `G1`, `G2`, `G3`, `G4`: Gas sensor readings
- `F1`, `F2`, `F3`, `F4`: Flame sensor readings
- `L1`, `L2`, `L3`, `L4`: Light sensor readings
- `CLASS_LABEL`: Target label (0 = No Fire, 1 = Fire)

## Installation

1. **Clone the repository:**

   ```bash
   git clone <repo-url>
   cd fire_detection_project
   
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

## Usage

To launch the app, run:

```bash
streamlit run main.py
```

This will open the Fire Outbreak Detection App in your web browser. Use the sidebar to navigate between EDA, model training, and live prediction sections.

## Project Structure

```text
fire_detection_project/
├── app/
│   ├── __init__.py
│   ├── data_loader.py      # Data loading and cleaning
│   ├── EDA.py              # Exploratory Data Analysis functions
│   ├── GUI.py              # Streamlit GUI logic
│   └── model.py            # ML model training, evaluation, prediction
├── data/
│   └── ourDataSheet.csv  # IoT sensor dataset
├── main.py                 # App entry point
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Requirements

- Python 3.7 or higher
- pandas==2.2.3
- numpy==2.2.6
- scikit-learn==1.7.0
- matplotlib==3.10.3
- seaborn==0.13.2
- streamlit==1.45.1

Install all requirements with:

```bash
pip install -r requirements.txt
```

## Credits

- Developed by: Group 6

## License
