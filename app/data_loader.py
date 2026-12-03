"""
Functions for loading, cleaning and processing the smoke detection dataset.
"""
import pandas as pd

def clean_data(df, logger=print):
    """
    Cleans the smoke detection dataset.
    - Drops unnecessary columns
    - Removes duplicates
    - Drops rows with missing values
    logger: function to output messages (default: print)
    """
    columns_to_drop = ['Unnamed: 0', 'UTC', 'CNT']  # Drop if present
    initial_shape = df.shape
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    logger(f"Dropped columns {columns_to_drop} if present. Shape: {df.shape}")

    before_dupes = df.shape[0]
    df = df.drop_duplicates()
    after_dupes = df.shape[0]
    logger(f"Removed duplicates: {before_dupes - after_dupes} rows dropped.")

    missing = df.isnull().sum().sum()
    if missing > 0:
        before_na = df.shape[0]
        df = df.dropna()
        after_na = df.shape[0]
        logger(f"Dropped {before_na - after_na} rows with missing values.")
    else:
        logger("No missing values found.")
    logger(f"Final cleaned data shape: {df.shape}")
    return df

def load_data(filepath, logger=print):
    """
    Loads and cleans the smoke detection dataset.
    Parameters:
        filepath (str): Path to the CSV file.
        logger (function): Function to output messages (default: print)
    Returns:
        pd.DataFrame: Cleaned dataset.
    """

    # Load the new data file (ourDataSheet.csv) by default if no filepath is provided
    if filepath is None:
        filepath = 'ourDataSheet.csv'
    df = pd.read_csv(filepath)
    # Clean the data (adjust cleaning as needed for new format)
    df = clean_data(df, logger=logger)
    return df

