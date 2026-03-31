"""
preprocessing.py
----------------
Functions for loading, cleaning, encoding, and preparing the SUV dataset
for machine learning.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the SUV dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all original columns.
    """
    df = pd.read_csv(filepath)
    return df


def explore_data(df: pd.DataFrame) -> None:
    """
    Print a quick exploration summary of the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        The raw dataframe to explore.
    """
    print("=" * 50)
    print("DATASET EXPLORATION")
    print("=" * 50)

    print("\n📌 First 5 rows:")
    print(df.head())

    print(f"\n📌 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n📌 Column Names:")
    print(df.columns.tolist())

    print("\n📌 Data Types:")
    print(df.dtypes)

    print("\n📌 Missing Values:")
    print(df.isnull().sum())

    print("\n📌 Basic Statistics:")
    print(df.describe())

    print("\n📌 Target Variable Distribution:")
    print(df["Purchased"].value_counts())
    print("=" * 50)


def encode_gender(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode the 'Gender' column: Male → 1, Female → 0.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe containing a 'Gender' column.

    Returns
    -------
    pd.DataFrame
        Dataframe with 'Gender' encoded as integers.
    """
    df = df.copy()
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    return df


def select_features(df: pd.DataFrame):
    """
    Select features (X) and target (y) from the dataframe.

    Per assignment requirements, only Age and EstimatedSalary are used
    as features. 'User ID' and 'Gender' are excluded.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with columns [Age, EstimatedSalary].
    y : pd.Series
        Target vector (Purchased: 0 or 1).
    """
    # Only use Age and EstimatedSalary as per requirements
    X = df[["Age", "EstimatedSalary"]]
    y = df["Purchased"].astype(int)
    return X, y


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """
    Split data into training and test sets.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float
        Fraction of data to use for testing (default = 0.2 → 80/20 split).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test : arrays
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def scale_features(X_train, X_test):
    """
    Apply StandardScaler to features.

    IMPORTANT: The scaler is FIT only on training data, then applied
    to both train and test data. This prevents data leakage.

    Parameters
    ----------
    X_train : array-like
        Training feature matrix.
    X_test : array-like
        Test feature matrix.

    Returns
    -------
    X_train_scaled : ndarray
    X_test_scaled  : ndarray
    scaler         : fitted StandardScaler object
    """
    scaler = StandardScaler()

    # Fit on training data ONLY, then transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(filepath: str, test_size: float = 0.2, random_state: int = 42):
    """
    Full preprocessing pipeline: load → explore → encode → split → scale.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    test_size : float
        Fraction to use for testing.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict with keys:
        df, X_train_scaled, X_test_scaled, y_train, y_test, scaler
    """
    df = load_data(filepath)
    explore_data(df)
    df = encode_gender(df)
    X, y = select_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    return {
        "df": df,
        "X_train_scaled": X_train_sc,
        "X_test_scaled": X_test_sc,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
    }
