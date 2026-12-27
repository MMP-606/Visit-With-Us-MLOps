
import pandas as pd
from pathlib import Path

REQUIRED_COLUMNS = ['CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier', 'DurationOfPitch', 'Occupation', 'Gender', 'NumberOfPersonVisiting', 'NumberOfFollowups', 'ProductPitched', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome', 'PitchSatisfactionScore']

def register_dataset(csv_path):
    path = Path(csv_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))

    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    if df["ProdTaken"].isna().any():
        raise ValueError("Target column contains missing values")

    if not set(df["ProdTaken"].unique()).issubset({0, 1}):
        raise ValueError("ProdTaken must contain only 0 and 1")

    print("Dataset registered successfully!")
    print("Shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nTarget distribution:")
    print(df["ProdTaken"].value_counts().sort_index())

    return df
