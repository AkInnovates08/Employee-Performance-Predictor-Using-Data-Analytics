import pandas as pd

def clean_data(df):
    # Check nulls
    print("Missing values:\n", df.isnull().sum())

    # No major missing → safe
    df = df.drop_duplicates()

    return df