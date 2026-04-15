from sklearn.preprocessing import LabelEncoder

def encode_data(df):
    le = LabelEncoder()

    for col in ['Education', 'City', 'Gender', 'EverBenched']:
        df[col] = le.fit_transform(df[col])

    return df