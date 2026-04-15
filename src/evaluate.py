import pickle
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from preprocess import clean_data
from feature_engineering import encode_data
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/Employee.csv")

df = clean_data(df)
df = encode_data(df)

X = df.drop("LeaveOrNot", axis=1)
y = df["LeaveOrNot"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = pickle.load(open("models/model.pkl", "rb"))

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
print("Report:\n", classification_report(y_test, pred))