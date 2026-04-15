import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/Employee.csv")

# Remove duplicates
df = df.drop_duplicates()

# Encoding
le_dict = {}

for col in ['Education', 'City', 'Gender', 'EverBenched']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Features & Target
X = df.drop("LeaveOrNot", axis=1)
y = df["LeaveOrNot"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (balanced to avoid bias)
model = RandomForestClassifier(n_estimators=100, class_weight='balanced')
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Save model
pickle.dump(model, open("models/model.pkl", "wb"))

# Save encoders
pickle.dump(le_dict, open("models/encoders.pkl", "wb"))

print("Model and encoders saved successfully!")