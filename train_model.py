import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Load Dataset
df = pd.read_csv("data/Train_data.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# Create Models Folder
os.makedirs("models", exist_ok=True)

# Encode Categorical Columns
label_encoders = {}

for column in df.select_dtypes(include=["object"]).columns:

    if column != "class":

        le = LabelEncoder()

        df[column] = le.fit_transform(df[column])

        label_encoders[column] = le

# Encode Target Column
target_encoder = LabelEncoder()
df["class"] = target_encoder.fit_transform(df["class"])

# Save Encoders
joblib.dump(label_encoders, "models/encoders.pkl")
joblib.dump(target_encoder, "models/target_encoder.pkl")

# Features and Target
X = df.drop("class", axis=1)
y = df["class"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Save Model
joblib.dump(model, "models/model.pkl")

print("\nModel saved successfully!")
print("Encoders saved successfully!")