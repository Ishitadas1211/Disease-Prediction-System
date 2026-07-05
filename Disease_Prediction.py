import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]

df = pd.read_csv(
    "dataset/heart.csv",
    header=None,
    names=columns
)

print("\nFirst 5 Rows\n")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

df.replace("?", pd.NA, inplace=True)

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.fillna(df.mean(numeric_only=True), inplace=True)

df["target"] = df["target"].apply(lambda x: 0 if x == 0 else 1)

print("\nTarget Classes")
print(df["target"].value_counts())

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)

svm = SVC()

svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)

svm_acc = accuracy_score(y_test, svm_pred)

rf = RandomForestClassifier(random_state=42)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

print("\n==============================")
print("MODEL ACCURACY")
print("==============================")

print(f"Logistic Regression : {lr_acc*100:.2f}%")
print(f"SVM                 : {svm_acc*100:.2f}%")
print(f"Random Forest       : {rf_acc*100:.2f}%")

accuracies = {
    "Logistic Regression": lr_acc,
    "SVM": svm_acc,
    "Random Forest": rf_acc
}

best_name = max(accuracies, key=accuracies.get)

print("\nBest Model :", best_name)

if best_name == "Logistic Regression":
    best_model = lr
    prediction = lr_pred

elif best_name == "SVM":
    best_model = svm
    prediction = svm_pred

else:
    best_model = rf
    prediction = rf_pred

print("\nClassification Report\n")

print(classification_report(y_test, prediction))

cm = confusion_matrix(y_test, prediction)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("results/confusion_matrix.png")

plt.close()

plt.figure(figsize=(6,5))

models = ["Logistic", "SVM", "Random Forest"]

scores = [
    lr_acc * 100,
    svm_acc * 100,
    rf_acc * 100
]

plt.bar(models, scores)

plt.ylabel("Accuracy (%)")

plt.title("Model Accuracy Comparison")

plt.savefig("results/accuracy_graph.png")

plt.close()

plt.figure(figsize=(10,6))

plt.barh(
    X.columns,
    rf.feature_importances_
)

plt.xlabel("Importance")

plt.title("Feature Importance")

plt.savefig("results/feature_importance.png")

plt.close()

joblib.dump(best_model, "models/disease_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nBest model saved successfully!")

sample = X.iloc[[0]]

sample_scaled = scaler.transform(sample)

result = best_model.predict(sample_scaled)

print("\nExample Prediction")

if result[0] == 1:
    print("Heart Disease Detected")
else:
    print("No Heart Disease")