import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# =========================
# Load Dataset
# =========================
df = pd.read_csv("Gaming_Hours_vs_Performance_1000_Rows.csv")

# =========================
# Data Preprocessing
# =========================

# One-hot encode categorical variables
df = pd.get_dummies(df, columns=['Game_Type'], drop_first=True, dtype=int)
df = pd.get_dummies(df, columns=['Primary_Gaming_Time'], drop_first=True, dtype=int)

# Drop irrelevant columns
df.drop(columns=['User_ID', 'Gender', 'Weekly_Gaming_Hours'], inplace=True)

# Encode target variable (multiclass)
df['Performance_Impact'] = df['Performance_Impact'].map({
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
})

# Encode occupation
df['Occupation'] = df['Occupation'].map({
    "Student": 0,
    "Working Professional": 1
})

print("\nDataset Summary:")
print(df.describe().T)

# =========================
# Exploratory Data Analysis
# =========================

# Correlation Heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# =========================
# Feature / Target Split
# =========================
X = df.drop(columns='Performance_Impact')
y = df['Performance_Impact']

# =========================
# Train-Test Split
# =========================
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Feature Scaling
# =========================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# Model Training
# =========================
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, multi_class='auto')
model.fit(X_train, y_train)

# =========================
# Evaluation
# =========================
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix
)

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred, average='weighted'))
print("Precision:", precision_score(y_test, y_pred, average='weighted'))
print("Recall:", recall_score(y_test, y_pred, average='weighted'))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
