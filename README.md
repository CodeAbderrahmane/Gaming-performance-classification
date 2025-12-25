# 🎮 Gaming Hours vs Academic & Work Performance

## 📌 Project Overview
This project explores how gaming habits impact academic or workplace performance.
Using behavioral, lifestyle, and productivity data, a **multiclass classification model**
is trained to predict whether gaming has a **negative, neutral, or positive impact**.

## 🧠 Problem Type
- Supervised Learning
- Multiclass Classification

## 📊 Dataset Features
- Daily Gaming Hours
- Sleep Hours
- Stress Level
- Focus Level
- Productivity Level
- Academic / Work Score
- Game Type (One-Hot Encoded)
- Primary Gaming Time

## ⚙️ Methods Used
- Data Cleaning & Encoding
- Exploratory Data Analysis (EDA)
- Feature Scaling
- Logistic Regression
- Model Evaluation (Accuracy, F1, Precision, Recall)
- Confusion Matrix Visualization

## 📈 Results
The model successfully classifies performance impact into:
- Negative
- Neutral
- Positive

Weighted evaluation metrics were used to handle class imbalance.

## 🛠️ Technologies
- Python
- Pandas & NumPy
- Seaborn & Matplotlib
- Scikit-learn

## 🚀 How to Run
```bash
pip install -r requirements.txt
python train_model.py