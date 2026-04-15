# Employee Performance Predictor using Data Analytics

## 📌 Project Overview

This project focuses on predicting employee performance stability using data analytics and machine learning. It helps HR teams identify whether an employee is likely to stay (stable performer) or leave (high risk), enabling better decision-making for retention, promotions, and workforce planning.

---

## 🎯 Problem Statement

Organizations face challenges in:

* Identifying employees at risk of leaving
* Improving employee engagement and retention
* Making data-driven HR decisions

This project solves these problems using machine learning.

---

## 💼 Business Value

* Improve employee retention
* Identify high-risk employees early
* Support HR decision-making
* Optimize training and development strategies

---

## 🛠️ Tech Stack

* Python
* Pandas & NumPy
* Scikit-learn
* Matplotlib & Seaborn
* Streamlit

---

## 📂 Project Structure

```
employee-performance-predictor/
│
├── data/
│   └── Employee.csv
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── model.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── model.pkl
│   └── encoders.pkl
│
├── outputs/
│   ├── accuracy.txt
│   └── confusion_matrix.png
│
├── images/
│   ├── dashboard.png
│   └── eda.png
│
├── streamlit_app.py
├── requirements.txt
├── README.md
└── main.py
```


---

## ▶️ How to Run

### Step 1: Train Model

```
python src/model.py
```

### Step 2: Run Streamlit App

```
streamlit run app.py
```

---

## 📊 Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Machine Learning model (Random Forest)
* Model evaluation (Accuracy, Confusion Matrix)
* Interactive Streamlit dashboard

---

## 🧠 Model Details

* Algorithm: Random Forest Classifier
* Target Variable: LeaveOrNot
* Balanced training to handle class imbalance

---


## 🔍 Key Insights

* Low experience employees are more likely to leave
* Employees who were benched have higher risk
* Higher salary tier improves retention


---


## ⭐ If you like this project

Give it a star on GitHub and share it!
