# 🏠 House Rent Prediction with Machine Learning

An **end-to-end Machine Learning project** that predicts monthly house rent prices based on property features.

The project was developed starting from data analysis and model experimentation on **Kaggle**, and deployed as a **production-ready web application** using **Streamlit, Docker, and Hugging Face Spaces**.

🔗 **Live Demo (Hugging Face):**  
https://huggingface.co/spaces/leyuzak/House-Rent-Prediction

📓 **Kaggle Notebook:**  
https://www.kaggle.com/code/leyuzakoksoken/house-rent-prediction-with-regression

---

## 📌 Project Overview

This project aims to predict house rental prices using real-world housing data.  
Users can input property details such as location, size, number of rooms, and furnishing status to receive an instant rent estimate.

Unlike notebook-only projects, this work demonstrates the **full machine learning lifecycle**, from data exploration and model training to deployment in a user-facing web application.

---

## 📊 Dataset

The dataset used in this project is sourced from **Kaggle** and contains house rental listings from multiple cities in India.

🔗 **Dataset Link:**  
https://www.kaggle.com/datasets/abhijeet143/house-rent-prediction-dataset

### Target Variable
- `Rent` (monthly rent amount)

### Input Features
- `BHK`
- `Size` (sqft)
- `Floor`
- `Area Type`
- `Area Locality`
- `City`
- `Furnishing Status`
- `Tenant Preferred`
- `Bathroom`

The dataset includes both **numerical and categorical features**, making it suitable for regression modeling and feature engineering.

---

## 🔍 Exploratory Data Analysis (EDA)

Key EDA steps performed:

- Analysis of the target variable (`Rent`) distribution
- Identification of **right-skewness** in rental prices
- Exploration of relationships between rent and important features such as:
  - City
  - Property size
  - Furnishing status
- Detection of inconsistencies and missing values

To address skewness and improve model performance, a **log transformation** was applied to the target variable.

---

## 🛠 Feature Engineering

The following feature engineering techniques were applied:

- Applied `log1p` transformation to the target variable (`Rent`)
- Encoded categorical variables using **LabelEncoder**
- Saved encoders to ensure consistent preprocessing during inference
- Selected relevant features based on correlation analysis and domain knowledge
- Split data into training and testing sets

---

## 🤖 Model Training & Evaluation

Multiple regression models were trained and evaluated using the same train-test split.

### 📊 Evaluation Metrics
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score**

### 📈 Model Comparison

| Model | MAE | RMSE | R² |
|------|-----|------|----|
| Linear Regression | 0.4239 | 0.5425 | 0.6587 |
| Random Forest Regressor | 0.2961 | 0.3893 | 0.8242 |
| **Gradient Boosting Regressor** | **0.2984** | **0.3872** | **0.8261** |

Although Random Forest achieved a slightly lower MAE, **Gradient Boosting Regressor** provided the best overall balance with the **highest R² score** and **lowest RMSE**, making it the most reliable model for generalization.

➡️ **Gradient Boosting Regressor** was selected as the final model.

---

## 🎯 Target Transformation

To improve prediction accuracy:

- The target variable (`Rent`) was transformed using `log1p` during training
- Model predictions were converted back to the original scale using `expm1`

This approach stabilizes variance and handles skewed data effectively.

---

## 🚀 From Kaggle to Production

This project goes beyond experimentation and demonstrates real-world deployment:

- 📓 Model development and evaluation performed on **Kaggle**
- 🖥 Interactive web application built using **Streamlit**
- 🐳 Application containerized using **Docker**
- ☁️ Deployed on **Hugging Face Spaces** (Docker SDK)

Users can interact with the deployed model through a clean and intuitive UI to receive instant rent predictions.

---

## 🛠 Tech Stack

- **Python**
- **Pandas**, **NumPy**
- **scikit-learn**
- **Streamlit**
- **Docker**
- **Hugging Face Spaces**

---

## ▶️ Run Locally

To run the application locally:

```bash
pip install -r requirements.txt
streamlit run app.py
