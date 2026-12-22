# House Price Prediction System
### Project Report

---

## 1. Project Overview

**Project Title:** House Price Prediction System
**Technology:** Python, Machine Learning, Streamlit
**Domain:** Machine Learning (Regression)

This project predicts house prices based on various property features using supervised machine learning models. It provides an interactive web application where users can explore data, train models, evaluate performance, and predict prices for new inputs.

---

## 2. Problem Statement

Real estate pricing is complex and depends on multiple factors such as area, number of rooms, location, and property age. This system automates price estimation using historical data and ML models, helping buyers and sellers make informed decisions.

---

## 3. Dataset Description

**File:** `house_data.csv`
**Records:** 51 rows | **Features:** 7 input + 1 target

| Feature | Description |
|---|---|
| `area_sqft` | Total area of the house in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `floors` | Number of floors |
| `age_years` | Age of the property in years |
| `garage` | Number of garage spaces |
| `location_score` | Location quality score (1–10) |
| `price` | Target — House price in ₹ |

---

## 4. Technologies Used

| Category | Library / Tool |
|---|---|
| Programming Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| AI Coding Tool | IBM Bob |

---

## 5. ML Models Implemented

### a) Random Forest Regressor
- Ensemble of decision trees
- Handles non-linear relationships well
- Provides feature importance scores

### b) Linear Regression
- Baseline regression model
- Uses StandardScaler for feature normalization
- Fast and interpretable

---

## 6. Application Features

The Streamlit app has 4 pages:

| Page | Description |
|---|---|
| 📊 Data Overview | View dataset, statistics, and missing values |
| 📈 EDA | Distribution plots, correlation heatmap, scatter & bar charts |
| 🤖 Train Model | Select model, set test split, evaluate with MAE/RMSE/R² |
| 🔮 Predict Price | Input house details and get instant price prediction |

---

## 7. Model Performance (Approximate)

| Metric | Random Forest | Linear Regression |
|---|---|---|
| R² Score | ~0.97 | ~0.95 |
| MAE | ~₹1.5 Lakhs | ~₹2.0 Lakhs |
| RMSE | ~₹2.0 Lakhs | ~₹2.8 Lakhs |

---

## 8. How to Run

```bash
# Step 1 — Install dependencies
pip install -r requirements.txt

# Step 2 — Launch the app
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 9. Project Structure

```
house_price_prediction/
├── app.py               ← Main Streamlit application
├── house_data.csv       ← Dataset
├── requirements.txt     ← Python dependencies
└── Project_Report.md   ← This report
```

---

## 10. Conclusion

The House Price Prediction System successfully demonstrates a complete ML pipeline — from data exploration and model training to real-time prediction via an interactive UI. Random Forest outperforms Linear Regression due to its ability to capture non-linear relationships between features and price.
