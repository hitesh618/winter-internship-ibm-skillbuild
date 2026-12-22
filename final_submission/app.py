import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
from typing import cast
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")
st.markdown("Predict house prices using Machine Learning (Random Forest & Linear Regression)")

# ── Load data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("house_data_large.csv")
    return df

df = load_data()

# ── Sidebar navigation ───────────────────────────────────────────────────────
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["📊 Data Overview", "📈 EDA", "🤖 Train Model", "🔮 Predict Price"])

# ── Feature & target ─────────────────────────────────────────────────────────
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "floors", "age_years", "garage", "location_score"]
TARGET = "price"

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Data Overview
# ═════════════════════════════════════════════════════════════════════════════
if page == "📊 Data Overview":
    st.header("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Features", len(FEATURES))
    col3.metric("Avg Price (₹)", f"{df[TARGET].mean():,.0f}")

    st.subheader("Sample Data")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Missing Values")
    missing = cast(pd.Series, df.isnull().sum()).reset_index()
    missing.columns = ["Column", "Missing Count"]
    st.dataframe(missing, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📈 EDA":
    st.header("📈 Exploratory Data Analysis")

    # Price distribution
    st.subheader("Price Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=df, x=TARGET, kde=True, color="steelblue", ax=ax)
    ax.set_xlabel("Price (₹)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of House Prices")
    st.pyplot(fig)
    plt.close()

    # Correlation heatmap
    st.subheader("Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax2)
    ax2.set_title("Feature Correlation Matrix")
    st.pyplot(fig2)
    plt.close()

    # Scatter: Area vs Price
    st.subheader("Area vs Price")
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.scatter(df["area_sqft"], df[TARGET], alpha=0.6, color="coral")
    ax3.set_xlabel("Area (sq ft)")
    ax3.set_ylabel("Price (₹)")
    ax3.set_title("Area vs House Price")
    st.pyplot(fig3)
    plt.close()

    # Bar: Avg price by bedrooms
    st.subheader("Average Price by Number of Bedrooms")
    avg_price = cast(pd.Series, df.groupby("bedrooms")[TARGET].mean())
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.bar([str(b) for b in avg_price.index], np.asarray(avg_price), color="mediumseagreen")
    ax4.set_xlabel("Bedrooms")
    ax4.set_ylabel("Average Price (₹)")
    ax4.set_title("Avg Price by Bedrooms")
    st.pyplot(fig4)
    plt.close()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Train Model
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Train Model":
    st.header("🤖 Model Training & Evaluation")

    model_choice = st.selectbox("Select Model", ["Random Forest", "Linear Regression"])
    test_size = st.slider("Test Split (%)", 10, 40, 20) / 100

    if st.button("Train Model"):
        X = df[FEATURES]
        y = df[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)

        if model_choice == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        else:
            model = LinearRegression()
            model.fit(X_train_sc, y_train)
            y_pred = model.predict(X_test_sc)

        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, y_pred)

        st.subheader("📊 Model Performance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE",  f"₹{mae:,.0f}")
        c2.metric("MSE",  f"₹{mse:,.0f}")
        c3.metric("RMSE", f"₹{rmse:,.0f}")
        c4.metric("R² Score", f"{r2:.4f}")

        # Actual vs Predicted
        st.subheader("Actual vs Predicted Prices")
        fig5, ax5 = plt.subplots(figsize=(8, 4))
        y_test_arr = np.asarray(y_test)
        y_pred_arr = np.asarray(y_pred)
        ax5.scatter(y_test_arr, y_pred_arr, alpha=0.7, color="dodgerblue", label="Predictions")
        ax5.plot([y_test_arr.min(), y_test_arr.max()], [y_test_arr.min(), y_test_arr.max()],
                 "r--", lw=2, label="Perfect Fit")
        ax5.set_xlabel("Actual Price (₹)")
        ax5.set_ylabel("Predicted Price (₹)")
        ax5.set_title("Actual vs Predicted")
        ax5.legend()
        st.pyplot(fig5)
        plt.close()

        # Feature importance (RF only)
        if model_choice == "Random Forest" and isinstance(model, RandomForestRegressor):
            st.subheader("Feature Importance")
            importances = cast(np.ndarray, model.feature_importances_)
            fi = pd.Series(importances, index=FEATURES).sort_values(ascending=False)
            fig6, ax6 = plt.subplots(figsize=(8, 4))
            fi.plot(kind="bar", ax=ax6, color="mediumpurple")
            ax6.set_title("Feature Importance (Random Forest)")
            ax6.set_ylabel("Importance")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig6)
            plt.close()

        # Store model in session for prediction page
        st.session_state["model"] = model
        st.session_state["scaler"] = scaler
        st.session_state["model_type"] = model_choice
        st.success(f"✅ {model_choice} trained successfully! Navigate to **Predict Price** to test it.")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Predict Price
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Price":
    st.header("🔮 Predict House Price")

    if "model" not in st.session_state:
        st.warning("⚠️ Please go to **Train Model** first and train a model.")
    else:
        st.markdown(f"**Active Model:** {st.session_state['model_type']}")
        st.markdown("Enter the house details below:")

        col1, col2 = st.columns(2)
        with col1:
            area      = st.number_input("Area (sq ft)",       min_value=500,  max_value=5000, value=1500, step=50)
            bedrooms  = st.number_input("Bedrooms",           min_value=1,    max_value=10,   value=3)
            bathrooms = st.number_input("Bathrooms",          min_value=1,    max_value=6,    value=2)
            floors    = st.number_input("Floors",             min_value=1,    max_value=5,    value=1)
        with col2:
            age       = st.number_input("Age of House (yrs)", min_value=0,    max_value=50,   value=5)
            garage    = st.number_input("Garage Spaces",      min_value=0,    max_value=4,    value=1)
            loc_score = st.slider("Location Score (1–10)",    min_value=1,    max_value=10,   value=7)

        if st.button("💰 Predict Price"):
            input_data = np.array([[area, bedrooms, bathrooms, floors, age, garage, loc_score]])

            model      = st.session_state["model"]
            scaler     = st.session_state["scaler"]
            model_type = st.session_state["model_type"]

            if model_type == "Linear Regression":
                input_scaled = scaler.transform(input_data)
                prediction   = model.predict(input_scaled)[0]
            else:
                prediction = model.predict(input_data)[0]

            st.success(f"🏠 Estimated House Price: **₹ {prediction:,.0f}**")
            st.info(f"≈ ₹ {prediction/100000:.2f} Lakhs  |  ≈ ₹ {prediction/10000000:.2f} Crores")
