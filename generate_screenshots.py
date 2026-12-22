"""
Generate model screenshots for the Project Report.
Produces 6 PNG images saved to ./screenshots/
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

os.makedirs("screenshots", exist_ok=True)

df = pd.read_csv("house_data_large.csv")
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "floors", "age_years", "garage", "location_score"]
TARGET = "price"

# ── Screenshot 1: Price Distribution ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(df[TARGET], kde=True, color="steelblue", ax=ax)
ax.set_xlabel("Price (₹)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Distribution of House Prices", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig("screenshots/01_price_distribution.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 1: Price Distribution")

# ── Screenshot 2: Correlation Heatmap ────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(10, 8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax2, annot_kws={"size": 10})
ax2.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
fig2.savefig("screenshots/02_correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 2: Correlation Heatmap")

# ── Screenshot 3: Area vs Price ───────────────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(10, 5))
ax3.scatter(df["area_sqft"], df[TARGET], alpha=0.7, color="coral", s=80, edgecolors="black", linewidths=0.5)
ax3.set_xlabel("Area (sq ft)", fontsize=12)
ax3.set_ylabel("Price (₹)", fontsize=12)
ax3.set_title("Area vs House Price", fontsize=14, fontweight="bold")
plt.tight_layout()
fig3.savefig("screenshots/03_area_vs_price.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 3: Area vs Price")

# ── Screenshot 4: Avg Price by Bedrooms ──────────────────────────────────────
avg_price = df.groupby("bedrooms")[TARGET].mean().reset_index()
fig4, ax4 = plt.subplots(figsize=(8, 5))
bars = ax4.bar(avg_price["bedrooms"].astype(str), avg_price[TARGET], color="mediumseagreen", edgecolor="black", linewidth=0.5)
ax4.set_xlabel("Number of Bedrooms", fontsize=12)
ax4.set_ylabel("Average Price (₹)", fontsize=12)
ax4.set_title("Average House Price by Bedrooms", fontsize=14, fontweight="bold")
for bar, val in zip(bars, avg_price[TARGET]):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100000,
             f"₹{val/100000:.1f}L", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
fig4.savefig("screenshots/04_avg_price_bedrooms.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 4: Avg Price by Bedrooms")

# ── Train Random Forest model ─────────────────────────────────────────────────
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

lr_model = LinearRegression()
lr_model.fit(X_train_sc, y_train)
y_pred_lr = lr_model.predict(X_test_sc)

# ── Screenshot 5: Actual vs Predicted ────────────────────────────────────────
fig5, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test, y_pred_rf, alpha=0.8, color="dodgerblue", s=80, edgecolors="black", linewidths=0.5)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect Fit")
axes[0].set_xlabel("Actual Price (₹)", fontsize=11)
axes[0].set_ylabel("Predicted Price (₹)", fontsize=11)
axes[0].set_title("Random Forest — Actual vs Predicted", fontsize=12, fontweight="bold")
axes[0].legend()
r2_rf = r2_score(y_test, y_pred_rf)
axes[0].text(0.05, 0.92, f"R² = {r2_rf:.4f}", transform=axes[0].transAxes,
             fontsize=11, color="green", fontweight="bold")

axes[1].scatter(y_test, y_pred_lr, alpha=0.8, color="tomato", s=80, edgecolors="black", linewidths=0.5)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect Fit")
axes[1].set_xlabel("Actual Price (₹)", fontsize=11)
axes[1].set_ylabel("Predicted Price (₹)", fontsize=11)
axes[1].set_title("Linear Regression — Actual vs Predicted", fontsize=12, fontweight="bold")
axes[1].legend()
r2_lr = r2_score(y_test, y_pred_lr)
axes[1].text(0.05, 0.92, f"R² = {r2_lr:.4f}", transform=axes[1].transAxes,
             fontsize=11, color="green", fontweight="bold")

plt.suptitle("Model Comparison: Actual vs Predicted Prices", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
fig5.savefig("screenshots/05_actual_vs_predicted.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 5: Actual vs Predicted")

# ── Screenshot 6: Feature Importance ─────────────────────────────────────────
fi = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
fig6, ax6 = plt.subplots(figsize=(10, 5))
bars6 = fi.plot(kind="bar", ax=ax6, color="mediumpurple", edgecolor="black", linewidth=0.5)
ax6.set_title("Feature Importance — Random Forest", fontsize=14, fontweight="bold")
ax6.set_ylabel("Importance Score", fontsize=12)
ax6.set_xlabel("Feature", fontsize=12)
plt.xticks(rotation=35, ha="right", fontsize=11)
for i, v in enumerate(fi):
    ax6.text(i, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
fig6.savefig("screenshots/06_feature_importance.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 6: Feature Importance")

# ── Screenshot 7: Model Performance Metrics Bar Chart ────────────────────────
metrics = ["MAE", "RMSE", "R² Score"]
rf_vals  = [mean_absolute_error(y_test, y_pred_rf)/100000,
            np.sqrt(mean_squared_error(y_test, y_pred_rf))/100000,
            r2_score(y_test, y_pred_rf)]
lr_vals  = [mean_absolute_error(y_test, y_pred_lr)/100000,
            np.sqrt(mean_squared_error(y_test, y_pred_lr))/100000,
            r2_score(y_test, y_pred_lr)]

x = np.arange(len(metrics))
width = 0.35
fig7, ax7 = plt.subplots(figsize=(9, 5))
b1 = ax7.bar(x - width/2, rf_vals, width, label="Random Forest", color="steelblue",   edgecolor="black")
b2 = ax7.bar(x + width/2, lr_vals, width, label="Linear Regression", color="tomato", edgecolor="black")
ax7.set_xticks(x)
ax7.set_xticklabels(["MAE (Lakhs)", "RMSE (Lakhs)", "R² Score"], fontsize=11)
ax7.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax7.set_ylabel("Value", fontsize=12)
ax7.legend(fontsize=11)
for bar in b1:
    ax7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=9)
for bar in b2:
    ax7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005, f"{bar.get_height():.3f}",
             ha="center", va="bottom", fontsize=9)
plt.tight_layout()
fig7.savefig("screenshots/07_model_performance.png", dpi=120, bbox_inches="tight")
plt.close()
print("✅ Screenshot 7: Model Performance Comparison")

print("\n🎉 All 7 screenshots saved to ./screenshots/")

