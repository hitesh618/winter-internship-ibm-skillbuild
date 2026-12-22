"""Rebuild Project_Report.docx from the current dataset, metrics and screenshots."""
import shutil
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CSV = "house_data_large.csv"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "floors", "age_years", "garage", "location_score"]
TARGET = "price"
SS = "screenshots/"

# â”€â”€ Compute real numbers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
df = pd.read_csv(CSV)
X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
sc = StandardScaler().fit(X_tr)
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_tr, y_tr)
lr = LinearRegression().fit(sc.transform(X_tr), y_tr)
res = {}
for name, pred in [("rf", rf.predict(X_te)), ("lr", lr.predict(sc.transform(X_te)))]:
    res[name] = dict(
        r2=r2_score(y_te, pred),
        mae=mean_absolute_error(y_te, pred),
        rmse=mean_squared_error(y_te, pred) ** 0.5,
    )
fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
corr = df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(ascending=False)
n_rows = len(df)
app_lines = sum(1 for _ in open("app.py", encoding="utf-8"))
better = "Linear Regression" if res["lr"]["r2"] > res["rf"]["r2"] else "Random Forest"

def lakh(v):
    return f"Rs. {v / 1e5:.2f} Lakhs"

# â”€â”€ Start from existing document (keeps styles / margins), clear its body â”€â”€â”€â”€
import os
if not os.path.exists("Project_Report_old_backup.docx"):
    shutil.copy("Project_Report.docx", "Project_Report_old_backup.docx")
doc = Document("Project_Report.docx")
body = doc.element.body
for el in list(body):
    if not el.tag.endswith("sectPr"):
        body.remove(el)

BLUE = RGBColor(0x1F, 0x4E, 0x79)

def para(text="", style=None, bold=False, size=None, color=None, align=None, after=6):
    p = doc.add_paragraph(style=style)
    if text:
        r = p.add_run(text)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    return p

def h1(t):
    p = doc.add_heading(t, level=1)
    p.paragraph_format.keep_with_next = True
    return p

def h2(t):
    p = doc.add_heading(t, level=2)
    p.paragraph_format.keep_with_next = True
    return p

def bullet(t):
    return para("- " + t, after=2)

def add_borders(t):
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    successor = next((c for c in tblPr if c.tag in (qn("w:shd"), qn("w:tblLayout"), qn("w:tblCellMar"), qn("w:tblLook"))), None)
    if successor is not None:
        successor.addprevious(borders)
    else:
        tblPr.append(borders)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)

def table(rows, widths=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    add_borders(t)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(10)
            if i == 0:
                run.bold = True
                shade(cell, "D9E2F3")
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t

MAX_IMG_H = 8.0  # inches - keeps every picture on a single page

def image(path, caption, width=5.8):
    from PIL import Image as _Im
    with _Im.open(SS + path) as im:
        w_px, h_px = im.size
    if width * h_px / w_px > MAX_IMG_H:
        width = MAX_IMG_H * w_px / h_px
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(SS + path, width=Inches(width))
    p.paragraph_format.space_after = Pt(2)
    para(caption, size=9, color=RGBColor(0x55, 0x55, 0x55), align=WD_ALIGN_PARAGRAPH.CENTER, after=10)

# â”€â”€ Title â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
doc.add_paragraph("House Price Prediction System", style="Title")
doc.add_paragraph("Project Report", style="Subtitle")
para("Technology: Python | Machine Learning | Streamlit", size=11, color=RGBColor(0x77, 0x77, 0x77))

# â”€â”€ 1 Overview â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("1. Project Overview")
para("Project Title: House Price Prediction System")
para("Technology: Python, Machine Learning, Streamlit")
para("Domain: Machine Learning (Regression)")
para("This project predicts house prices from property features using supervised machine learning. "
     "It provides an interactive web application where users can explore the data, train models, "
     "evaluate their performance and predict the price of a new house.")

h1("2. Problem Statement")
para("Real estate pricing depends on many factors such as area, number of rooms, location and property age. "
     "This system automates price estimation from historical data using machine learning models, helping "
     "buyers and sellers make informed decisions.")

# â”€â”€ 3 Dataset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("3. Dataset Description")
para(f"File: {CSV}   |   Records: {n_rows:,} rows   |   Features: 7 input + 1 target   |   Missing values: "
     f"{int(df.isnull().sum().sum())}")
para("The dataset is synthetic (generated with a fixed random seed). Price is derived from the features plus random "
     "noise, so it is suitable for demonstrating the ML pipeline but does not represent real market data.", size=10)
table([
    ["Feature", "Description", "Range in data"],
    ["area_sqft", "Total area of the house in square feet", f"{df.area_sqft.min()} - {df.area_sqft.max()}"],
    ["bedrooms", "Number of bedrooms", f"{df.bedrooms.min()} - {df.bedrooms.max()}"],
    ["bathrooms", "Number of bathrooms", f"{df.bathrooms.min()} - {df.bathrooms.max()}"],
    ["floors", "Number of floors", f"{df.floors.min()} - {df.floors.max()}"],
    ["age_years", "Age of the property in years", f"{df.age_years.min()} - {df.age_years.max()}"],
    ["garage", "Number of garage spaces", f"{df.garage.min()} - {df.garage.max()}"],
    ["location_score", "Location quality score (1-10)", f"{df.location_score.min()} - {df.location_score.max()}"],
    ["price", "Target - House price in INR (Rupees)", f"{df.price.min():,} - {df.price.max():,}"],
], widths=[1.4, 3.2, 1.6])

# â”€â”€ 4 Tech â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("4. Technologies Used")
table([
    ["Category", "Library / Tool"],
    ["Programming Language", "Python 3.x"],
    ["Data Processing", "Pandas, NumPy"],
    ["Machine Learning", "Scikit-learn"],
    ["Visualization", "Matplotlib, Seaborn"],
    ["Web Application", "Streamlit"],
    ["AI Coding Tool", "IBM Bob"],
], widths=[2.4, 3.8])

# â”€â”€ 5 Models â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("5. ML Models Implemented")
h2("a) Random Forest Regressor")
bullet("Ensemble of 100 decision trees (n_estimators=100, random_state=42)")
bullet("Handles non-linear relationships well")
bullet("Provides feature importance scores")
h2("b) Linear Regression")
bullet("Baseline regression model")
bullet("Uses StandardScaler for feature normalization")
bullet("Fast and interpretable")
para("Both models use an 80/20 train/test split (test size is adjustable in the app).", size=10)

# â”€â”€ 6 Features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("6. Application Features")
para("The Streamlit app has 4 pages:")
table([
    ["Page", "Description"],
    ["Data Overview", "View dataset, statistics and missing values"],
    ["EDA", "Distribution plot, correlation heatmap, scatter and bar charts"],
    ["Train Model", "Select model, set test split, evaluate with MAE / MSE / RMSE / R2"],
    ["Predict Price", "Input house details and get an instant price prediction"],
], widths=[1.6, 4.6])

# â”€â”€ 7 Performance â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("7. Model Performance")
para(f"Measured on the 20% hold-out test set ({len(X_te):,} records, random_state=42):")
table([
    ["Metric", "Random Forest", "Linear Regression"],
    ["R2 Score", f"{res['rf']['r2']:.4f}", f"{res['lr']['r2']:.4f}"],
    ["MAE", f"Rs. {res['rf']['mae']:,.0f} ({lakh(res['rf']['mae'])})", f"Rs. {res['lr']['mae']:,.0f} ({lakh(res['lr']['mae'])})"],
    ["RMSE", f"Rs. {res['rf']['rmse']:,.0f} ({lakh(res['rf']['rmse'])})", f"Rs. {res['lr']['rmse']:,.0f} ({lakh(res['lr']['rmse'])})"],
], widths=[1.4, 2.4, 2.4])

# â”€â”€ 8 Run â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("8. How to Run")
para("Step 1 - Install dependencies:")
para("pip install -r requirements.txt", bold=True)
para("Step 2 - Launch the app:")
para("streamlit run app.py", bold=True)
para("The app opens in the browser at: http://localhost:8501")

# â”€â”€ 9 Structure â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("9. Project Structure")
table([
    ["File", "Description"],
    ["app.py", f"Main Streamlit application ({app_lines} lines)"],
    [CSV, f"Dataset - {n_rows:,} rows, 8 columns"],
    ["requirements.txt", "Python dependencies"],
    ["Project_Report.docx", "This project report"],
], widths=[2.0, 4.2])

# â”€â”€ 10 Conclusion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
h1("10. Conclusion")
para(f"The House Price Prediction System demonstrates a complete ML pipeline - from data exploration and model "
     f"training to real-time prediction through an interactive UI. On this dataset {better} achieved the best "
     f"results (R2 = {res['lr']['r2'] if better == 'Linear Regression' else res['rf']['r2']:.4f}). Because the "
     f"synthetic prices were generated from a largely linear relationship, Linear Regression slightly outperforms "
     f"Random Forest here; on real-world data with non-linear effects, Random Forest would typically be expected "
     f"to perform better. The Streamlit interface makes the system accessible to non-technical users while "
     f"providing detailed evaluation metrics for technical users.")

# â”€â”€ 11 Model screenshots â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
doc.add_page_break()
h1("11. Model Output Screenshots")

h2("11.1 Price Distribution")
para("Histogram of house prices in the dataset with a KDE curve overlaid.")
image("01_price_distribution.png", "Figure 1: Distribution of house prices")

h2("11.2 Correlation Heatmap")
top = ", ".join(f"{k} ({v:.2f})" for k, v in corr.head(3).items())
para(f"Pearson correlation between all features and the target. The strongest correlations with price are: {top}.")
image("02_correlation_heatmap.png", "Figure 2: Feature correlation matrix", width=5.0)

h2("11.3 Area vs Price (Scatter Plot)")
para("A clear positive relationship between house area and selling price is visible.")
image("03_area_vs_price.png", "Figure 3: Area vs house price")

h2("11.4 Average Price by Number of Bedrooms")
para("Houses with more bedrooms command higher average prices.")
image("04_avg_price_bedrooms.png", "Figure 4: Average price by bedrooms", width=5.0)

h2("11.5 Actual vs Predicted Prices")
para("Points closer to the red dashed line indicate more accurate predictions. "
     f"R2: Random Forest = {res['rf']['r2']:.4f}, Linear Regression = {res['lr']['r2']:.4f}.")
image("05_actual_vs_predicted.png", "Figure 5: Actual vs predicted prices for both models", width=6.2)

h2("11.6 Feature Importance (Random Forest)")
t3 = ", ".join(f"{k} ({v:.3f})" for k, v in fi.head(3).items())
para(f"Features ranked by importance in the Random Forest model. Most influential: {t3}.")
image("06_feature_importance.png", "Figure 6: Random Forest feature importance")

h2("11.7 Model Performance Comparison")
para("Grouped bar chart comparing MAE, RMSE (in Lakhs) and R2 for both models.")
image("07_model_performance.png", "Figure 7: Model performance comparison", width=5.2)

# â”€â”€ 12 UI screenshots â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
doc.add_page_break()
h1("12. Application UI Screenshots")
ui = [
    ("12.1 Page 1 - Data Overview",
     f"Shows dataset metrics (total records: {n_rows:,}, features: 7, average price), a sample of 10 rows, "
     "the statistical summary and missing value counts.",
     "ui_01_data_overview.png", "Figure 8: Data Overview page"),
    ("12.2 Page 2 - Exploratory Data Analysis (EDA)",
     "Renders four charts: price distribution, correlation heatmap, area vs price scatter plot and average "
     "price by bedrooms (shown in two parts).",
     "ui_02_eda_a.png", "Figure 9a: EDA page - price distribution and correlation heatmap"),
    ("12.2 Page 2 - EDA (continued)",
     "Area vs price scatter plot and average price by number of bedrooms.",
     "ui_02_eda_b.png", "Figure 9b: EDA page - area vs price and average price by bedrooms"),
    ("12.3 Page 3 - Train Model (Selection)",
     "The user selects a model (Random Forest or Linear Regression), sets the test split with a slider and "
     "clicks Train Model.",
     "ui_03_train_before.png", "Figure 10: Train Model page before training"),
    ("12.4 Page 3 - Train Model (Results)",
     "After training the app displays MAE, MSE, RMSE and R2 Score, an Actual vs Predicted scatter plot and, "
     "for Random Forest, a Feature Importance chart.",
     "ui_03_train_after.png", "Figure 11: Training results (Random Forest, 20% test split)"),
    ("12.5 Page 4 - Predict Price (Input Form)",
     "The user enters the 7 house features: area, bedrooms, bathrooms, floors, age, garage spaces and "
     "location score.",
     "ui_04_predict_before.png", "Figure 12: Predict Price input form"),
    ("12.6 Page 4 - Predict Price (Result)",
     "After clicking Predict Price the app shows the estimated price in Rupees, Lakhs and Crores.",
     "ui_04_predict_result.png", "Figure 13: Prediction result"),
]
# Split the tall EDA capture between the heatmap and the "Area vs Price" heading
from PIL import Image as _Im
with _Im.open(SS + "ui_02_eda.png") as _im:
    _w, _h = _im.size
    _cut = int(_h * 1070 / 1996)  # gap between heatmap and 'Area vs Price' (see capture)
    _im.crop((0, 0, _w, _cut)).save(SS + "ui_02_eda_a.png")
    _im.crop((0, _cut, _w, _h)).save(SS + "ui_02_eda_b.png")

for title, text, img, cap in ui:
    h2(title)
    para(text)
    image(img, cap, width=6.0)

doc.save("Project_Report.docx")
print("Saved. RF:", res["rf"], "LR:", res["lr"])
print("Top features:", fi.head(3).to_dict(), "Top corr:", corr.head(3).to_dict())

