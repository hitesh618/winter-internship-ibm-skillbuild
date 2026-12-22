"""
Capture real Streamlit UI screenshots for all 4 pages + train model result.
"""
import time
from playwright.sync_api import sync_playwright

BASE = "http://localhost:8501"
OUT  = "screenshots"

def wait_stable(page, ms=2500):
    page.wait_for_load_state("networkidle", timeout=15000)
    time.sleep(ms / 1000)

def click_nav(page, label):
    """Click the sidebar radio button by its visible label."""
    page.locator(f"label:has-text('{label}')").first.click()
    wait_stable(page, 2500)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(viewport={"width": 1400, "height": 900})
    page = ctx.new_page()

    print("Opening app...")
    page.goto(BASE, timeout=20000)
    wait_stable(page, 3000)

    # ── Page 1: Data Overview ─────────────────────────────────────────────────
    print("Capturing Page 1: Data Overview...")
    click_nav(page, "Data Overview")
    page.screenshot(path=f"{OUT}/ui_01_data_overview.png", full_page=True)
    print("  Saved ui_01_data_overview.png")

    # ── Page 2: EDA ───────────────────────────────────────────────────────────
    print("Capturing Page 2: EDA...")
    click_nav(page, "EDA")
    wait_stable(page, 4000)
    page.screenshot(path=f"{OUT}/ui_02_eda.png", full_page=True)
    print("  Saved ui_02_eda.png")

    # ── Page 3: Train Model — before training ─────────────────────────────────
    print("Capturing Page 3: Train Model (before)...")
    click_nav(page, "Train Model")
    page.screenshot(path=f"{OUT}/ui_03_train_before.png", full_page=False)
    print("  Saved ui_03_train_before.png")

    # Click Train Model button
    print("  Clicking Train Model button...")
    page.locator("button:has-text('Train Model')").first.click()
    wait_stable(page, 6000)
    page.screenshot(path=f"{OUT}/ui_03_train_after.png", full_page=True)
    print("  Saved ui_03_train_after.png")

    # ── Page 4: Predict Price ─────────────────────────────────────────────────
    print("Capturing Page 4: Predict Price...")
    click_nav(page, "Predict Price")
    wait_stable(page, 2000)
    page.screenshot(path=f"{OUT}/ui_04_predict_before.png", full_page=False)
    print("  Saved ui_04_predict_before.png")

    # Click Predict Price button
    print("  Clicking Predict Price button...")
    page.locator("button:has-text('Predict Price')").first.click()
    wait_stable(page, 2500)
    page.screenshot(path=f"{OUT}/ui_04_predict_result.png", full_page=False)
    print("  Saved ui_04_predict_result.png")

    browser.close()

print("\nAll UI screenshots saved!")
