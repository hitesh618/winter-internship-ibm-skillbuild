"""
Capture real Streamlit UI screenshots (full page height) for all 4 pages.
Streamlit scrolls inside its own container, so the viewport is resized to the
content height before each screenshot.
"""
import time
from playwright.sync_api import sync_playwright

BASE = "http://localhost:8501"
OUT = "screenshots"
WIDTH = 1400


def wait_stable(page, ms=2500):
    page.wait_for_load_state("networkidle", timeout=15000)
    time.sleep(ms / 1000)


def click_nav(page, label):
    page.locator(f"label:has-text('{label}')").first.click()
    wait_stable(page, 2500)


def shot(page, name, full=True):
    """Resize viewport to the scrollable content height, then screenshot."""
    if full:
        height = page.evaluate(
            "() => { const m = document.querySelector('[data-testid=\"stMain\"]')"
            " || document.querySelector('section.main');"
            " return m ? m.scrollHeight : document.body.scrollHeight; }"
        )
        page.set_viewport_size({"width": WIDTH, "height": max(900, min(int(height) + 40, 4000))})
        time.sleep(1.5)
    else:
        page.set_viewport_size({"width": WIDTH, "height": 900})
        time.sleep(0.8)
    page.screenshot(path=f"{OUT}/{name}")
    print(f"  Saved {name}")
    page.set_viewport_size({"width": WIDTH, "height": 900})


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(viewport={"width": WIDTH, "height": 900})
    page = ctx.new_page()

    print("Opening app...")
    page.goto(BASE, timeout=20000)
    wait_stable(page, 3000)

    print("Page 1: Data Overview")
    click_nav(page, "Data Overview")
    shot(page, "ui_01_data_overview.png")

    print("Page 2: EDA")
    click_nav(page, "EDA")
    wait_stable(page, 4000)
    shot(page, "ui_02_eda.png")

    print("Page 3: Train Model (before)")
    click_nav(page, "Train Model")
    shot(page, "ui_03_train_before.png", full=False)

    print("Page 3: Train Model (after)")
    page.locator("button:has-text('Train Model')").first.click()
    wait_stable(page, 6000)
    shot(page, "ui_03_train_after.png")

    print("Page 4: Predict Price")
    click_nav(page, "Predict Price")
    wait_stable(page, 2000)
    shot(page, "ui_04_predict_before.png", full=False)

    page.locator("button:has-text('Predict Price')").first.click()
    wait_stable(page, 2500)
    shot(page, "ui_04_predict_result.png")

    browser.close()

print("\nAll UI screenshots saved!")
