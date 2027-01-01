"""Optional helper: start the Streamlit app and save dashboard screenshots.

Requires:  pip install playwright  &&  python -m playwright install chromium
Run:       python scripts/capture_screenshots.py
"""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots"
PORT = 8599
URL = f"http://localhost:{PORT}"
PAGES = [("01_overview", "Overview"), ("02_dataset_explorer", "Dataset Explorer"),
         ("03_health_analytics", "Health Analytics"), ("04_model_comparison", "Model Comparison"),
         ("05_risk_prediction", "Diabetes Risk Prediction"), ("06_explainable_ai", "Explainable AI"),
         ("07_about", "About Project")]


def wait_healthy(timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2).read() == b"ok":
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not become healthy")


def main():
    OUT.mkdir(exist_ok=True)
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                             "--server.port", str(PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT)
    try:
        wait_healthy()
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.goto(URL)
            page.wait_for_selector("text=DiaPredict", timeout=120000)
            for fname, label in PAGES:
                page.get_by_text(label, exact=True).first.click()
                page.wait_for_timeout(2500)
                if label == "Diabetes Risk Prediction":
                    page.get_by_role("button", name="Estimate risk").click()
                    page.wait_for_selector("text=Predicted class", timeout=30000)
                    page.wait_for_timeout(1500)
                if label == "Explainable AI":
                    page.wait_for_timeout(4000)
                page.screenshot(path=str(OUT / f"{fname}.png"), full_page=True)
                print("saved", fname)
            browser.close()
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
