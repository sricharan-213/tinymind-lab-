"""Screenshot both front-ends at 1440x800 for visual review.

Streamlit (http://localhost:8501): Prediction Lab, Attention,
Training results. Browser page (http://localhost:8000, serves web/):
same three tabs. Writes docs/shots/*.png.
"""
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "shots"
OUT.mkdir(parents=True, exist_ok=True)


def shot_st(page, name):
    page.wait_for_timeout(2500)
    page.screenshot(path=str(OUT / name))
    print("saved", name)


def main():
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", "8000", "--directory", str(ROOT / "web")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 800})
            # Streamlit: wait until the prediction chart is actually drawn
            # (first load takes ~10-20 s: the model loads on the server).
            page.goto("http://localhost:8501", wait_until="networkidle")
            page.get_by_text("Most likely next characters").wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            shot_st(page, "streamlit-prediction.png")
            for label, name in (("Attention", "streamlit-attention.png"),
                                ("Training results", "streamlit-training.png")):
                page.get_by_text(label, exact=True).first.click()
                shot_st(page, name)
            # Browser page: wait until the JS model actually loads.
            page.goto("http://localhost:8000/", wait_until="networkidle")
            page.get_by_text("Model loaded:").wait_for(timeout=30000)
            page.wait_for_timeout(1500)
            shot_st(page, "web-prediction.png")
            for label, name in (("Attention", "web-attention.png"),
                                ("Training results", "web-training.png")):
                page.get_by_text(label, exact=True).first.click()
                shot_st(page, name)
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
