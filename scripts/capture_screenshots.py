"""Captures the README screenshots from a running UI (EuroSAT models loaded).

    pip install playwright
    visionai serve & visionai ui &
    python scripts/capture_screenshots.py --channel msedge   # or: playwright install chromium

Fails if the page shows a Streamlit exception or an error box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def settle(page: Page) -> None:
    page.wait_for_load_state("networkidle")
    page.wait_for_selector("[data-testid='stApp']")
    # Streamlit shows a "running" indicator while the script executes.
    page.wait_for_selector("[data-testid='stStatusWidget']", state="detached", timeout=60_000)
    page.wait_for_timeout(1500)
    for selector in ("[data-testid='stException']", "[data-testid='stAlertContentError']"):
        if page.locator(selector).count():
            raise SystemExit(f"error on page: {page.locator(selector).first.inner_text()}")


def choose(page: Page, label: str, option: str) -> None:
    page.get_by_role("combobox", name=label).click()
    page.get_by_role("option", name=option, exact=True).click()
    settle(page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--channel", default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        # Streamlit scrolls inside its own container, so `full_page` cannot reach content
        # below the fold: each shot sets a viewport tall enough for its page instead.
        page = browser.new_page(viewport={"width": 1440, "height": 1060}, locale="en-US")
        page.goto(args.url)
        settle(page)

        choose(page, "Sample", "Industrial")
        page.screenshot(path=OUT / "classify.png", full_page=True)

        choose(page, "Sample", "River")
        page.screenshot(path=OUT / "classify-river.png", full_page=True)

        page.set_viewport_size({"width": 1440, "height": 1560})
        page.get_by_text("Compare models", exact=True).click()
        settle(page)
        page.screenshot(path=OUT / "compare-models.png", full_page=True)
        browser.close()
    print(f"screenshots written to {OUT}")


if __name__ == "__main__":
    main()
