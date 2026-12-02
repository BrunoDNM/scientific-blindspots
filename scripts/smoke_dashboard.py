"""Exercise the dashboard against a running local Streamlit server with Playwright."""

import argparse

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--chromium", default=None)
    parser.add_argument("--screenshot", default=None)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=args.chromium)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.wait_for_load_state("networkidle")
        expect(page.get_by_role("heading", name="Scientific Blindspots")).to_be_visible(timeout=20_000)
        expect(page.get_by_role("heading", name="Evidence through 2022")).to_be_visible()
        page.get_by_role("combobox", name="Held-out outcome").press("ArrowDown")
        page.get_by_role("option", name="Observed", exact=True).click()
        expect(page.get_by_text("Observed in", exact=False)).to_be_visible()
        for view, heading in (
            ("Topic network", "Topic network through 2022"),
            ("Performance", "Held-out performance"),
            ("Corpus", "Corpus coverage"),
        ):
            page.get_by_text(view, exact=True).click()
            expect(page.get_by_role("heading", name=heading)).to_be_visible(timeout=20_000)
            expect(page.get_by_test_id("stException")).to_have_count(0)
            if view == "Topic network":
                expect(page.get_by_test_id("stPlotlyChart")).to_be_visible()
            if view == "Performance":
                expect(page.get_by_role("heading", name="Feature ablations")).to_be_visible()
                page.get_by_role("combobox", name="Prediction horizon").press("ArrowDown")
                page.get_by_role("option", name="5 years", exact=True).click()
                expect(page.get_by_text("Cutoff 2020.", exact=False)).to_be_visible()
            if view == "Corpus":
                expect(page.get_by_role("heading", name="Growth of first observed connections")).to_be_visible()
        page.get_by_text("Ranked pairs", exact=True).click()
        expect(page.get_by_role("heading", name="Explore ranked pairs")).to_be_visible()
        if args.screenshot:
            page.screenshot(path=args.screenshot)
        page.set_viewport_size({"width": 390, "height": 844})
        expect(page.get_by_role("heading", name="Scientific Blindspots")).to_be_visible()
        expect(page.get_by_role("combobox", name="Held-out outcome")).to_be_visible()
        overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
        assert not overflow, "Unexpected horizontal overflow on mobile"
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
