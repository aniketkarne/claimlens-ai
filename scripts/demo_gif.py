#!/usr/bin/env python3
"""
ClaimLens AI — Browser demo script
Uses Playwright to walk through the web UI, submit a test form,
capture screenshots, and compile them into a GIF.

Requires Playwright, which is not a runtime dependency of the app:

    pip install playwright
    playwright install chromium

Start the API first (`uvicorn app.main:app --host 0.0.0.0 --port 8000`),
then run this script from the repository root.
"""

import argparse
import asyncio
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCREENSHOT_DIR = Path(os.environ.get("DEMO_SCREENSHOT_DIR", "/tmp/claimlens_screenshots"))
FRONTEND_URL = os.environ.get("DEMO_FRONTEND_URL", "http://localhost:8000/")
TEST_IMAGE = str(REPO_ROOT / "sample_data" / "test_claim.jpg")
GIF_PATH = str(SCREENSHOT_DIR / "claimlens_demo.gif")
FRAME_SECONDS = 1.5  # seconds each frame is held
GIF_WIDTH = 900  # output width in px


async def capture_screenshots() -> list:
    """Walk the UI and return the captured screenshot paths."""
    from playwright.async_api import async_playwright

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in SCREENSHOT_DIR.glob("step_*.png"):
        stale.unlink()

    screenshots = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1200, "height": 900},
        )
        page = await context.new_page()

        # ── Step 1: Load the page ──────────────────────────────────────
        print("Step 1: Loading page...")
        await page.goto(FRONTEND_URL, wait_until="networkidle", timeout=15000)
        path = str(SCREENSHOT_DIR / "step_1_loaded.png")
        await page.screenshot(path=path)
        screenshots.append(path)

        api_status = await page.text_content("#statusText")
        print(f"  API status text: {api_status}")

        # ── Step 2: Fill optional form fields ──────────────────────────
        print("Step 2: Filling optional form fields...")
        await page.fill('input[name="name"]', "Jan de Vries")
        await page.fill('input[name="phone"]', "+31 6 1234 5678")
        await page.fill('input[name="policy_number"]', "POL-A-4589021")
        await page.fill('input[name="accident_location"]', "Kruisdrift / Parkkant, Utrecht")
        path = str(SCREENSHOT_DIR / "step_2_form_filled.png")
        await page.screenshot(path=path)
        screenshots.append(path)

        # ── Step 3: Upload test image ──────────────────────────────────
        print("Step 3: Uploading test image...")
        if not Path(TEST_IMAGE).exists():
            raise FileNotFoundError(
                f"Test image not found: {TEST_IMAGE}. "
                "Run this script from a checkout that includes sample_data/."
            )
        await page.locator("#file-input").set_input_files(TEST_IMAGE)
        await asyncio.sleep(0.5)

        filename_el = page.locator("#uploadFilename")
        filename_text = await filename_el.text_content() if await filename_el.is_visible() else ""
        print(f"  Uploaded file: {filename_text}")
        path = str(SCREENSHOT_DIR / "step_3_file_uploaded.png")
        await page.screenshot(path=path)
        screenshots.append(path)

        # ── Step 4: Verify OCR pipeline is selected ────────────────────
        print("Step 4: Pipeline mode check...")
        ocr_btn = page.locator('[data-mode="ocr"]')
        print(f"  OCR button class: {await ocr_btn.get_attribute('class')}")

        # ── Step 5: Click Analyze Claim ─────────────────────────────────
        print("Step 5: Submitting claim...")
        await page.click("#submitBtn")
        path = str(SCREENSHOT_DIR / "step_5_submitted.png")
        await page.screenshot(path=path)
        screenshots.append(path)

        print("  Waiting for analysis to complete...")
        try:
            await page.wait_for_selector("#resultCard.visible", timeout=90000)
            print("  Results appeared!")
        except Exception as e:
            print(f"  Results wait timeout: {e}")

        # ── Step 6: Results loaded ─────────────────────────────────────
        print("Step 6: Capturing results...")
        await asyncio.sleep(2)  # Let JS render fully
        path = str(SCREENSHOT_DIR / "step_6_results.png")
        await page.screenshot(path=path)
        screenshots.append(path)

        # ── Step 7: Expand JSON ────────────────────────────────────────
        print("Step 7: Expanding JSON output...")
        await page.click(".json-toggle")
        await asyncio.sleep(0.5)
        path = str(SCREENSHOT_DIR / "step_7_json_open.png")
        await page.screenshot(path=path)
        screenshots.append(path)

        await browser.close()

    return screenshots


def build_gif(screenshots: list, gif_path: str) -> None:
    """Compile screenshots into an animated GIF using Pillow."""
    from PIL import Image

    frames = []
    for path in screenshots:
        with Image.open(path) as img:
            frame = img.convert("RGB")
            ratio = GIF_WIDTH / frame.width
            new_height = max(1, int(frame.height * ratio))
            frames.append(
                frame.resize((GIF_WIDTH, new_height), Image.Resampling.LANCZOS)
            )

    if not frames:
        raise ValueError("No screenshots to compile")

    # Pillow's GIF duration is in milliseconds; loop=0 means loop forever.
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(FRAME_SECONDS * 1000),
        loop=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture a ClaimLens AI browser demo GIF")
    parser.add_argument(
        "--copy-to",
        help="Also copy the finished GIF to this path (e.g. ~/Desktop)",
    )
    args = parser.parse_args()

    screenshots = asyncio.run(capture_screenshots())

    print(f"\nScreenshots captured: {len(screenshots)}")
    for s in screenshots:
        print(f"  {s}")

    print("\nBuilding GIF...")
    build_gif(screenshots, GIF_PATH)

    size_mb = os.path.getsize(GIF_PATH) / 1024 / 1024
    print(f"\nGIF saved: {GIF_PATH}")
    print(f"Size: {size_mb:.1f} MB, {len(screenshots)} frames @ {FRAME_SECONDS}s/frame")

    if args.copy_to:
        destination = Path(args.copy_to).expanduser()
        if destination.is_dir():
            destination = destination / "claimlens_demo.gif"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(GIF_PATH, destination)
        print(f"Also copied to: {destination}")


if __name__ == "__main__":
    main()
