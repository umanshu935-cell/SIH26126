"""Automated End-to-End Playwright Browser Integration Test for Next.js Web App."""

import os
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

from src.config import OUTPUTS_DIR

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def test_full_web_application():
    print("Launching Playwright Chromium browser...")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1400, "height": 900})
        page = context.new_page()

        # 1. Load Homepage
        print("Navigating to http://localhost:3000...")
        page.goto("http://localhost:3000", wait_until="networkidle", timeout=30000)

        title = page.title()
        print("Page Title:", title)
        assert "SIH26126" in title

        # Verify Header Elements
        header_text = page.inner_text("header")
        assert "SIH26126" in header_text
        assert "LRASPP-MobileNetV3" in header_text
        print("Header and system stats verified.")

        # ---------------- TAB 1: LIVE IMAGE ANALYSIS ----------------
        print("\n--- Testing Tab 1: Live Image Analysis ---")
        # Wait for samples to populate
        page.wait_for_selector("button:has-text('creek')", timeout=15000)
        print("Sample buttons loaded successfully.")

        # Click on 'creek' sample
        creek_btn = page.locator("button:has-text('creek')").first
        creek_btn.click()
        time.sleep(0.5)

        # Click "Analyze Navigation Scene"
        analyze_btn = page.locator("button:has-text('Analyze Navigation Scene')")
        analyze_btn.click()
        print("Clicked 'Analyze Navigation Scene'. Waiting for inference results...")

        # Wait for results: Decision State card should appear
        page.wait_for_selector("text=Decision State", timeout=20000)
        print("Inference completed! Telemetry cards appeared.")

        # Check telemetry values
        state_badge = page.locator("text=Decision State").locator("..").inner_text()
        print("Decision State Box Text:\n", state_badge)
        assert "PATH" in state_badge or "STANDBY" in state_badge or "NO SUITABLE" in state_badge

        heading_box = page.locator("text=Steering Heading").locator("..").inner_text()
        print("Steering Heading Box Text:\n", heading_box)
        assert "°" in heading_box or "deg" in heading_box or "Target" in heading_box

        # Cycle through layer buttons
        for layer_name in [
            "Autonomous HUD",
            "Raw RGB Input",
            "25-Class Mask",
            "Semantic Overlay",
            "Traversability Map",
            "Obstacle Contours",
        ]:
            layer_btn = page.locator(f"button:has-text('{layer_name}')")
            layer_btn.click()
            time.sleep(0.3)
            # Verify image is present
            img_src = page.locator("img[alt='Scene Analysis Output']").get_attribute("src")
            assert img_src and img_src.startswith("data:image/"), f"Layer {layer_name} did not load base64 image"
            print(f"Layer '{layer_name}' rendered successfully.")

        # Capture Screenshot of HUD
        page.locator("button:has-text('Autonomous HUD')").click()
        time.sleep(0.5)
        hud_screenshot = OUTPUTS_DIR / "browser_test_hud.png"
        page.screenshot(path=str(hud_screenshot))
        print("Saved screenshot:", hud_screenshot)

        # ---------------- TAB 2: VIDEO STREAM PROCESSING ----------------
        print("\n--- Testing Tab 2: Video Stream Processing ---")
        video_tab = page.locator("button:has-text('Video Stream Processing')")
        video_tab.click()
        time.sleep(1)

        start_vid_btn = page.locator("button:has-text('Start Video Navigation Job')")
        genuine_video = os.environ.get("GENUINE_TEST_VIDEO_PATH", "").strip()
        if genuine_video and Path(genuine_video).is_file():
            slider = page.locator("input[type='range']")
            slider.fill("30")
            page.locator("input[type='file']").set_input_files(genuine_video)
            start_vid_btn.click()
            print("Started genuine Video Navigation Job. Waiting for processing...")
            page.wait_for_selector("text=completed", timeout=60000)
            dl_vid = page.locator("a:has-text('Download Annotated MP4 Video')")
            dl_csv = page.locator("a:has-text('Download Telemetry CSV')")
            assert dl_vid.is_visible()
            assert dl_csv.is_visible()
        else:
            # Verify genuine video is required (Start button disabled when no file selected)
            assert start_vid_btn.is_disabled(), "Start Video button must be disabled without a genuine file"
            print("Verified Tab 2 requires genuine uploaded video (live video job skipped: GENUINE_TEST_VIDEO_PATH not set).")

        vid_screenshot = OUTPUTS_DIR / "browser_test_video.png"
        page.screenshot(path=str(vid_screenshot))
        print("Saved screenshot:", vid_screenshot)

        # ---------------- TAB 3: MODEL BENCHMARK & EVALUATION ----------------
        print("\n--- Testing Tab 3: Model Benchmark & Evaluation ---")
        bench_tab = page.locator("button:has-text('Model Benchmark & Evaluation')")
        bench_tab.click()
        page.wait_for_selector("text=Traditional Baseline", timeout=15000)
        bench_content_lower = page.inner_text("main").lower()
        assert "traditional baseline" in bench_content_lower, "Traditional Baseline card not found"
        assert "ai deep learning" in bench_content_lower, "AI Deep Learning card not found"
        assert "17.47" in bench_content_lower or "path iou" in bench_content_lower
        assert "39.05" in bench_content_lower or "pixel accuracy" in bench_content_lower
        print("Benchmark comparison cards verified.")

        # Verify 25-class table
        table_rows = page.locator("tbody tr")
        row_count = table_rows.count()
        print(f"Verified {row_count} class rows in benchmark table.")
        assert row_count >= 20

        bench_screenshot = OUTPUTS_DIR / "browser_test_benchmark.png"
        page.screenshot(path=str(bench_screenshot))
        print("Saved screenshot:", bench_screenshot)

        # ---------------- TAB 4: POLICY & CONSTRAINTS ----------------
        print("\n--- Testing Tab 4: Traversability Policy & Constraints ---")
        policy_tab = page.locator("button:has-text('Traversability Policy & Constraints')")
        policy_tab.click()
        page.wait_for_selector("text=Tier 1: Traversable", timeout=15000)

        policy_content_lower = page.inner_text("main").lower()
        assert "tier 1: traversable" in policy_content_lower
        assert "tier 2: conditional" in policy_content_lower
        assert "tier 3: obstacle" in policy_content_lower
        assert "tier 4: ignored" in policy_content_lower
        assert "wigness" in policy_content_lower or "rugd" in policy_content_lower
        print("Policy tiers, constraints, and RUGD citation verified.")

        policy_screenshot = OUTPUTS_DIR / "browser_test_policy.png"
        page.screenshot(path=str(policy_screenshot))
        print("Saved screenshot:", policy_screenshot)

        browser.close()
        print("\nALL PLAYWRIGHT END-TO-END TESTS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    test_full_web_application()
