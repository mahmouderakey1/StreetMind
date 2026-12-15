"""Phase 2B: headless Chromium full-page UI captures of the live Streamlit app (1440x900 @2x)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8501"
OUT = Path(r"C:\Users\mnour\Downloads\StreetmindProject\deliverables\captures")
TEST_IMAGE = str(
    Path(r"C:\Users\mnour\Downloads\StreetmindProject\.runtime\media")
    / "72b6ee43-a56b-4f61-9f4b-e7a996cfbaf5_original_3dd4ca5254.jpg"
)
CHAT_QUESTION = "Which defect on this road needs the fastest repair, and which standard applies?"

MAX_CONTENT_H = 7000


def log(msg: str) -> None:
    print(msg, flush=True)


def wait_idle(page, timeout: int = 90000) -> None:
    """Wait until Streamlit has no running spinner / running script."""
    deadline = time.time() + timeout / 1000
    # first let a spinner appear
    page.wait_for_timeout(400)
    while time.time() < deadline:
        busy = page.evaluate(
            """() => {
                const spin = document.querySelectorAll('[data-testid="stSpinner"]').length;
                const running = document.querySelectorAll('[data-testid="stException"]').length;
                const status = document.querySelector('[data-testid="stStatusWidget"]');
                const statusRunning = status ? !status.hasAttribute('data-status') ||
                    status.getAttribute('data-status') === 'running' : false;
                return spin > 0 || statusRunning;
            }"""
        )
        if not busy:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(700)


def goto_page(page, path: str) -> None:
    page.goto(f"{BASE}/{path}", wait_until="domcontentloaded")
    page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=90000)
    wait_idle(page, 60000)


def content_height(page) -> int:
    return page.evaluate(
        """() => {
            const sels = [
              '[data-testid="stMain"]',
              '[data-testid="stBlockContainer"]',
              '[data-testid="stAppViewContainer"]',
              'section.main',
              'html',
            ];
            let best = 0;
            for (const s of sels) {
              document.querySelectorAll(s).forEach(e => {
                best = Math.max(best, e.scrollHeight, e.getBoundingClientRect().height);
              });
            }
            return best;
        }"""
    )


def capture(page, name: str) -> Path:
    """Full-page capture; falls back to expanding the viewport if the doc does not scroll."""
    path = OUT / name
    page.screenshot(path=str(path), full_page=True)
    h = Image.open(path).size[1]
    if h <= 1900:  # only viewport captured -> Streamlit scrolls inside a container
        target = min(int(content_height(page)) + 60, MAX_CONTENT_H)
        if target > 900:
            log(f"    expanding viewport to {target}px (doc captured only {h}px)")
            page.set_viewport_size({"width": 1440, "height": target})
            page.wait_for_timeout(1500)
            page.screenshot(path=str(path), full_page=False)
            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(600)
    im = Image.open(path)
    log(f"    {name} -> {im.size} ({path.stat().st_size} bytes)")
    return path


def collapse_sidebar(page) -> None:
    for sel in (
        '[data-testid="stSidebarCollapseButton"]',
        '[data-testid="stSidebarHeader"] button',
        'button[aria-label*="ollapse"]',
        '[data-testid="stSidebar"] button',
    ):
        loc = page.locator(sel).first
        try:
            if loc.count() and loc.is_visible():
                before = page.evaluate(
                    "document.querySelector('[data-testid=\"stSidebar\"]').getBoundingClientRect().width"
                )
                loc.click(timeout=3000)
                page.wait_for_timeout(900)
                after = page.evaluate(
                    "document.querySelector('[data-testid=\"stSidebar\"]').getBoundingClientRect().width"
                )
                if after < before - 20:
                    log(f"    sidebar collapsed via {sel} ({before:.0f} -> {after:.0f})")
                    return
        except Exception:
            continue
    log("    (sidebar collapse not available / already collapsed)")


def uploader(page, label: str):
    """Locate the file input belonging to the stFileUploader whose label matches."""
    box = page.locator('[data-testid="stFileUploader"]', has_text=label).first
    if box.count() == 0:
        raise RuntimeError(f"file uploader not found for label: {label}")
    return box.locator('input[type="file"]').first


def wait_button_enabled(page, text: str, timeout: int = 60000) -> None:
    btn = page.get_by_role("button", name=text, exact=False).first
    try:
        btn.wait_for(state="visible", timeout=timeout)
        page.wait_for_function(
            """(label) => {
                const bs = Array.from(document.querySelectorAll('button'));
                const b = bs.find(x => (x.innerText || '').toLowerCase().includes(label.toLowerCase()));
                return !!b && !b.disabled;
            }""",
            arg=text,
            timeout=timeout,
        )
    except Exception as exc:
        log(f"    (button '{text}' never enabled: {exc})")
    page.wait_for_timeout(400)


def click_button(page, text: str) -> None:
    btn = page.get_by_role("button", name=text, exact=False).first
    btn.click(timeout=20000)
    log(f"    clicked button '{text}'")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--force-device-scale-factor=2"])
        ctx = browser.new_context(
            viewport={"width": 1440, "height": 900},
            device_scale_factor=2,
            ignore_https_errors=True,
        )
        page = ctx.new_page()
        page.set_default_timeout(60000)

        # ---------- ui_01 home ----------
        log("[ui_01] Home")
        goto_page(page, "")
        page.wait_for_timeout(1500)
        capture(page, "ui_01_home.png")

        # ---------- Live Inspector session (02 -> 05 share session state) ----------
        log("[ui_02] Live Inspector -> upload + Full V3 run")
        goto_page(page, "Live_Inspector")
        wait_idle(page, 60000)

        file_inputs = page.locator('input[type="file"]')
        n_files = file_inputs.count()
        log(f"    file inputs found: {n_files}")
        try:
            uploader(page, "Upload a road image").set_input_files(TEST_IMAGE)
        except Exception as exc:
            log(f"    labeled uploader failed ({exc}); falling back to index 0")
            file_inputs.nth(0).set_input_files(TEST_IMAGE)
        page.wait_for_timeout(800)
        wait_button_enabled(page, "Run inspection", 60000)
        click_button(page, "Run inspection")

        # wait for results
        try:
            page.wait_for_selector('text=Road Health', timeout=300000)
        except Exception as exc:
            errors.append(f"inspection results not found: {exc}")
        wait_idle(page, 240000)
        page.wait_for_timeout(2500)
        capture(page, "ui_02_inspector_final_look.png")

        # ---------- ui_03 Conv X-Ray tab ----------
        log("[ui_03] Conv X-Ray tab")
        page.get_by_role("tab", name="Conv X-Ray").click(timeout=20000)
        page.wait_for_timeout(1200)
        xi = page.locator('input[type="file"]')
        log(f"    file inputs after tab switch: {xi.count()}")
        try:
            uploader(page, "Upload an image for X-Ray").set_input_files(TEST_IMAGE)
        except Exception as exc:
            log(f"    labeled xray uploader failed ({exc}); falling back to index 2")
            xi.nth(2).set_input_files(TEST_IMAGE)
        wait_button_enabled(page, "Run Conv X-Ray", 60000)
        click_button(page, "Run Conv X-Ray")
        try:
            page.wait_for_selector('text=Conv Layers', timeout=300000)
        except Exception as exc:
            errors.append(f"xray results not found: {exc}")
        wait_idle(page, 240000)
        page.wait_for_timeout(2500)
        capture(page, "ui_03_conv_xray_tab.png")

        # ---------- ui_04 Work Order tab ----------
        log("[ui_04] Work Order tab")
        page.get_by_role("tab", name="Work Order").click(timeout=20000)
        page.wait_for_timeout(1500)
        try:
            page.get_by_role("button", name="Generate grounded work order").first.click(timeout=20000)
        except Exception as exc:
            errors.append(f"work order button: {exc}")
        try:
            page.wait_for_selector('text=KB_', timeout=300000)
        except Exception as exc:
            errors.append(f"work order citations not found: {exc}")
        wait_idle(page, 240000)
        page.wait_for_timeout(3000)
        capture(page, "ui_04_work_order_tab.png")

        # ---------- ui_05 Ask StreetMind chat ----------
        log("[ui_05] Ask StreetMind chat")
        page.get_by_role("tab", name="Ask StreetMind").click(timeout=20000)
        page.wait_for_timeout(1500)
        chat = page.locator('[data-testid="stChatInput"] textarea').first
        chat.click(timeout=20000)
        chat.fill(CHAT_QUESTION)
        page.wait_for_timeout(500)
        chat.press("Enter")
        try:
            page.wait_for_function(
                "() => document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= 2",
                timeout=300000,
            )
        except Exception as exc:
            errors.append(f"chat reply not found: {exc}")
        wait_idle(page, 240000)
        page.wait_for_timeout(3000)
        capture(page, "ui_05_ask_streetmind_chat.png")

        # ---------- ui_06 models & datasets ----------
        log("[ui_06] Models And Datasets")
        goto_page(page, "Models_And_Datasets")
        collapse_sidebar(page)
        page.wait_for_timeout(2500)
        capture(page, "ui_06_models_and_datasets.png")

        # ---------- ui_07 accuracy & benchmarks ----------
        log("[ui_07] Accuracy And Benchmarks")
        goto_page(page, "Accuracy_And_Benchmarks")
        collapse_sidebar(page)
        page.wait_for_timeout(3000)
        capture(page, "ui_07_accuracy_benchmarks.png")

        # ---------- ui_08 final look gallery ----------
        log("[ui_08] Final Look Gallery")
        goto_page(page, "Final_Look_Gallery")
        collapse_sidebar(page)
        page.wait_for_timeout(3000)
        capture(page, "ui_08_final_look_gallery.png")

        browser.close()

    if errors:
        log("\nERRORS:")
        for e in errors:
            log("  - " + e)
    else:
        log("\nAll captures completed without errors.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
