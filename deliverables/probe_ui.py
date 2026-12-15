"""Probe Streamlit DOM selectors on the live frontend."""

from __future__ import annotations

import json

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8501"


def main() -> None:
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        pg.goto(URL, wait_until="networkidle")
        pg.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=60000)
        pg.wait_for_timeout(2500)

        info = pg.evaluate(
            """() => {
            const q = (s) => Array.from(document.querySelectorAll(s)).map(e => ({
                tag: e.tagName, txt: (e.innerText||e.getAttribute('aria-label')||'').slice(0,60),
                cls: (e.className||'').toString().slice(0,60)
            }));
            return {
              title: document.title,
              sidebarNav: q('[data-testid="stSidebarNav"] a, [data-testid="stSidebarNav"] button, [data-testid="stSidebarNav"] li'),
              sidebarNavRaw: (document.querySelector('[data-testid="stSidebarNav"]')||{}).outerHTML?.slice(0,1200),
              pageLinks: q('[data-testid="stPageLink"], a[href*="page"]'),
              menuBtn: q('[data-testid="stMenuButton"], [data-testid="stHeader"] button'),
              collapse: q('[data-testid="stSidebarCollapseButton"], [data-testid="stSidebar"] button'),
              tabs: q('[role="tab"]'),
              buttons: q('[data-testid="stButton"] button').slice(0,30),
              fileInputs: q('input[type="file"]'),
              chatInput: q('[data-testid="stChatInput"] textarea, [data-testid="stChatInput"]'),
              appTest: !!document.querySelector('[data-testid="stAppViewContainer"]'),
            };
        }"""
        )
        print(json.dumps(info, indent=1, ensure_ascii=False))
        b.close()


if __name__ == "__main__":
    main()
