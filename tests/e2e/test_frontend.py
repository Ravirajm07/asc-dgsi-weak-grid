"""Browser end-to-end smoke test driving FastAPI backend + Vite React frontend."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT_DIR / "frontend"


def _wait_http(url: str, timeout_s: float = 40.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"Service did not become ready at {url}")


@pytest.mark.e2e
def test_frontend_live_assessment_and_tabs() -> None:
    env = os.environ.copy()
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.main:app", "--host", "127.0.0.1", "--port", "8011"],
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    vite_env = {**env, "VITE_API_TARGET": "http://127.0.0.1:8011"}
    frontend = subprocess.Popen(
        "npx vite --host 127.0.0.1 --port 5175 --strictPort",
        cwd=str(FRONTEND_DIR),
        env=vite_env,
        shell=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        _wait_http("http://127.0.0.1:8011/api/health", timeout_s=45.0)
        _wait_http("http://127.0.0.1:5175", timeout_s=45.0)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page_errors: list[str] = []
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto("http://127.0.0.1:5175", wait_until="networkidle")
            val_loc = page.get_by_test_id("asc-dgsi-value")
            val_loc.wait_for(state="visible", timeout=20000)

            page.get_by_test_id("eigenvalue-plot").wait_for(state="visible", timeout=15000)
            page.get_by_test_id("nyquist-plot").wait_for(state="visible", timeout=15000)
            initial_score = float(val_loc.inner_text().strip())
            assert 0.0 <= initial_score <= 1.0

            # Raise penetration from default 50% -> 90% and verify real-time recomputation
            slider = page.get_by_test_id("penetration-slider")
            slider.fill("90")
            page.wait_for_function(
                """(prev) => {
                    const el = document.querySelector('[data-testid="asc-dgsi-value"]');
                    if (!el) return false;
                    const v = parseFloat(el.textContent || '');
                    return !Number.isNaN(v) && Math.abs(v - prev) > 0.02;
                }""",
                arg=initial_score,
                timeout=15000,
            )
            high_pen_score = float(val_loc.inner_text().strip())
            assert high_pen_score < initial_score

            # Toggle dark/light theme
            page.get_by_label("Toggle theme").click()
            assert "bg-slate-50" in (page.locator("#root > div").first.get_attribute("class") or "")

            # Switch across tabs
            page.get_by_role("button", name="Network & Screening").click()
            page.get_by_text("System IRES Penetration").wait_for(state="visible", timeout=15000)

            page.get_by_role("button", name="Live Monitoring").click()
            page.get_by_text("Real-Time ASC–DGSI Trajectory").wait_for(state="visible", timeout=15000)

            page.get_by_role("button", name="Planning").click()
            page.get_by_text("Target IRES Penetration").wait_for(state="visible", timeout=15000)

            page.get_by_role("button", name="Results & Reproduction").click()
            page.get_by_text("Table 10: Method Accuracy").wait_for(state="visible", timeout=15000)

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            browser.close()
    finally:
        for proc in (frontend, backend):
            try:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
