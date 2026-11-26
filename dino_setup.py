"""Shared setup helpers: local game server and Playwright browser launch."""

from __future__ import annotations

import contextlib
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
GAME_URL = "http://127.0.0.1:8000/game/index.html"
SERVER_PORT = 8000


def _port_open(host: str, port: int) -> bool:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((host, port)) == 0


@contextlib.contextmanager
def game_server(port: int = SERVER_PORT):
    """Serve the project directory over HTTP for the duration of the block.

    Reuses an already-running server on the port; otherwise starts one.
    """
    if _port_open("127.0.0.1", port):
        yield f"http://127.0.0.1:{port}/game/index.html"
        return

    proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(40):
            if _port_open("127.0.0.1", port):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"Local game server failed to start on port {port}")
        yield f"http://127.0.0.1:{port}/game/index.html"
    finally:
        proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5)


def launch_browser(playwright, headless: bool = True):
    """Launch a Chrome-family browser that can run the Dino game."""
    return playwright.chromium.launch(
        channel="chrome",
        headless=headless,
        args=["--disable-gpu", "--disable-extensions", "--mute-audio"],
    )


def new_game_page(browser, url: str, width: int = 800, height: int = 600):
    """Open the game page and wait until Runner.instance_ exists."""
    page = browser.new_page(viewport={"width": width, "height": height})
    page.goto(url, wait_until="load")
    page.wait_for_function(
        "() => window.Runner && window.Runner.instance_ "
        "&& window.Runner.instance_.horizon && window.Runner.instance_.tRex",
        timeout=20000,
    )
    return page
