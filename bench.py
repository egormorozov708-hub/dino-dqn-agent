"""Performance check: throughput of the batched in-page rollout.

This is the honest measurement that decides whether a one-minute budget is
realistic. It uses random weights (inference only) and reports frames/sec and
the resulting wall time for a fixed frame budget.
"""

from __future__ import annotations

import time

from dino_env import FastDinoEnv, NUM_ACTIONS, STATE_DIM
from dino_model import DQN
from dino_setup import game_server, launch_browser, new_game_page
from playwright.sync_api import sync_playwright

FRAMES = 200_000  # one real-time minute is 3600 frames; we want orders more


def main() -> None:
    with game_server() as url, sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        page = new_game_page(browser, url)
        fast = FastDinoEnv(page)
        fast.set_weights(DQN(STATE_DIM, NUM_ACTIONS).state_dict())

        # warm up
        fast.rollout([4] * 500, 0.5)

        t0 = time.perf_counter()
        out = fast.rollout([4] * FRAMES, epsilon=0.3)
        wall = time.perf_counter() - t0

        print(f"frames       : {out['frames']:,}")
        print(f"decisions    : {out['decisions']:,}")
        print(f"episodes     : {out['episodes']:,}")
        print(f"wall seconds : {wall:.2f}")
        print(f"frames/sec   : {out['frames'] / wall:,.0f}")
        print(f"frames/min   : {out['frames'] / wall * 60:,.0f}")
        print(f"best distance: {out['best']:.0f}")

        browser.close()


if __name__ == "__main__":
    main()
