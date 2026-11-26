"""Statistical evaluation of a trained agent.

Runs many greedy episodes (each with a fresh random obstacle sequence) and
reports the survival distribution. A single lucky 60k-frame run is not proof of
"infinite"; a high *median* is.

    python eval.py --episodes 30 --start-speed 6.0
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from dino_env import FastDinoEnv, NUM_ACTIONS, STATE_DIM
from dino_model import DQN
from dino_setup import game_server, launch_browser, new_game_page
from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Dino agent.")
    parser.add_argument("--model", type=str, default="dino_dqn_best.pt")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--start-speed", type=float, default=6.0)
    parser.add_argument("--max-frames", type=int, default=60_000,
                        help="frame cap per episode (= considered 'survived')")
    args = parser.parse_args()

    path = Path(args.model)
    if not path.exists():
        raise SystemExit(f"No model at {path}. Run: python train.py")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = DQN(STATE_DIM, NUM_ACTIONS)
    net.load_state_dict(checkpoint["online"])

    with game_server() as url, sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        page = new_game_page(browser, url)
        fast = FastDinoEnv(page)
        fast.set_start_speed(args.start_speed)
        fast.set_weights(net.state_dict())

        results = []
        t0 = time.perf_counter()
        for i in range(args.episodes):
            ev = fast.evaluate(args.max_frames, 1)
            results.append(ev)
            tag = "SURVIVED" if not ev["crashed"] else "crashed "
            print(f"  ep {i + 1:>2}: {tag} frames={ev['frames']:>6} "
                  f"dist={ev['distance']:>7.0f}")
        wall = time.perf_counter() - t0

        frames = [r["frames"] for r in results]
        survived = sum(1 for r in results if not r["crashed"])
        print("\nSummary (start speed %.1f, %d episodes):" % (args.start_speed, args.episodes))
        print(f"  survived cap : {survived}/{args.episodes}")
        print(f"  median frames: {statistics.median(frames):.0f}")
        print(f"  mean frames  : {statistics.mean(frames):.0f}")
        print(f"  min frames   : {min(frames)}")
        print(f"  max frames   : {max(frames)}")
        print(f"  wall time    : {wall:.1f}s")

        browser.close()


if __name__ == "__main__":
    main()
