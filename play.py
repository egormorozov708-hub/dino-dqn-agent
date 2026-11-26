"""Run the trained Dino agent, ideally forever.

Loads ``dino_dqn_best.pt`` and drives the real game with a greedy policy and no
step budget. By default the browser window is visible so you can watch the dino run.

    python play.py                     # visible, real time, runs until you stop it
    python play.py --max-frames 500000 # safety cap
    python play.py --headless          # no window
    python play.py --turbo             # as fast as possible (no real-time pacing)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dino_env import NUM_ACTIONS, STATE_DIM, FastDinoEnv
from dino_model import DQN
from dino_setup import game_server, launch_browser, new_game_page
from playwright.sync_api import sync_playwright

MODEL_PATH = Path("dino_dqn_best.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the trained Dino agent.")
    parser.add_argument("--model", type=str, default=str(MODEL_PATH))
    parser.add_argument("--headless", action="store_true",
                        help="run without a visible window")
    parser.add_argument("--turbo", action="store_true",
                        help="no real-time pacing; run as fast as the machine allows")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="safety cap on frames (0 = unlimited)")
    parser.add_argument("--start-speed", type=float, default=6.0,
                        help="episode start speed (game default is 6.0)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"No trained model at {model_path}. Run: python train.py")
        sys.exit(1)

    # Load weights into a local network just to get the state dict.
    net = DQN(STATE_DIM, NUM_ACTIONS)
    import torch
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["online"])

    with game_server() as url, sync_playwright() as p:
        browser = launch_browser(p, headless=args.headless)
        page = new_game_page(browser, url)
        # Visible run paints; turbo still paints but is not paced by real time.
        fast = FastDinoEnv(page, stub_paint=False)
        fast.set_start_speed(args.start_speed)
        fast.set_weights(net.state_dict())
        fast.reset()

        headless = args.headless
        target_frame_s = 1.0 / 60.0  # real-time pacing
        total_frames = 0
        episode_frames = 0
        episode_start = time.perf_counter()
        best = 0.0

        print("Dino is running. Press Ctrl+C to stop.")
        try:
            while True:
                t_loop = time.perf_counter()
                res = fast.step(1)
                total_frames += 1
                episode_frames += 1
                if res["distance"] > best:
                    best = res["distance"]

                if res["crashed"]:
                    wall = time.perf_counter() - episode_start
                    print(f"  crashed at distance {res['distance']:.0f} "
                          f"after {episode_frames} frames "
                          f"({episode_frames / 60:.1f} game-s, {wall:.1f} wall-s)")
                    fast.reset()
                    episode_frames = 0
                    episode_start = time.perf_counter()

                if episode_frames % 600 == 0 and episode_frames > 0:
                    print(f"  distance {res['distance']:.0f}  "
                          f"speed {res['speed']:.1f}  frames {total_frames}")

                if args.max_frames and total_frames >= args.max_frames:
                    print(f"Reached frame cap ({args.max_frames}).")
                    break

                if not args.turbo:
                    # Pace the loop to real 60 Hz so the run looks natural.
                    rest = target_frame_s - (time.perf_counter() - t_loop)
                    if rest > 0:
                        time.sleep(rest)
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            print(f"Best distance this session: {best:.0f}")
            browser.close()


if __name__ == "__main__":
    main()
