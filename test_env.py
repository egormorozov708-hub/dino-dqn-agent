"""Micro-tests for the environment layer.

Run: python test_env.py            # live wayou.github.io page
     python test_env.py --mirror   # offline exact wayou mirror (CI)

Checks: single-frame env stepping, batched rollout, keyboard-only actions, that
the in-page JS network produces the same Q-values as the PyTorch network, and
that the live path really runs the game's own real-time loop.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from dino_env import DinoEnv, FastDinoEnv, LiveDinoEnv, NUM_ACTIONS, STATE_DIM
from dino_model import DQN
from dino_setup import game_url, launch_browser, new_game_page
from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", action="store_true",
                        help="use the offline exact wayou mirror")
    args = parser.parse_args()

    url = game_url(prefer_mirror=args.mirror)
    print("page:", url)
    with sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        page = new_game_page(browser, url)

        # --- single-frame env -------------------------------------------
        env = DinoEnv(page)
        s = env.reset()
        assert len(s) == STATE_DIM, f"state dim {len(s)} != {STATE_DIM}"
        assert all(0.0 <= v <= 1.0 for v in s), f"state not normalized: {s}"
        frames = 0
        for _ in range(400):
            _, _, done, _ = env.step(0)
            frames += 1
            if done:
                env.reset()
        print(f"step env ok: {frames} frames, state dim {len(s)}, "
              f"sample state {[round(v, 3) for v in s[:6]]}")

        # Keyboard actions really move the dino: Space lifts it off the
        # ground, ArrowDown crouches it while it is grounded.
        env.reset()
        env.step(1)
        assert env.read()["airborne"] is True, "Space did not start a jump"
        for _ in range(45):
            env.step(0)
        assert env.read()["airborne"] is False, "dino never landed"
        env.step(2)
        assert env.read()["ducking"] is True, "ArrowDown did not crouch"
        env.step(0)
        assert env.read()["ducking"] is False, "ArrowDown release did not stand up"
        print("keyboard actions ok: jump / land / duck / stand")

        # --- fast env: rollout ------------------------------------------
        fast = FastDinoEnv(page)
        model = DQN(STATE_DIM, NUM_ACTIONS)
        fast.set_weights(model.state_dict())
        fast.set_start_speed(6.0)
        out = fast.rollout([4] * 3000, epsilon=0.2)
        assert out["states"].shape == (3000, STATE_DIM), out["states"].shape
        assert out["actions"].shape == (3000,)
        assert set(np.unique(out["actions"]).tolist()) <= set(range(NUM_ACTIONS))
        assert np.isfinite(out["rewards"]).all(), "non-finite rollout reward"
        assert out["frames"] >= 3000, "rollout lost frames"
        print(f"fast rollout ok: frames={out['frames']} episodes={out['episodes']} "
              f"best_dist={out['best']:.0f} jumps={out['jumps']} "
              f"ducks={out['ducks']} speed_drops={out['speed_drops']} "
              f"nothing={out['noth']}")

        # --- behaviour metrics are produced -----------------------------
        assert out["airborne"] >= 0 and out["duck"] >= 0
        assert out["unnecessary_jumps"] >= 0 and out["unnecessary_ducks"] >= 0
        print(f"metrics ok: air={out['airborne']} duck={out['duck']} "
              f"badJ={out['unnecessary_jumps']} badD={out['unnecessary_ducks']}")

        # --- JS network vs PyTorch network ------------------------------
        x = np.random.RandomState(0).rand(STATE_DIM).astype(np.float32)
        js_q = page.evaluate("(x) => window.__fast.qvalues(x)", x.tolist())
        with torch.no_grad():
            torch_q = model(torch.as_tensor(x).unsqueeze(0)).squeeze(0).tolist()
        max_diff = max(abs(a - b) for a, b in zip(js_q, torch_q))
        assert max_diff < 1e-3, f"JS vs torch mismatch: {js_q} vs {torch_q}"
        print(f"network parity ok: max|js-torch| = {max_diff:.2e}")

        # --- live mode: the game's own real-time loop -------------------
        page2 = new_game_page(browser, url)
        live = LiveDinoEnv(page2)
        live.set_weights(model.state_dict())
        live.start()
        d0 = page2.evaluate("() => Runner.instance_.distanceRan")
        time.sleep(0.5)
        d1 = page2.evaluate("() => Runner.instance_.distanceRan")
        assert d1 > d0, "live game did not advance in real time"
        print(f"live mode ok: distance advanced {d1 - d0:.0f} px in 0.5 s")

        browser.close()
    print("SMOKE OK")


if __name__ == "__main__":
    main()
