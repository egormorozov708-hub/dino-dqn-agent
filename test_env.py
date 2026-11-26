"""Micro-tests for the environment layer.

Run: python test_env.py
Checks: single-frame env stepping, fast batched rollout, and that the in-page
JS network produces the same Q-values as the PyTorch network.
"""

from __future__ import annotations

import numpy as np
import torch

from dino_env import DinoEnv, FastDinoEnv, NUM_ACTIONS, STATE_DIM
from dino_model import DQN
from dino_setup import game_server, launch_browser, new_game_page
from playwright.sync_api import sync_playwright


def main() -> None:
    with game_server() as url, sync_playwright() as p:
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

        # --- fast env: rollout ------------------------------------------
        fast = FastDinoEnv(page)
        model = DQN(STATE_DIM, NUM_ACTIONS)
        fast.set_weights(model.state_dict())
        out = fast.rollout([4] * 3000, epsilon=0.2)
        assert out["states"].shape == (3000, STATE_DIM), out["states"].shape
        assert out["actions"].shape == (3000,)
        assert set(np.unique(out["actions"]).tolist()) <= set(range(NUM_ACTIONS))
        assert out["rewards"].max() <= 4.0 and out["rewards"].min() >= -10.0
        print(f"fast rollout ok: frames={out['frames']} episodes={out['episodes']} "
              f"best_dist={out['best']:.0f} jumps={out['jumps']} "
              f"ducks={out['ducks']} nothing={out['noth']}")

        # --- JS network vs PyTorch network ------------------------------
        x = np.random.RandomState(0).rand(STATE_DIM).astype(np.float32)
        js_q = page.evaluate("(x) => window.__fast.qvalues(x)", x.tolist())
        with torch.no_grad():
            torch_q = model(torch.as_tensor(x).unsqueeze(0)).squeeze(0).tolist()
        max_diff = max(abs(a - b) for a, b in zip(js_q, torch_q))
        assert max_diff < 1e-3, f"JS vs torch mismatch: {js_q} vs {torch_q}"
        print(f"network parity ok: max|js-torch| = {max_diff:.2e}")

        browser.close()


if __name__ == "__main__":
    main()
