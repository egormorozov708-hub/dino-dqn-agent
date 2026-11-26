"""Train the Dino DQN agent inside a wall-clock budget.

The heavy lifting happens inside the browser: ``FastDinoEnv.rollout`` runs the
game *and* the policy network in JavaScript, returning whole batches of
transitions after a single round-trip. Python only performs gradient updates,
so thousands of environment frames are processed per second.

A short curriculum raises the episode start speed over time. Birds only appear
at speed >= 8.5, so starting faster makes the agent meet (and practise) ducks
within the time budget instead of dying to cacti first. The ramp is quadratic
so early training stays easy and long enough for the agent to learn to survive.

Usage:
    python train.py                     # 60-second budget (default)
    python train.py --seconds 120       # longer run
    python train.py --seconds 60 --resume
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from dino_agent import DinoAgent
from dino_env import NUM_ACTIONS, STATE_DIM, FastDinoEnv
from dino_setup import game_server, launch_browser, new_game_page
from playwright.sync_api import sync_playwright

MODEL_PATH = Path("dino_dqn.pt")
BEST_PATH = Path("dino_dqn_best.pt")
LOG_PATH = Path("stats/train_log.csv")
EVAL_PATH = Path("stats/eval_log.csv")

# Training hyperparameters (all overridable from the CLI).
DEFAULTS = dict(
    rollout_decisions=3000,  # decisions collected per Python round-trip
    lr=3e-4,
    updates=400,             # gradient steps per rollout batch
    min_buffer=6000,         # transitions before learning starts
    batch_size=512,
    skip_start=4,            # frame-skip at t=0 (coarse, fast early learning)
    skip_end=1,              # frame-skip at t=budget (full 60 Hz control)
    epsilon_start=1.0,
    epsilon_end=0.05,
    death_penalty=-1.0,      # terminal penalty (kept small: --1 is enough to avoid)
    alive_reward=0.1,        # per-frame reward for staying alive
    waste_penalty=-0.05,     # penalty for holding a no-op action (anti-spam)
    duck_waste=-0.01,        # extra penalty for ducking with no bird on screen
    jump_waste=-0.01,        # extra penalty for jumping with no obstacle on screen
    nstep=3,                 # n-step return horizon (faster credit assignment)
    gamma=0.99,              # discount factor (used in the n-step target)
    start_speed_min=6.0,     # episode start speed sampled uniformly in
    start_speed_max=12.0,    #   [min, max]; >=8.5 spawns pterodactyls
    eval_every=10.0,         # seconds between greedy evaluations
    eval_decisions=60_000,   # decision cap for one greedy evaluation episode
    save_every=20.0,
)


def eps_for(progress: float) -> float:
    progress = min(max(progress, 0.0), 1.0)
    return DEFAULTS["epsilon_start"] * (
        DEFAULTS["epsilon_end"] / DEFAULTS["epsilon_start"]
    ) ** progress


def curriculum_speed(progress: float, lo: float, hi: float) -> float:
    """Quadratic ramp from lo to hi, keeping early training easy."""
    progress = min(max(progress, 0.0), 1.0)
    return lo + (hi - lo) * (progress ** 2)


def skip_for(progress: float, skip_start: int, skip_end: int) -> int:
    """Linear frame-skip ramp from coarse to fine control."""
    progress = min(max(progress, 0.0), 1.0)
    return max(1, round(skip_start + (skip_end - skip_start) * progress))


def evaluate(fast: FastDinoEnv, weights: dict, start_speed: float,
             max_decisions: int, frame_skip: int) -> dict:
    fast.set_start_speed(start_speed)
    fast.set_weights(weights)
    return fast.evaluate(max_decisions, frame_skip)


def robust_eval(fast: FastDinoEnv, weights: dict, start_speed: float,
                max_decisions: int, episodes: int = 3) -> dict:
    """Median-of-N greedy evaluation.

    A single lucky episode is not evidence of an infinite policy, so best-model
    selection uses several episodes and the median survival.
    """
    fast.set_start_speed(start_speed)
    fast.set_weights(weights)
    frames = []
    for _ in range(episodes):
        res = fast.evaluate(max_decisions, 1)
        frames.append(res["frames"])
    frames.sort()
    med = frames[len(frames) // 2]
    return {"frames": med, "all": frames, "crashed": med < max_decisions}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Dino DQN agent.")
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="wall-clock training budget in seconds")
    parser.add_argument("--resume", action="store_true",
                        help="load an existing dino_dqn.pt before training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rollout-decisions", type=int, default=DEFAULTS["rollout_decisions"])
    parser.add_argument("--updates", type=int, default=DEFAULTS["updates"])
    parser.add_argument("--skip-start", type=int, default=DEFAULTS["skip_start"])
    parser.add_argument("--skip-end", type=int, default=DEFAULTS["skip_end"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--death-penalty", type=float, default=DEFAULTS["death_penalty"])
    parser.add_argument("--alive-reward", type=float, default=DEFAULTS["alive_reward"])
    parser.add_argument("--waste-penalty", type=float, default=DEFAULTS["waste_penalty"])
    parser.add_argument("--duck-waste", type=float, default=DEFAULTS["duck_waste"])
    parser.add_argument("--jump-waste", type=float, default=DEFAULTS["jump_waste"])
    parser.add_argument("--nstep", type=int, default=DEFAULTS["nstep"])
    parser.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    parser.add_argument("--speed-max", type=float, default=DEFAULTS["start_speed_max"])
    parser.add_argument("--speed-min", type=float, default=DEFAULTS["start_speed_min"])
    parser.add_argument("--random-start", action="store_true",
                        default=True,
                        help="randomize the episode start speed uniformly in "
                             "[speed-min, speed-max] (default)")
    parser.add_argument("--ramp", dest="random_start", action="store_false",
                        help="use the quadratic speed ramp instead of randomizing")
    parser.add_argument("--fixed-speed", action="store_true",
                        help="train at a constant start speed (--speed-min) for "
                             "the whole run, matching the game's real default")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    agent = DinoAgent(STATE_DIM, NUM_ACTIONS, lr=args.lr,
                      gamma=args.gamma, batch_size=DEFAULTS["batch_size"])
    if args.resume and agent.load(MODEL_PATH):
        print(f"Resumed from {MODEL_PATH} ({agent.learn_steps} prior updates).")

    with game_server() as url, sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        page = new_game_page(browser, url)
        fast = FastDinoEnv(page)
        fast.set_death_penalty(args.death_penalty)
        fast.set_reward(args.alive_reward, args.waste_penalty)
        fast.set_duck_waste(args.duck_waste)
        fast.set_jump_waste(args.jump_waste)
        fast.set_nstep(args.gamma, args.nstep)

        log_file = open(LOG_PATH, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["elapsed_s", "frames", "fps", "episodes", "epsilon",
                             "speed_hi", "mean_loss", "best_dist", "mean_dist"])
        eval_file = open(EVAL_PATH, "w", newline="", encoding="utf-8")
        eval_writer = csv.writer(eval_file)
        eval_writer.writerow(["elapsed_s", "frames", "start_speed", "distance",
                              "frames_survived", "crashed"])

        start = time.perf_counter()
        total_frames = 0
        total_episodes = 0
        total_dist = 0.0
        best_dist = 0.0
        # Seed the best-policy bar with any existing checkpoint so a short run
        # cannot clobber a better model already on disk.
        best_eval_dist = -1.0
        if BEST_PATH.exists():
            try:
                prior = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
                prior_ev = robust_eval(fast, prior["online"], 6.0,
                                       DEFAULTS["eval_decisions"], episodes=3)
                best_eval_dist = prior_ev["frames"]
                print(f"Existing {BEST_PATH}: median {prior_ev['frames']} frames "
                      f"{prior_ev['all']} (will only overwrite if beaten).")
            except Exception as exc:  # noqa: BLE001 - corrupt/old checkpoint
                print(f"Could not evaluate existing {BEST_PATH}: {exc}")
            finally:
                fast.set_weights(agent.online.state_dict())
        last_eval = 0.0
        last_save = 0.0

        print(f"Training for {args.seconds:.0f}s (device={agent.device}, "
              f"updates/rollout={args.updates}, rollout={args.rollout_decisions}dec, "
              f"skip={args.skip_start}->{args.skip_end})...")

        while True:
            elapsed = time.perf_counter() - start
            if elapsed >= args.seconds:
                break
            progress = elapsed / args.seconds

            epsilon = eps_for(progress)
            # Speed curriculum. By default the episode start speed ramps
            # quadratically (gentle early, holding above the 8.5 bird threshold
            # later). With --random-start it is instead sampled uniformly from
            # [speed-min, speed-max] every episode, which trains one policy that
            # is robust across the whole speed range.
            if args.fixed_speed:
                speed = args.speed_min
                fast.set_start_speed(speed)
            elif args.random_start:
                speed = args.speed_max
                fast.set_speed_range(args.speed_min, args.speed_max)
            else:
                speed = curriculum_speed(min(1.0, progress * 1.5),
                                         args.speed_min, args.speed_max)
                fast.set_start_speed(speed)
            skip = skip_for(progress, args.skip_start, args.skip_end)

            skips = [skip] * args.rollout_decisions
            batch = fast.rollout(skips, epsilon)
            total_frames += batch["frames"]
            total_episodes += batch["episodes"]
            total_dist += batch["sum_dist"]
            best_dist = max(best_dist, batch["best"])

            agent.buffer.push_batch(batch)

            losses = []
            for _ in range(args.updates):
                loss = agent.maybe_learn(DEFAULTS["min_buffer"])
                if loss is not None:
                    losses.append(loss)
            mean_loss = float(np.mean(losses)) if losses else 0.0

            fast.set_weights(agent.online.state_dict())

            elapsed = time.perf_counter() - start
            fps = total_frames / max(elapsed, 1e-9)
            mean_dist = total_dist / max(total_episodes, 1)
            log_writer.writerow([f"{elapsed:.2f}", total_frames, f"{fps:.0f}",
                                 total_episodes, f"{epsilon:.3f}", f"{speed:.2f}",
                                 f"{mean_loss:.4f}", f"{best_dist:.0f}",
                                 f"{mean_dist:.0f}"])
            log_file.flush()
            print(f"[{elapsed:5.1f}s] eps={epsilon:.2f} speed={speed:.1f} "
                  f"frames={total_frames:>7,} epsd={total_episodes:>4} "
                  f"loss={mean_loss:6.3f} best={best_dist:5.0f} "
                  f"mean={mean_dist:5.0f} fps={fps:,.0f}")

            if elapsed - last_eval >= DEFAULTS["eval_every"]:
                last_eval = elapsed
                # Evaluate at the game's default speed with several episodes;
                # the median guards against selecting a lucky single run.
                ev = robust_eval(fast, agent.online.state_dict(), 6.0,
                                 DEFAULTS["eval_decisions"], episodes=3)
                flag = "CRASH" if ev["crashed"] else "SURVIVED"
                print(f"    eval@6.0: median={ev['frames']} frames "
                      f"{ev['all']} {flag}")
                eval_writer.writerow([f"{elapsed:.2f}", total_frames,
                                      "6.00", "", ev["frames"], ev["crashed"]])
                eval_file.flush()
                agent.save(MODEL_PATH)
                # Keep the best-scoring greedy policy, not just the latest.
                if ev["frames"] > best_eval_dist:
                    best_eval_dist = ev["frames"]
                    agent.save(BEST_PATH)
                    print(f"    new best policy saved (median={ev['frames']})")
                last_save = elapsed

            if elapsed - last_save >= DEFAULTS["save_every"]:
                last_save = elapsed
                agent.save(MODEL_PATH)

        agent.save(MODEL_PATH)
        # Prefer the best policy found during training if it beats the last one.
        last_eval_res = evaluate(fast, agent.online.state_dict(), 6.0,
                                 DEFAULTS["eval_decisions"], 1)
        if best_eval_dist >= 0 and last_eval_res["frames"] <= best_eval_dist:
            if agent.load(BEST_PATH):
                # Keep the on-disk "latest" checkpoint consistent with the
                # policy that was actually selected, so a later --resume
                # continues from the best model rather than a worse last one.
                agent.save(MODEL_PATH)
                print(f"Restored best policy (frames={best_eval_dist}).")
        log_file.close()
        eval_file.close()

        # Final evaluation at the game's default start speed.
        final = evaluate(fast, agent.online.state_dict(), 6.0,
                         DEFAULTS["eval_decisions"], 1)
        print("\nFinal evaluation (start speed 6.0, greedy):")
        print(f"  distance ran : {final['distance']:.0f}")
        print(f"  frames alive : {final['frames']} "
              f"({final['frames'] / 60:.1f} game-seconds)")
        print(f"  crashed      : {final['crashed']}")
        print(f"  model saved  : {MODEL_PATH}")
        print(f"  log          : {LOG_PATH}")

        browser.close()


if __name__ == "__main__":
    main()
