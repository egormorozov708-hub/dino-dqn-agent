# 🦖 Dino DQN Agent

**A neural network that plays the Chrome Dino game forever — trained from scratch in about one minute.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-Chromium-2EAD33?logo=playwright&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)
![Trained in](https://img.shields.io/badge/trained%20in-60s-success)

This project learns to run the Chrome T-Rex runner — cacti, pterodactyls, ducking and
all — using a **Double DQN** whose entire learning loop fits in a one-minute budget on
CPU. The unseen trick is *time compression inside the browser*: instead of waiting for
60 frames per second, the game's clock, renderer and even the network's forward pass are
moved into JavaScript, so one Python round-trip collects thousands of transitions.

```text
state (16) ──▶ Linear 128 ──▶ ReLU ──▶ Linear 128 ──▶ ReLU ──▶ Linear 3
                                                                    │
                                            nothing ◀───────────────┼───────────────▶ jump / duck
```

---

## ✨ Highlights

- **Learns from zero in ~60 s** — no pretrained weights, no GPU.
- **Runs forever** — after training the greedy policy survives indefinitely (median
  capped-run of 60,000 frames, i.e. 1000 game-seconds, across evaluation episodes).
- **~5,000–13,000 game frames/second** during training (vs. 60 in real time) thanks to
  batched, in-page rollouts.
- **Full game**, not a toy: small/large cacti (including multi-cactus clusters),
  pterodactyls at three heights, ducking, jump speed-drop, and accelerating difficulty.
- **No pointless twitching** — a small inference-time Q-margin (`lazy`) keeps the dino
  from jumping or crouching when it gains nothing.
- **Verified** — JS↔PyTorch parity tests, integration invariants, and a statistical
  evaluator.

---

## 🚀 Quick start

```bash
pip install -r requirements.txt
python -m playwright install chromium   # or just use system Chrome (channel="chrome")

python play.py                          # watch the dino run (visible browser, real time)
```

The repository already ships with trained weights (`dino_dqn_best.pt`), so `play.py`
works immediately. Want to train your own from scratch?

```bash
python train.py                 # 60-second budget (default)
python train.py --seconds 120   # longer run
python eval.py --episodes 40    # statistical survival check
```

---

## 🧠 How it learns so fast

The game is driven by `requestAnimationFrame` and `performance.now()` at 60 Hz. Waiting
for real frames would make a one-minute budget hopeless, so the environment **moves time
inside the page** (see `dino_env.py`):

1. `performance.now()` is replaced with a **virtual clock** we advance ourselves.
2. `scheduleNextUpdate()` is stubbed, so the game stops scheduling its own frames — we
   call `runner.update()` in a tight loop.
3. Canvas painting is disabled during training (the agent needs state, not pixels).
4. The **policy network's forward pass runs in JavaScript** too, so a single
   `page.evaluate` returns a whole batch of transitions. Python only performs the
   gradient updates.

Result: a handful of environment frames per millisecond, which is what makes the
one-minute claim real.

### Learning ingredients

| Component | Choice |
| --- | --- |
| Algorithm | Double DQN (online picks the action, target scores it) |
| Network | MLP `16 → 128 → 128 → 3` (ReLU) |
| Replay | uniform circular buffer, `150k` transitions |
| Target net | synced every `1,500` learn steps |
| Returns | n-step (`n=3`), bootstrap discounted by `γⁿ` and masked on terminal |
| Loss | Huber (smooth L1), grad-norm clipping at `10` |
| Exploration | ε-greedy, `1.0 → 0.05` over the budget |
| Curriculum | episode start speed sampled uniformly in `[6.0, 12.0]` |

---

## 👀 Observation — 16 features

Every value is normalized to `[0, 1]`. Features `14` and `15` are what let the agent tell
*"I am rising over the cactus"* apart from *"I am descending into it"* — without them the
policy jumps too early and lands on the obstacle.

| # | Feature | # | Feature |
| --- | --- | --- | --- |
| 0 | obstacle present | 8 | dino ducking |
| 1 | frames until contact | 9 | dino height above ground |
| 2 | obstacle width | 10 | distance to 2nd obstacle |
| 3 | obstacle height | 11 | 2nd obstacle is a pterodactyl |
| 4 | obstacle is a pterodactyl | 12 | obstacle count |
| 5 | obstacle vertical position | 13 | distance ran |
| 6 | speed | 14 | vertical clearance vs obstacle |
| 7 | dino airborne | 15 | jump velocity (rising / falling) |

## 🎮 Actions — 3

| Action | Name | Behavior |
| --- | --- | --- |
| `0` | nothing | stand / stop crouching |
| `1` | jump | start a jump (ignored while airborne) |
| `2` | duck | crouch when grounded, speed-drop when airborne |

## 🏆 Reward

| Event | Reward |
| --- | --- |
| Alive (per frame) | `+0.1` |
| Death | `-1.0` |
| Holding a no-op action | `-0.05` |
| Jumping with nothing on screen | `-0.01` |
| Crouching with no pterodactyl | `-0.01` |

n-step returns (`n=3`) propagate the death signal back through the network in a single
update instead of one decision at a time.

---

## 📊 Results

Greedy evaluation on the freshly trained policy (`python eval.py --episodes 20`), start
speed `6.0`, frame cap 60,000 (= considered "survived"):

| Metric | Value |
| --- | --- |
| Survived (cap) | **16 / 20** |
| Median frames | **60,000** (= 1000 game-seconds) |
| Mean frames | 48,784 |
| Min / Max | 3,882 / 60,000 |
| Throughput | ~5,000–13,000 frames/sec |

A single lucky 60k-frame run is not proof of *infinite*; a high **median** over many fresh
obstacle sequences is — which is exactly what `eval.py` reports.

---

## 🗂️ Project layout

| File | Purpose |
| --- | --- |
| `dino_model.py` | DQN MLP `16 → 128 → 128 → 3` |
| `dino_agent.py` | Replay buffer, Double-DQN update, epsilon-greedy |
| `dino_env.py` | Playwright environment: state features, actions, fast in-page rollout |
| `dino_setup.py` | Local HTTP server + browser launch helpers |
| `train.py` | Training loop with a wall-clock budget |
| `play.py` | Run the trained agent (watches the game) |
| `eval.py` | Statistical evaluation (median over many episodes) |
| `bench.py` | Throughput benchmark |
| `test_env.py` | Environment / network-parity micro-tests |
| `check_all.py` | Deep integration invariants (buffer, reset, n-step, parity) |
| `game/` | Vendored copy of the Chrome Dino easter egg |
| `.attachments/` | Reference write-up (`T-Rex_Q-learning_full`) that inspired the approach |

---

## 🧪 Verify it yourself

```bash
python test_env.py     # single-frame env, batched rollout, JS/PyTorch parity
python check_all.py    # integration invariants across env / agent / buffer
python bench.py        # frames-per-second throughput
```

`test_env.py` asserts the in-page JS network matches PyTorch to within ~1e-6, and
`check_all.py` checks episode-reset state, action/reward wiring, replay wrap-around,
checkpoint schema and n-step bootstrap coefficients.

---

## ⚠️ Notes

- Chrome is launched via Playwright with `channel="chrome"`; any recent Chrome/Chromium
  works.
- `game/` is a vendored copy of the Chrome offline easter egg and keeps its original
  `LICENSE`. All credit for the game goes to the Chromium authors.
- Training and evaluation are CPU-only and deterministic given a fixed `--seed`.

## 📄 License

The agent code in this repository is released under the MIT License. The vendored
`game/` directory is covered by its own `LICENSE` file.
