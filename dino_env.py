"""Chrome Dino environment driven through Playwright.

The game runs on ``requestAnimationFrame`` + ``performance.now()`` at 60 Hz. To
train inside a one-minute budget we *compress time inside the page*:

* ``performance.now()`` is replaced by a virtual clock we advance ourselves.
* ``scheduleNextUpdate`` is stubbed, so the game no longer schedules its own
  frames -- we call ``runner.update()`` in a tight loop instead.
* Canvas painting is stubbed out; the agent only needs game state, not pixels.

Naively stepping one frame per ``page.evaluate`` round-trip only reaches ~800
frames/sec, so training uses a *batched* path: the network's forward pass is
also evaluated in JavaScript, letting the page run hundreds of steps and
collect a whole batch of transitions before returning to Python once. Python
only performs the gradient updates.

Two entry points are provided:

* :class:`DinoEnv`      -- single-frame ``reset``/``step`` (used to watch play).
* :class:`FastDinoEnv`  -- ``rollout``: batched, in-page, ~tens of thousands of
  frames per second (used for training).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from playwright.sync_api import Page

# ---------------------------------------------------------------------------
# Game constants (derived from the vendored game/index.js)
# ---------------------------------------------------------------------------
GAME_WIDTH = 600            # Runner.defaultDimensions.WIDTH
GAME_HEIGHT = 150           # Runner.defaultDimensions.HEIGHT
MAX_SPEED = 13.0            # Runner.config.MAX_SPEED
INITIAL_SPEED = 6.0         # Runner.config.SPEED
MAX_OBSTACLE_DIST = 600.0   # clamp for the "distance to obstacle" feature
MAX_DINO_HEIGHT = 96.0      # clamp for the dino's height above the ground
DISTANCE_SCALE = 20000.0    # clamp for the "distance ran" feature

ACTIONS = ("nothing", "jump", "duck")
NUM_ACTIONS = len(ACTIONS)

STATE_DIM = 16
STATE_FEATURES = (
    "obstacle_present", "frames_to_contact", "obstacle_width", "obstacle_height",
    "obstacle_is_bird", "obstacle_y_norm", "speed", "dino_airborne",
    "dino_ducking", "dino_height_frac", "dist_second", "second_is_bird",
    "obstacle_count", "distance_ran", "clearance", "jump_velocity",
)


# ---------------------------------------------------------------------------
# JavaScript: shared helpers (featurize + actions + episode reset)
# ---------------------------------------------------------------------------
_HELPERS_JS = r"""
function __clamp01(v){ return v < 0 ? 0 : (v > 1 ? 1 : v); }

function __featurize(){
    const r = window.Runner.instance_;
    const dino = r.tRex;
    const obs = r.horizon.obstacles || [];
    const o0 = obs[0] || null;
    const o1 = obs[1] || null;
    const dinoX = dino.xPos, groundY = dino.groundYPos;
    const F = new Array(16).fill(0.0);

    F[0] = o0 ? 1.0 : 0.0;
    if (o0) {
        // Frames until the obstacle reaches the dino (stationary in speed).
        F[1] = __clamp01(((o0.xPos - dinoX) / r.currentSpeed) / 60.0);
        F[2] = __clamp01(o0.width / 75.0);
        F[3] = __clamp01((o0.typeConfig.height || 0) / 50.0);
        F[4] = (o0.typeConfig.type === 'PTERODACTYL') ? 1.0 : 0.0;
        F[5] = __clamp01((150.0 - o0.yPos) / 150.0);
    } else {
        F[1] = 1.0;
    }
    F[6] = __clamp01((r.currentSpeed - 6.0) / 7.0);
    F[7] = dino.jumping ? 1.0 : 0.0;
    F[8] = dino.ducking ? 1.0 : 0.0;
    F[9] = __clamp01((groundY - dino.yPos) / 96.0);
    if (o1) {
        F[10] = __clamp01((o1.xPos - dinoX) / 600.0);
        F[11] = (o1.typeConfig.type === 'PTERODACTYL') ? 1.0 : 0.0;
    } else {
        F[10] = 1.0;
    }
    F[12] = __clamp01(obs.length / 3.0);
    F[13] = __clamp01(r.distanceRan / 20000.0);

    // Vertical clearance / overlap with the first obstacle. The agent has no
    // visual input, so these two features are what let it tell "I am rising
    // over the cactus" apart from "I am descending into the cactus". Without
    // them the policy jumps too early and lands on the obstacle.
    if (o0) {
        // Vertical clearance: positive when the dino's body top is above the
        // obstacle's top. Normalized to [0,1] with 0.5 = exactly level, which
        // is a useful landmark for "duck under this" vs "jump over this".
        const obTop = groundY - (o0.yPos + (o0.typeConfig.height || 0));  // up = +
        const dinoTop = groundY - dino.yPos - dino.config.HEIGHT;
        F[14] = __clamp01((dinoTop - obTop) / 100.0 + 0.5);
    } else {
        F[14] = 0.5;
    }
    F[15] = dino.jumping ? __clamp01((dino.jumpVelocity + 12.0) / 24.0) : 0.5;
    return F;
}

function __applyAction(a){
    const r = window.Runner.instance_;
    const dino = r.tRex;
    if (dino.ducking && a !== 2) { dino.setDuck(false); }
    if (a === 1) {
        if (!dino.jumping && !dino.ducking) { dino.startJump(r.currentSpeed); }
    } else if (a === 2) {
        if (dino.jumping) { dino.setSpeedDrop(); }
        else if (!dino.jumping && !dino.ducking) { dino.setDuck(true); }
    }
}

function __resetEpisode(){
    const r = window.Runner.instance_;
    window.__vt = 0;
    r.config.CLEAR_TIME = 0;   // obstacles spawn immediately (training speed-up)
    r.playing = true;
    r.activated = true;
    r.playingIntro = false;
    r.crashed = false;
    r.paused = false;
    r.runningTime = 4e7;       // past CLEAR_TIME: obstacles active right away
    r.distanceRan = 0;
    if (window.__startSpeedMin != null) {
        // Domain randomization: start each episode at a random speed so the
        // agent meets birds (speed >= 8.5) and high-speed cacti every episode.
        r.currentSpeed = window.__startSpeedMin +
            Math.random() * (window.__startSpeedMax - window.__startSpeedMin);
    } else {
        r.currentSpeed = (window.__startSpeed != null) ? window.__startSpeed : r.config.SPEED;
    }
    r.time = window.__vt;
    r.horizon.reset();
    r.tRex.reset();
    // Night mode is toggled by distance travelled and lives on the Runner, not
    // in horizon.reset(); clearing it here keeps every episode starting in the
    // normal (light) palette instead of inheriting a finished episode's theme.
    if (r.invert) { r.invert(true); }
    // The game's intro animation slides the dino from x=0 to START_X_POS and
    // grows the container from 44px to full width; we skip the intro, so do both
    // directly. Without the width the container stays clipped to 44px and the
    // game is invisible when watched in a real browser.
    r.tRex.xPos = r.tRex.config.START_X_POS;
    r.tRex.yPos = r.tRex.groundYPos;
    if (r.containerEl) {
        r.containerEl.style.webkitAnimation = '';
        r.containerEl.style.width = r.dimensions.WIDTH + 'px';
        r.containerEl.style.height = r.dimensions.HEIGHT + 'px';
    }
    // Hide the game's own "Press Space to start" overlay: we drive the dino
    // from JS, so it would otherwise sit on top of the running game.
    const msg = document.getElementById('messageBox');
    if (msg) { msg.style.visibility = 'hidden'; }
}

// Full one-time setup: virtual clock, no rAF. Paints only when stubPaint=false.
function __install(stubPaint){
    const r = window.Runner.instance_;
    if (!r) { return { ok: false, reason: 'NO_RUNNER' }; }
    window.__vt = 0;
    performance.now = function () { return window.__vt; };
    r.scheduleNextUpdate = function () { this.updatePending = false; };
    if (r.raqId) { cancelAnimationFrame(r.raqId); r.raqId = 0; }
    if (stubPaint) {
        const ctx = r.canvasCtx;
        if (ctx) { ctx.drawImage = function () {}; ctx.clearRect = function () {}; }
    }
    __resetEpisode();
    return { ok: true };
}
"""


def _iife(js: str, tail: str) -> str:
    """Wrap a chunk of declarations plus a tail expression in an IIFE."""
    return "(() => {\n" + js + "\nreturn (" + tail + ");\n})()"


# ---------------------------------------------------------------------------
# JavaScript: single-frame env (for watching)
# ---------------------------------------------------------------------------
_STEP_ENV_JS = _HELPERS_JS + r"""
window.__env = {
    reset(){ __resetEpisode(); return __featurize(); },
    step(a){ __applyAction(a); window.__vt += 1000/60; window.Runner.instance_.update();
             return { s: __featurize(), dead: window.Runner.instance_.crashed,
                      dist: window.Runner.instance_.distanceRan }; },
    read(){ const r = window.Runner.instance_;
            return { dead: r.crashed, dist: r.distanceRan, speed: r.currentSpeed,
                     nObs: (r.horizon.obstacles||[]).length }; }
};
"""


# ---------------------------------------------------------------------------
# JavaScript: batched, in-page rollout with a JS copy of the network
# ---------------------------------------------------------------------------
_FAST_ENV_JS = _HELPERS_JS + r"""
const H = 128, IN = 16, OUT = 3;

function __forward(x, W1, B1, W2, B2, W3, B3, h1, h2){
    for (let i = 0; i < H; i++) {
        let s = B1[i]; const off = i * IN;
        for (let j = 0; j < IN; j++) { s += W1[off + j] * x[j]; }
        h1[i] = s > 0 ? s : 0;
    }
    for (let i = 0; i < H; i++) {
        let s = B2[i]; const off = i * H;
        for (let j = 0; j < H; j++) { s += W2[off + j] * h1[j]; }
        h2[i] = s > 0 ? s : 0;
    }
    let a0 = B3[0], a1 = B3[1], a2 = B3[2];
    const o0 = 0, o1 = H, o2 = 2 * H;
    for (let j = 0; j < H; j++) {
        const v = h2[j];
        a0 += W3[o0 + j] * v; a1 += W3[o1 + j] * v; a2 += W3[o2 + j] * v;
    }
    return [a0, a1, a2];
}

window.__fast = {
    W1:null, B1:null, W2:null, B2:null, W3:null, B3:null,
    h1:new Float32Array(H), h2:new Float32Array(H),
    // Action-smoothing state. The raw argmax flickers between "nothing" and
    // "duck" when their Q-values are nearly tied, which makes the dino twitch
    // and duck for no reason. We stabilise it with (a) a rule that ducking is
    // only ever considered when a pterodactyl is the nearest obstacle, (b) a
    // Q-value margin so the current action is kept unless another clearly wins,
    // and (c) a minimum hold on the duck/nothing choice.
    cur:null, hold:0, margin:0.05, minHold:8, smooth:false, duckOnlyBird:false,
    lazy:0.4,
    set(w1, b1, w2, b2, w3, b3){
        this.W1 = Float32Array.from(w1); this.B1 = Float32Array.from(b1);
        this.W2 = Float32Array.from(w2); this.B2 = Float32Array.from(b2);
        this.W3 = Float32Array.from(w3); this.B3 = Float32Array.from(b3);
    },
    setPolicy(minHold, margin, smooth, duckOnlyBird, lazy){
        this.minHold = minHold; this.margin = margin;
        this.smooth = !!smooth; this.duckOnlyBird = !!duckOnlyBird;
        this.lazy = (lazy == null) ? 0.0 : +lazy;
    },
    _resetPolicy(){ this.cur = null; this.hold = 0; },
    argmax(x){
        const q = __forward(x, this.W1, this.B1, this.W2, this.B2, this.W3, this.B3, this.h1, this.h2);
        if (q[0] >= q[1]) { return q[0] >= q[2] ? 0 : 2; }
        return q[1] >= q[2] ? 1 : 2;
    },
    // Smoothed greedy action: same network, with optional stabilisation.
    //
    // The raw argmax often picks "duck" (2) in empty stretches, where ducking is
    // harmless but looks like pointless crouching. Smoothing there is purely
    // cosmetic, so it is safe. Any moment an obstacle is on the horizon is
    // timing-critical (jump/duck late = death), so those decisions are obeyed
    // exactly. This gives RAW-identical survival while removing the twitching.
    //   * smooth       - hold the stand/duck choice in empty stretches, unless
    //     the rival clearly wins or the min-hold expires;
    //   * duckOnlyBird - also forbid ducking when the nearest obstacle is a
    //     cactus (cacti are jumped, never ducked under).
    greedy(x){
        const q = __forward(x, this.W1, this.B1, this.W2, this.B2, this.W3, this.B3, this.h1, this.h2);
        let raw = 0, rq = q[0];
        if (q[1] > rq) { raw = 1; rq = q[1]; }
        if (q[2] > rq) { raw = 2; rq = q[2]; }

        const o = (window.Runner.instance_.horizon.obstacles || [])[0];
        const isBird = !!(o && o.typeConfig.type === 'PTERODACTYL');

        if (this.duckOnlyBird && raw === 2 && !isBird) { raw = 0; rq = q[0]; }

        // Lazy tie-break: prefer standing still whenever the winning action does
        // not beat "nothing" by a clear margin. Most flicker is a near-tie, so
        // this removes pointless jump/duck commands while keeping any action the
        // network actually wants. Applied before smoothing.
        if (this.lazy > 0 && raw !== 0 && rq < q[0] + this.lazy) { raw = 0; rq = q[0]; }

        if (!this.smooth) { this.cur = raw; return raw; }

        // Obstacle on the horizon: timing-critical, obey the network exactly.
        if (o || this.cur === null || this.cur === 1) {
            this.cur = raw; this.hold = this.minHold; return raw;
        }
        // Empty stretch: hold the stand/duck choice unless it clearly changes.
        if (this.hold > 0) { this.hold--; return this.cur; }
        if (raw !== this.cur && rq > q[this.cur] + this.margin) {
            this.cur = raw; this.hold = this.minHold;
        }
        return this.cur;
    },
    qvalues(x){
        return __forward(x, this.W1, this.B1, this.W2, this.B2, this.W3, this.B3, this.h1, this.h2);
    },
    // Batched rollout with action frame-skip: one decision is repeated for K
    // frames. K can itself change from decision to decision (frame-skip
    // schedule), so Ks is an array of per-decision skip counts. Returns
    // `decisions` transitions, each carrying the reward accumulated over its K
    // frames.
    rollout(Ks, epsilon){
        const r = window.Runner.instance_;
        if (r.crashed || !r.playing) { __resetEpisode(); }
        const DEATH = window.__deathPenalty != null ? window.__deathPenalty : -1.0;
        const ALIVE = window.__aliveReward != null ? window.__aliveReward : 0.1;
        const WASTE = window.__wastePenalty != null ? window.__wastePenalty : 0.0;
        const DUCKW = window.__duckWaste != null ? window.__duckWaste : 0.0;
        const JUMPW = window.__jumpWaste != null ? window.__jumpWaste : 0.0;
        const nDec = Ks.length;
        const GAMMA = window.__gamma != null ? window.__gamma : 0.99;
        const NSTEP = window.__nstep != null ? window.__nstep : 3;
        const dS = [], dA = [], dR = [], dS2 = [], dD = [];
        let frames = 0, episodes = 0, best = 0, sumDist = 0;
        let jumps = 0, ducks = 0, noth = 0;
        for (let k = 0; k < nDec; k++) {
            const K = Ks[k];
            const s = __featurize();
            let a;
            if (Math.random() < epsilon) { a = (Math.random() * 3) | 0; }
            else { a = this.argmax(s); }
            const wasAirborne = r.tRex.jumping;
            const wasDucking = r.tRex.ducking;
            let rsum = 0, dead = false;
            for (let f = 0; f < K; f++) {
                __applyAction(a);
                window.__vt += 1000 / 60;
                r.update();
                frames++;
                if (r.crashed) { dead = true; rsum += DEATH; break; }
                rsum += ALIVE;
            }
            // Penalize actions that did nothing useful (spammy jumping/ducking).
            if (WASTE !== 0) {
                if (a === 1 && wasAirborne) { rsum += WASTE; }
                if (a === 2 && wasDucking) { rsum += WASTE; }
            }
            // Penalize a jump that was started with no obstacle on screen: this
            // stops the "jumps constantly" hopping, which is both ugly and
            // needless. Only real jumps (not mid-air repeats) are charged.
            if (JUMPW !== 0 && a === 1 && !wasAirborne) {
                const o0 = (r.horizon.obstacles || [])[0];
                if (!o0) { rsum += JUMPW; }
            }
            // Penalize useless crouching: a grounded duck while no pterodactyl
            // is on screen. Action 2 also aborts a jump (speed drop) in mid-air,
            // so airborne presses are excluded - only the pointless
            // crouch-at-a-cactus is charged.
            if (DUCKW !== 0 && a === 2 && !wasAirborne) {
                const o0 = (r.horizon.obstacles || [])[0];
                const bird = !!(o0 && o0.typeConfig.type === 'PTERODACTYL');
                if (!bird) { rsum += DUCKW; }
            }
            const s2 = __featurize();
            dS.push(s); dA.push(a); dR.push(rsum); dS2.push(s2); dD.push(dead);
            if (a === 1) jumps++; else if (a === 2) ducks++; else noth++;
            if (r.distanceRan > best) best = r.distanceRan;
            if (dead) { episodes++; sumDist += r.distanceRan; __resetEpisode(); }
        }
        // Assemble n-step transitions. Each stored transition carries the
        // discounted sum of the next up-to-N rewards and bootstraps from the
        // state N decisions ahead (or the terminal state if death comes first).
        // This propagates the death signal back through the network in one
        // update instead of one decision per update.
        const S = [], A = [], R = [], S2 = [], D = [], B = [];
        for (let i = 0; i < nDec; i++) {
            let cum = 0, done = false, j = i, steps = 0;
            for (let t = 0; t < NSTEP; t++) {
                const idx = i + t;
                if (idx >= nDec) break;
                cum += Math.pow(GAMMA, t) * dR[idx];
                j = idx;
                steps = t + 1;
                if (dD[idx]) { done = true; break; }
            }
            const bi = j + 1;
            const targetS = (bi < nDec) ? dS[bi] : dS2[nDec - 1];
            for (let c = 0; c < IN; c++) S.push(dS[i][c]);
            A.push(dA[i]);
            R.push(cum);
            for (let c = 0; c < IN; c++) S2.push(targetS[c]);
            D.push(done ? 1 : 0);
            // The bootstrap state is `steps` decisions ahead, so its value must
            // be discounted by gamma**steps (not a single gamma) for the target
            // to be the true n-step return. Masked by `dones` when terminal.
            B.push(done ? 0.0 : Math.pow(GAMMA, steps));
        }
        return { S:S, A:A, R:R, S2:S2, D:D, B:B, frames:frames, episodes:episodes,
                 best:best, sumDist:sumDist, jumps:jumps, ducks:ducks, noth:noth };
    },
    // Deterministic greedy rollout with the same frame-skip, for evaluation.
    evaluate(maxDec, K){
        const r = window.Runner.instance_;
        __resetEpisode();
        this._resetPolicy();
        let dec = 0, frames = 0;
        while (dec < maxDec && !r.crashed) {
            const s = __featurize();
            __applyAction(this.greedy(s));
            for (let f = 0; f < K; f++) {
                window.__vt += 1000 / 60;
                r.update();
                frames++;
                if (r.crashed) break;
            }
            dec++;
        }
        return { frames:frames, crashed:r.crashed, distance:r.distanceRan, speed:r.currentSpeed };
    },
    // Steppable interface for watching: choose greedily now, advance K frames.
    reset(){ __resetEpisode(); this._resetPolicy(); return true; },
    step(K){
        const r = window.Runner.instance_;
        if (!r.crashed) {
            __applyAction(this.greedy(__featurize()));
        }
        for (let f = 0; f < K; f++) {
            window.__vt += 1000 / 60;
            r.update();
        }
        return { crashed: r.crashed, distance: r.distanceRan, speed: r.currentSpeed };
    }
};
"""


class DinoEnv:
    """Single-frame environment (used to watch the dino play)."""

    def __init__(self, page: Page) -> None:
        self.page = page
        boot = page.evaluate(_iife(_STEP_ENV_JS, "__install()"))
        if not boot or not boot.get("ok"):
            raise RuntimeError(f"Failed to bootstrap Dino environment: {boot}")

    def reset(self) -> list[float]:
        return self.page.evaluate("() => window.__env.reset()")

    def step(self, action: int) -> tuple[list[float], float, bool, dict[str, Any]]:
        res = self.page.evaluate("(a) => window.__env.step(a)", action)
        done = bool(res["dead"])
        reward = -1.0 if done else 1.0
        info = {"distance": res["dist"]}
        return res["s"], reward, done, info

    def read(self) -> dict[str, Any]:
        return self.page.evaluate("() => window.__env.read()")


class FastDinoEnv:
    """Batched environment with an in-page network copy (used for training)."""

    def __init__(self, page: Page, stub_paint: bool = True) -> None:
        self.page = page
        flag = "true" if stub_paint else "false"
        boot = page.evaluate(_iife(_FAST_ENV_JS, f"__install({flag})"))
        if not boot or not boot.get("ok"):
            raise RuntimeError(f"Failed to bootstrap FastDino environment: {boot}")

    def set_weights(self, state_dict: dict[str, Any]) -> None:
        """Push PyTorch weights into the page (the JS network is inference-only)."""
        def flat(name: str) -> list[float]:
            return state_dict[name].detach().cpu().numpy().ravel().tolist()

        payload = [
            flat("net.0.weight"), flat("net.0.bias"),
            flat("net.2.weight"), flat("net.2.bias"),
            flat("net.4.weight"), flat("net.4.bias"),
        ]
        self.page.evaluate(
            "(w) => window.__fast.set(w[0],w[1],w[2],w[3],w[4],w[5])", payload
        )

    def rollout(self, skips: Sequence[int], epsilon: float) -> dict[str, Any]:
        """Collect one batch of decisions.

        ``skips`` is the per-decision frame-skip schedule (each entry is how
        many frames that decision is held for, typically 4 near the start of
        training and 1 by the end).
        """
        out = self.page.evaluate(
            "([ks,e]) => window.__fast.rollout(ks,e)",
            [list(int(k) for k in skips), float(epsilon)],
        )
        n_dec = len(out["A"])
        return {
            "states": np.asarray(out["S"], dtype=np.float32).reshape(-1, STATE_DIM),
            "actions": np.asarray(out["A"], dtype=np.int64),
            "rewards": np.asarray(out["R"], dtype=np.float32),
            "next_states": np.asarray(out["S2"], dtype=np.float32).reshape(-1, STATE_DIM),
            "dones": np.asarray(out["D"], dtype=np.float32),
            "bootstraps": np.asarray(out.get("B", [1.0] * n_dec), dtype=np.float32),
            "frames": out["frames"],
            "decisions": n_dec,
            "episodes": out["episodes"],
            "best": out["best"],
            "sum_dist": out["sumDist"],
            "jumps": out["jumps"],
            "ducks": out["ducks"],
            "noth": out["noth"],
        }

    def set_start_speed(self, speed: float) -> None:
        """Set a fixed episode start speed, disabling any speed randomization.

        Birds spawn only at speed >= 8.5, so higher start speeds expose the
        agent to ducking much sooner. Passing a fixed speed (as evaluation
        does) takes precedence over :meth:`set_speed_range`.
        """
        self.page.evaluate(
            "(s) => { window.__startSpeed = s; window.__startSpeedMin = null; }",
            float(speed),
        )

    def set_speed_range(self, lo: float, hi: float) -> None:
        """Randomize each episode's start speed uniformly in ``[lo, hi]``.

        This is the main curriculum lever: sampling speeds above 8.5 on every
        episode means the agent meets pterodactyls (and high-speed cacti) right
        away instead of waiting for the horizon to accelerate to 8.5.
        """
        self.page.evaluate(
            "([l,h]) => { window.__startSpeedMin = l; window.__startSpeedMax = h; }",
            [float(lo), float(hi)],
        )

    def set_death_penalty(self, penalty: float) -> None:
        """Terminal reward magnitude (more negative = death avoided harder)."""
        self.page.evaluate("(p) => { window.__deathPenalty = p; }", float(penalty))

    def set_reward(self, alive: float, waste: float) -> None:
        """Set the per-frame alive reward and the wasted-action penalty.

        ``alive`` should stay small (0.1) so episode returns do not explode and
        the critic's Q-values remain in a well-conditioned range. ``waste`` is
        a negative number applied whenever the agent holds an action that does
        nothing (e.g. jumping while already airborne), which discourages the
        spammy policies that plain +1/frame rewards tend to produce.
        """
        self.page.evaluate(
            "([a,w]) => { window.__aliveReward = a; window.__wastePenalty = w; }",
            [float(alive), float(waste)],
        )

    def set_duck_waste(self, penalty: float) -> None:
        """Penalize ducking when no pterodactyl is on screen.

        Directly targets the "crouches for no reason" behaviour: a negative
        value teaches the agent to duck only against birds, so the trained
        policy stops twitching instead of being patched at inference time.
        """
        self.page.evaluate("(p) => { window.__duckWaste = p; }", float(penalty))

    def set_jump_waste(self, penalty: float) -> None:
        """Penalize starting a jump when no obstacle is on screen.

        Targets the "jumps constantly" hopping: a repeated jump into empty
        space earns the penalty, so the agent learns to jump only when an
        obstacle actually needs clearing.
        """
        self.page.evaluate("(p) => { window.__jumpWaste = p; }", float(penalty))

    def set_nstep(self, gamma: float, nstep: int) -> None:
        """Configure the n-step return horizon used when building batches."""
        self.page.evaluate(
            "([g,n]) => { window.__gamma = g; window.__nstep = n; }",
            [float(gamma), int(nstep)],
        )

    def set_policy(self, min_hold: int = 8, margin: float = 0.05,
                   smooth: bool = False, duck_only_bird: bool = False,
                   lazy: float = 0.4) -> None:
        """Tune the inference-time action smoother (anti-twitch).

        ``lazy`` is the most useful knob: the winning action must beat "do
        nothing" by this Q-margin, otherwise the dino stands still. It removes
        the low-value jump/duck flicker without touching genuine reactions
        (0.4 is a good default; >=0.6 starts to miss real ducks).
        ``min_hold``/``margin``/``smooth`` add a hold on the stand-duck choice
        (never on jumps); ``duck_only_bird`` forbids crouching at cacti.
        """
        self.page.evaluate(
            "([m,mg,s,d,l]) => window.__fast.setPolicy(m,mg,s,d,l)",
            [int(min_hold), float(margin), bool(smooth), bool(duck_only_bird),
             float(lazy)],
        )

    def evaluate(self, max_decisions: int, frame_skip: int = 1) -> dict[str, Any]:
        return self.page.evaluate(
            "([n,k]) => window.__fast.evaluate(n,k)", [max_decisions, int(frame_skip)]
        )

    def reset(self) -> None:
        """Start a fresh episode (used by the watching loop)."""
        self.page.evaluate("() => window.__fast.reset()")

    def step(self, frames: int = 1) -> dict[str, Any]:
        """Greedily choose once, then advance ``frames`` frames."""
        return self.page.evaluate("(k) => window.__fast.step(k)", int(frames))
