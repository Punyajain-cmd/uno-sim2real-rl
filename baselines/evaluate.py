"""Evaluate any policy (act(obs) / predict(obs)) over N episodes per arena."""
import numpy as np

from env import UnoDiffDriveEnv
from sim.arenas import ARENA_NAMES


def run_episodes(env, act_fn, n_episodes, seed0=0, on_reset=None):
    rows = []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed0 + i)
        if on_reset:
            on_reset()
        done, ret, steps = False, 0.0, 0
        while not done:
            obs, r, term, trunc, info = env.step(act_fn(obs))
            ret += r
            steps += 1
            done = term or trunc
        rows.append(dict(collided=bool(info["collided"]), distance_m=float(info["distance_m"]),
                         steps=steps, ret=ret))
    return rows


def summarize(rows):
    c = np.array([r["collided"] for r in rows], dtype=float)
    d = np.array([r["distance_m"] for r in rows])
    s = np.array([r["steps"] for r in rows], dtype=float)
    ret = np.array([r["ret"] for r in rows])
    return dict(n=len(rows), collision_rate=float(c.mean()), mean_distance_m=float(d.mean()),
                std_distance_m=float(d.std()), mean_steps=float(s.mean()), mean_return=float(ret.mean()))


def evaluate(policy, n_episodes=50, arenas=None, config=None, overrides=None, seed0=10_000):
    """policy: object with act(obs) [+ optional reset()] or predict(obs, deterministic=True).
    Returns {arena: metrics, "ALL": pooled metrics}."""
    arenas = arenas or ARENA_NAMES
    out, pooled = {}, []
    for name in arenas:
        env = UnoDiffDriveEnv(config=config, arenas=[name], overrides=overrides)
        if hasattr(policy, "act"):
            act_fn = policy.act
        else:
            act_fn = lambda o: policy.predict(o, deterministic=True)[0]
        rows = run_episodes(env, act_fn, n_episodes, seed0, on_reset=getattr(policy, "reset", None))
        out[name] = summarize(rows)
        pooled += rows
    out["ALL"] = summarize(pooled)
    return out


def format_table(results: dict) -> str:
    head = f"{'arena':<11}{'n':>4}{'collision_rate':>16}{'mean_dist_m':>13}{'std_dist_m':>12}{'mean_steps':>12}"
    lines = [head]
    for k, m in results.items():
        lines.append(f"{k:<11}{m['n']:>4}{m['collision_rate']:>16.2f}{m['mean_distance_m']:>13.2f}"
                     f"{m['std_distance_m']:>12.2f}{m['mean_steps']:>12.0f}")
    return "\n".join(lines)
