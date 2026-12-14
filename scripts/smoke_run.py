"""Smoke run: (1) rule-based baseline over N episodes/arena, (2) short PPO run to show training works,
(3) evaluate the briefly-trained PPO policy. ALL NUMBERS ARE FROM THE PLACEHOLDER MOTOR/SONAR MODEL.

    python -m scripts.smoke_run --steps 20000 --episodes 50
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from baselines.evaluate import evaluate, format_table
from baselines.rule_based import RuleBasedAvoider
from env import UnoDiffDriveEnv
from sim.config import DRCfg, load_config

BANNER = "PLACEHOLDER-MODEL RESULTS (not paper results): motor/sonar/geometry params are unmeasured guesses."


class CurveLogger(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep:
                self.rows.append((self.num_timesteps, ep["r"], ep["l"], bool(info.get("collided"))))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/smoke")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(2)
    cfg = load_config()
    all_dr = {"dr": {n: True for n in DRCfg.toggle_names()}}
    t0 = time.time()
    out = {"banner": BANNER, "steps": a.steps, "episodes_per_arena": a.episodes}

    print(BANNER)
    print(f"\n== Rule-based baseline, {a.episodes} episodes/arena ==")
    out["rule_based_nominal"] = evaluate(RuleBasedAvoider(cfg, seed=0), a.episodes)
    print("-- nominal placeholder model (no DR)\n" + format_table(out["rule_based_nominal"]))
    out["rule_based_full_dr"] = evaluate(RuleBasedAvoider(cfg, seed=0), a.episodes, overrides=all_dr)
    print("-- all DR components on\n" + format_table(out["rule_based_full_dr"]))

    print(f"\n== PPO smoke training: {a.steps} steps, all DR on, {a.n_envs} envs ==")
    venv = make_vec_env(lambda: UnoDiffDriveEnv(overrides=all_dr), n_envs=a.n_envs, seed=a.seed)
    model = PPO("MlpPolicy", venv, seed=a.seed, n_steps=512, batch_size=256, n_epochs=5, learning_rate=3e-4,
                gamma=0.98, ent_coef=0.005, verbose=0, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=[32, 32], vf=[64, 64]), activation_fn=torch.nn.Tanh))
    n_actor = sum(p.numel() for n, p in model.policy.named_parameters()
                  if n.startswith(("mlp_extractor.policy_net", "action_net")))
    print(f"actor weights (8-32-32-2 incl. biases): {n_actor} params -> ~{n_actor} B as int8")
    cb = CurveLogger()
    t1 = time.time()
    model.learn(total_timesteps=a.steps, callback=cb)
    train_s = time.time() - t1
    rows = np.array([(s, r, l, c) for s, r, l, c in cb.rows], dtype=float)
    out["train"] = dict(wall_s=train_s, steps_per_s=a.steps / train_s, n_actor_params=int(n_actor), episodes=len(rows))
    if len(rows):
        k = max(1, len(rows) // 5)
        out["train"].update(first_ep_return_mean=float(rows[:k, 1].mean()), last_ep_return_mean=float(rows[-k:, 1].mean()),
                            first_ep_collision_rate=float(rows[:k, 3].mean()), last_ep_collision_rate=float(rows[-k:, 3].mean()),
                            first_ep_len_mean=float(rows[:k, 2].mean()), last_ep_len_mean=float(rows[-k:, 2].mean()))
        np.savetxt(os.path.join(a.out, "train_curve.csv"), rows, delimiter=",", header="timestep,ep_return,ep_len,collided", comments="")
    print(f"trained in {train_s:.0f}s ({a.steps / train_s:.0f} steps/s); episodes={len(rows)}")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in out["train"].items()})
    model.save(os.path.join(a.out, "ppo_smoke"))

    print(f"\n== PPO ({a.steps} steps) evaluated, {a.episodes} episodes/arena ==")
    out["ppo_nominal"] = evaluate(model, a.episodes)
    print("-- nominal placeholder model (no DR)\n" + format_table(out["ppo_nominal"]))
    out["ppo_full_dr"] = evaluate(model, a.episodes, overrides=all_dr)
    print("-- all DR components on\n" + format_table(out["ppo_full_dr"]))
    out["total_wall_s"] = time.time() - t0
    print(f"\ntotal wall time {out['total_wall_s']:.0f}s")
    with open(os.path.join(a.out, "smoke_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
