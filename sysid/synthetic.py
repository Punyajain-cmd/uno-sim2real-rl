"""Synthetic motor logs in the exact CSV format the logging firmware will produce.

CSV columns: t_ms,pwm,ticks,rpm,dist_cm   (50 Hz; ticks cumulative; rpm = dticks*60000/(20*dt_ms);
the encoder can't sense direction so the reverse step shows positive rpm).
"""
import csv
import math

import numpy as np

from sim.motor import first_order_response

PWM_STEPS = (0, 80, 120, 160, 200, 255, 160, 0, -160, 0)
STEP_S = 3.0
RATE_HZ = 50.0
SLOTS = 20


def pwm_profile(steps=PWM_STEPS, step_s=STEP_S, rate_hz=RATE_HZ):
    n = int(round(step_s * rate_hz))
    return np.repeat(np.asarray(steps, dtype=float), n)


def synth_run(max_rpm=120.0, deadband_pwm=70.0, tau_s=0.15, gain=1.0, seed=0, loaded=True,
              ticks_per_rev=SLOTS, t_jitter_ms=0.0, sonar_cm=80.0):
    """Return dict of arrays (t_ms, pwm, ticks, rpm, dist_cm) for one logging run."""
    rng = np.random.default_rng(seed)
    pwm = pwm_profile()
    dt = 1.0 / RATE_HZ
    # integrate on a 1 ms grid for an accurate 'true' wheel speed, then sample like the firmware
    sub = 20
    pwm_f = np.repeat(pwm, sub)
    w = first_order_response(pwm_f, dt / sub, max_rpm, deadband_pwm, tau_s, gain)
    revs = np.concatenate([[0.0], np.cumsum(np.abs(w)) * (dt / sub) / 60.0])
    phase = rng.uniform(0, 1)
    idx = np.arange(len(pwm)) * sub
    t_ms = np.round(np.arange(len(pwm)) * dt * 1000.0 + rng.normal(0, t_jitter_ms, len(pwm))).astype(int)
    t_ms = np.maximum.accumulate(t_ms)
    ticks = np.floor(revs[idx] * ticks_per_rev + phase).astype(int)
    d_t = np.diff(t_ms, prepend=t_ms[0] - dt * 1000.0)
    rpm = np.diff(ticks, prepend=ticks[0]) * 60000.0 / (ticks_per_rev * d_t)
    dist = np.round(sonar_cm + rng.normal(0, 0.5, len(pwm)))
    return dict(t_ms=t_ms, pwm=pwm.astype(int), ticks=ticks, rpm=np.round(rpm, 2), dist_cm=dist)


def write_csv(path, run):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t_ms", "pwm", "ticks", "rpm", "dist_cm"])
        for i in range(len(run["t_ms"])):
            wr.writerow([int(run["t_ms"][i]), int(run["pwm"][i]), int(run["ticks"][i]),
                         f"{run['rpm'][i]:.2f}", f"{run['dist_cm'][i]:.0f}"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Write synthetic motor-log CSVs (for testing the fit only).")
    ap.add_argument("outdir")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    import os
    os.makedirs(a.outdir, exist_ok=True)
    for i in range(a.n):
        write_csv(os.path.join(a.outdir, f"synthetic_floor_{i}.csv"), synth_run(seed=i))
        write_csv(os.path.join(a.outdir, f"synthetic_air_{i}.csv"),
                  synth_run(max_rpm=150, deadband_pwm=55, tau_s=0.08, seed=100 + i, loaded=False))
