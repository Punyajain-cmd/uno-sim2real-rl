"""STUB: fit the config-driven motor model from logged CSVs.

    t_ms,pwm,ticks,rpm,dist_cm         50 Hz, PWM steps {0,80,120,160,200,255,160,0,-160,0}, 3 s each

Fits  max_rpm, deadband_pwm, tau_s  of  sim.motor.first_order_response  to the *cumulative tick count*
(compared over short windows). The rpm column is NOT used: at 20 slots / 20 ms it has 150-rpm
resolution. Direction is unknown to the encoder, so the model's |wheel speed| is what produces ticks.

What the stub does NOT do yet (needs real data / decisions):
  * only ONE wheel has an encoder -> a single run fits (gain * max_rpm) of that wheel; per-side gain
    mismatch needs a second set of runs with the encoder moved to the other wheel (--other-side),
  * no dead-time term, no load-dependent / nonlinear PWM->rpm curve, no battery-sag model,
  * air (no load) vs floor (loaded) runs are fitted separately; the sim should use the floor fit.
  * the sonar column is parsed but unused.

Usage:
    python -m sysid.fit_motor_model run1.csv run2.csv run3.csv [--other-side o1.csv o2.csv] [--out fit.yaml]
"""
import argparse
import csv
import math
from dataclasses import asdict, dataclass

import numpy as np
import yaml
from scipy.optimize import least_squares

from sim.motor import first_order_response

COLUMNS = ["t_ms", "pwm", "ticks", "rpm", "dist_cm"]
EXPECTED_STEPS = (0, 80, 120, 160, 200, 255, 160, 0, -160, 0)


@dataclass
class MotorFit:
    max_rpm: float            # = gain_of_logged_wheel * max_rpm (not separable with one encoder)
    deadband_pwm: float
    tau_s: float
    rmse_ticks: float         # windowed tick residual RMS
    n_runs: int
    n_windows: int
    warnings: list


def load_csv(path) -> dict:
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames is None or [c.strip() for c in rd.fieldnames] != COLUMNS:
            raise ValueError(f"{path}: expected header {COLUMNS}, got {rd.fieldnames}")
        rows = list(rd)
    if len(rows) < 100:
        raise ValueError(f"{path}: only {len(rows)} rows; need a full ~1500-row run")
    d = {c: np.array([float(r[c]) for r in rows]) for c in COLUMNS}
    if np.any(np.diff(d["t_ms"]) <= 0):
        raise ValueError(f"{path}: t_ms is not strictly increasing")
    return d


def check_run(d, path="") -> list:
    warn = []
    if np.any(np.diff(d["ticks"]) < 0):
        warn.append(f"{path}: ticks decrease (expected cumulative count)")
    dt = np.median(np.diff(d["t_ms"]))
    if abs(dt - 20.0) > 2.0:
        warn.append(f"{path}: median sample period {dt:.1f} ms (expected 20 ms)")
    # collapse the pwm column to its step levels and compare with the expected sequence
    lv = [int(d["pwm"][0])]
    for p in d["pwm"][1:]:
        if int(p) != lv[-1]:
            lv.append(int(p))
    if tuple(lv) != EXPECTED_STEPS:
        warn.append(f"{path}: pwm levels {tuple(lv)} differ from expected {EXPECTED_STEPS}")
    return warn


def _windows(n, win, stride):
    return [(i, i + win) for i in range(0, n - win, stride)]


def _residuals(theta, runs, win, stride):
    max_rpm, db, tau = theta
    res = []
    for d, dt in runs:
        w = first_order_response(d["pwm"], dt, max_rpm, db, tau)           # rpm before pwm_i acts
        # trapezoid |w| -> revolutions; model ticks at sample i
        aw = np.abs(w)
        revs = np.concatenate([[0.0], np.cumsum(0.5 * (aw[1:] + aw[:-1])) * dt / 60.0])
        ticks_m = revs * SLOTS_DEFAULT
        ticks_d = d["ticks"] - d["ticks"][0]
        for a, b in _windows(len(ticks_d), win, stride):
            res.append((ticks_m[b] - ticks_m[a]) - (ticks_d[b] - ticks_d[a]))
    return np.array(res)


SLOTS_DEFAULT = 20


def fit_runs(paths_or_runs, window=10, stride=5, slots=20) -> MotorFit:
    """Joint fit over several runs (same condition: all floor, or all air)."""
    global SLOTS_DEFAULT
    SLOTS_DEFAULT = slots
    runs, warns = [], []
    for p in paths_or_runs:
        d = load_csv(p) if isinstance(p, str) else p
        warns += check_run(d, p if isinstance(p, str) else "<array>")
        dt = float(np.median(np.diff(d["t_ms"]))) / 1000.0
        runs.append((d, dt))
    # data-driven starting point: tail of the 255 step -> steady rpm
    d0, dt0 = runs[0]
    step = int(round(3.0 / dt0))
    seg = slice(5 * step + int(2.0 / dt0), 6 * step)                     # last 1 s of the 255 step
    rpm0 = max((d0["ticks"][seg][-1] - d0["ticks"][seg][0]) / slots / (len(d0["ticks"][seg]) * dt0) * 60.0, 20.0)
    best = None
    for db0 in (30.0, 60.0, 90.0):
        sol = least_squares(_residuals, x0=[rpm0, db0, 0.15], args=(runs, window, stride),
                            bounds=([10.0, 0.0, 0.01], [500.0, 200.0, 2.0]), x_scale=[50.0, 30.0, 0.1])
        if best is None or sol.cost < best.cost:
            best = sol
    r = _residuals(best.x, runs, window, stride)
    return MotorFit(float(best.x[0]), float(best.x[1]), float(best.x[2]),
                    float(np.sqrt(np.mean(r ** 2))), len(runs), len(r), warns)


def to_config_fragment(fit_enc: MotorFit, fit_other: MotorFit = None, encoder_side="left") -> dict:
    """YAML fragment to paste into configs/default.yaml under 'motor:'."""
    if fit_other is None:
        frag = dict(status="sysid-single-side (gain mismatch still placeholder)",
                    max_rpm=round(fit_enc.max_rpm, 2), deadband_pwm=round(fit_enc.deadband_pwm, 1),
                    tau_s=round(fit_enc.tau_s, 3))
    else:
        m = 0.5 * (fit_enc.max_rpm + fit_other.max_rpm)
        g_enc, g_oth = fit_enc.max_rpm / m, fit_other.max_rpm / m
        gl, gr = (g_enc, g_oth) if encoder_side == "left" else (g_oth, g_enc)
        frag = dict(status="sysid", max_rpm=round(m, 2),
                    deadband_pwm=round(0.5 * (fit_enc.deadband_pwm + fit_other.deadband_pwm), 1),
                    tau_s=round(0.5 * (fit_enc.tau_s + fit_other.tau_s), 3),
                    gain_left=round(gl, 3), gain_right=round(gr, 3))
    return {"motor": frag}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", help="runs with the encoder on its normal wheel")
    ap.add_argument("--other-side", nargs="*", default=None, help="runs with the encoder moved to the other wheel")
    ap.add_argument("--encoder-side", default="left", choices=["left", "right"])
    ap.add_argument("--slots", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    fe = fit_runs(a.csvs, slots=a.slots)
    fo = fit_runs(a.other_side, slots=a.slots) if a.other_side else None
    for tag, f in (("encoder wheel", fe), ("other wheel", fo)):
        if f:
            print(f"[{tag}] max_rpm={f.max_rpm:.1f} deadband_pwm={f.deadband_pwm:.1f} tau_s={f.tau_s:.3f} "
                  f"rmse={f.rmse_ticks:.2f} ticks/window over {f.n_runs} runs")
            for wmsg in f.warnings:
                print("  WARNING:", wmsg)
    frag = to_config_fragment(fe, fo, a.encoder_side)
    txt = yaml.safe_dump(frag, sort_keys=False)
    print("\n# paste into configs/default.yaml\n" + txt)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt)
    return fe, fo


if __name__ == "__main__":
    main()
