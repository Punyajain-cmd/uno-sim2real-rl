import numpy as np
import pytest

from sysid.fit_motor_model import (COLUMNS, check_run, fit_runs, load_csv, main, to_config_fragment)
from sysid.synthetic import PWM_STEPS, pwm_profile, synth_run, write_csv


def test_synthetic_run_has_expected_format(tmp_path):
    run = synth_run(seed=0)
    assert len(run["t_ms"]) == 1500
    assert tuple(dict.fromkeys(run["pwm"].tolist())) != () and run["pwm"][0] == 0 and run["pwm"][-1] == 0
    assert np.all(run["rpm"] >= 0)                 # encoder can't sense direction -> reverse shows positive
    p = tmp_path / "a.csv"
    write_csv(p, run)
    assert open(p).readline().strip() == ",".join(COLUMNS)
    d = load_csv(p)
    assert d["ticks"][-1] > 50 and not check_run(d, "a")


def test_fit_recovers_known_parameters_noise_free_timing():
    truth = dict(max_rpm=118.0, deadband_pwm=72.0, tau_s=0.17)
    runs = [synth_run(**truth, seed=s) for s in range(3)]
    f = fit_runs(runs)
    assert f.max_rpm == pytest.approx(truth["max_rpm"], rel=0.05)
    assert f.deadband_pwm == pytest.approx(truth["deadband_pwm"], abs=8)
    assert f.tau_s == pytest.approx(truth["tau_s"], abs=0.06)
    assert f.rmse_ticks < 1.0      # quantisation-level residual


def test_fit_with_timestamp_jitter_and_other_motor():
    truth = dict(max_rpm=150.0, deadband_pwm=50.0, tau_s=0.08)
    runs = [synth_run(**truth, seed=10 + s, t_jitter_ms=1.0) for s in range(3)]
    f = fit_runs(runs)
    assert f.max_rpm == pytest.approx(150.0, rel=0.06)
    assert f.deadband_pwm == pytest.approx(50.0, abs=10)
    assert f.tau_s == pytest.approx(0.08, abs=0.06)


def test_cli_end_to_end_and_config_fragment(tmp_path, capsys):
    paths = []
    for i in range(2):
        p = tmp_path / f"r{i}.csv"
        write_csv(p, synth_run(max_rpm=120, deadband_pwm=70, tau_s=0.15, gain=1.0, seed=i))
        paths.append(str(p))
    other = []
    for i in range(2):
        p = tmp_path / f"o{i}.csv"
        write_csv(p, synth_run(max_rpm=120, deadband_pwm=70, tau_s=0.15, gain=0.9, seed=20 + i))
        other.append(str(p))
    out = tmp_path / "fit.yaml"
    fe, fo = main(paths + ["--other-side"] + other + ["--out", str(out)])
    frag = to_config_fragment(fe, fo, "left")["motor"]
    assert frag["gain_right"] / frag["gain_left"] == pytest.approx(0.9, rel=0.06)
    assert out.exists() and "gain_left" in out.read_text()


def test_bad_inputs_are_rejected(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("t,pwm\n1,2\n")
    with pytest.raises(ValueError):
        load_csv(p)
    run = synth_run(seed=0)
    run["pwm"] = np.clip(run["pwm"], 0, 120)
    assert check_run(run, "x")       # unexpected pwm levels are flagged
