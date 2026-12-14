from pathlib import Path

import pytest
import yaml

from sim.config import DRCfg, SimConfig, load_config


def test_yaml_matches_dataclass_defaults():
    p = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    assert load_config(p).to_dict() == SimConfig().to_dict()


def test_unknown_key_raises():
    with pytest.raises(KeyError):
        load_config(overrides={"motor": {"max_rmp": 100}})


def test_overrides_and_dr_toggles():
    cfg = load_config(overrides={"motor": {"max_rpm": 99.0}, "dr": {"slip": True}})
    assert cfg.motor.max_rpm == 99.0 and cfg.dr.slip and not cfg.dr.sonar_noise
    assert set(DRCfg.toggle_names()) == {"sonar_noise", "beam_width", "motor_lag", "motor_deadband",
                                         "slip", "gain_mismatch"}
    assert all(getattr(DRCfg().set_all(True), n) for n in DRCfg.toggle_names())


def test_placeholders_are_marked():
    cfg = SimConfig()
    for sec in ("geometry", "motor", "sonar", "encoder", "dr"):
        assert getattr(cfg, sec).status == "placeholder"
    assert cfg.substeps == 5
