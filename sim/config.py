"""Config dataclasses for the simulator.

Single source of truth for every physical / sensor / randomization parameter.
Every section carries a `status` field: "placeholder" means the numbers are
plausible guesses that must be replaced after measurement / system ID.
configs/default.yaml mirrors these defaults (a test keeps them in sync).
"""
import copy
import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class GeometryCfg:
    status: str = "placeholder"
    wheel_diameter_m: float = 0.065
    track_m: float = 0.130              # wheel-centre to wheel-centre
    wheel_width_m: float = 0.026
    footprint_length_m: float = 0.150   # along heading
    footprint_width_m: float = 0.120    # chassis width, excluding wheels
    footprint_center_offset_m: float = 0.0  # +forward of axle midpoint

    @property
    def collision_width_m(self) -> float:
        """Width used for collision: chassis, or wheel outer edges if wider."""
        return max(self.footprint_width_m, self.track_m + self.wheel_width_m)


@dataclass
class MotorCfg:
    """First-order lag + deadband + max RPM + per-side gain (all replaced by sysid)."""
    status: str = "placeholder"
    max_rpm: float = 120.0       # wheel rpm at PWM 255, gain 1.0, loaded
    deadband_pwm: float = 70.0   # |pwm| below this -> no motion
    tau_s: float = 0.15          # first-order time constant
    gain_left: float = 1.0
    gain_right: float = 0.93     # placeholder mismatch
    pwm_max: int = 255


@dataclass
class SonarCfg:
    status: str = "placeholder"
    mount_offset_m: float = 0.07       # forward of axle midpoint
    half_angle_deg: float = 15.0
    n_rays: int = 5
    min_range_cm: float = 2.0
    max_range_cm: float = 400.0
    noise_sigma_cm: float = 0.3        # constant part of std
    noise_sigma_frac: float = 0.01     # range-proportional part of std
    dropout_prob: float = 0.02         # no echo -> pulseIn timeout -> max range
    bias_cm: float = 0.0
    quantization_cm: float = 1.0       # firmware integer-cm output
    max_incidence_deg: float = 60.0    # echo lost beyond this (specular)


@dataclass
class EncoderCfg:
    status: str = "placeholder"
    side: str = "left"       # wheel carrying the single encoder
    slots: int = 20          # ticks per wheel revolution (rising edges only)


@dataclass
class TimingCfg:
    physics_dt_s: float = 0.02   # 50 Hz, matches the motor-log rate
    control_dt_s: float = 0.10   # 10 Hz sonar / policy rate
    max_steps: int = 500         # 50 s episodes


@dataclass
class DRCfg:
    """Per-component domain-randomization toggles (for ablations) + ranges."""
    status: str = "placeholder"
    sonar_noise: bool = False
    sonar_noise_scale_range: tuple[float, float] = (0.5, 2.0)
    dropout_prob_range: tuple[float, float] = (0.0, 0.06)
    sonar_bias_range_cm: tuple[float, float] = (-2.0, 2.0)
    beam_width: bool = False
    half_angle_range_deg: tuple[float, float] = (10.0, 20.0)
    motor_lag: bool = False
    tau_scale_range: tuple[float, float] = (0.6, 1.8)
    motor_deadband: bool = False
    deadband_delta_range_pwm: tuple[float, float] = (-20.0, 20.0)
    slip: bool = False
    slip_max: float = 0.15
    slip_jitter: float = 0.03
    gain_mismatch: bool = False
    gain_scale_range: tuple[float, float] = (0.88, 1.12)

    @classmethod
    def toggle_names(cls) -> list:
        return [f.name for f in dataclasses.fields(cls) if f.type is bool]

    def set_all(self, value: bool) -> "DRCfg":
        for n in self.toggle_names():
            setattr(self, n, value)
        return self


@dataclass
class RewardCfg:
    w_progress: float = 1.0        # * forward speed / v_max (in [-1, 1])
    collision_penalty: float = 10.0
    w_smooth: float = 0.05         # * ||a_t - a_{t-1}||^2


@dataclass
class ObsCfg:
    sonar_norm_cm: float = 200.0   # readings clipped here, mapped to [-1, 1]
    rpm_norm: float = 150.0        # encoder rpm clipped here, mapped to [-1, 1]


@dataclass
class SimConfig:
    geometry: GeometryCfg = field(default_factory=GeometryCfg)
    motor: MotorCfg = field(default_factory=MotorCfg)
    sonar: SonarCfg = field(default_factory=SonarCfg)
    encoder: EncoderCfg = field(default_factory=EncoderCfg)
    timing: TimingCfg = field(default_factory=TimingCfg)
    dr: DRCfg = field(default_factory=DRCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    obs: ObsCfg = field(default_factory=ObsCfg)

    @property
    def substeps(self) -> int:
        n = round(self.timing.control_dt_s / self.timing.physics_dt_s)
        assert abs(n * self.timing.physics_dt_s - self.timing.control_dt_s) < 1e-9
        return n

    @property
    def v_max_mps(self) -> float:
        import math
        return self.motor.max_rpm * math.pi * self.geometry.wheel_diameter_m / 60.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, data: dict):
    if not isinstance(data, dict):
        raise TypeError(f"expected mapping for {cls.__name__}, got {type(data)}")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise KeyError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, val in data.items():
        t = known[name].type
        if dataclasses.is_dataclass(t):
            kwargs[name] = _build(t, val)
        elif typing.get_origin(t) is tuple:
            kwargs[name] = tuple(val)
        else:
            kwargs[name] = val
    return cls(**kwargs)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(source=None, overrides: dict = None) -> SimConfig:
    """source: None (defaults) | SimConfig | dict | path to YAML. overrides: nested dict."""
    if source is None:
        base = SimConfig().to_dict()
    elif isinstance(source, SimConfig):
        base = source.to_dict()
    elif isinstance(source, dict):
        base = _deep_merge(SimConfig().to_dict(), source)
    else:
        with open(Path(source)) as fh:
            base = _deep_merge(SimConfig().to_dict(), yaml.safe_load(fh) or {})
    if overrides:
        base = _deep_merge(base, overrides)
    return _build(SimConfig, base)
