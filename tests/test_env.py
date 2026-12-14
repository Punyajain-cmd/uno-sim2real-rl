import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from baselines.evaluate import evaluate
from baselines.rule_based import RuleBasedAvoider
from env import OBS_DIM, UnoDiffDriveEnv
from sim.arenas import ARENA_NAMES
from sim.config import DRCfg, load_config
from sim.randomization import sample_episode_params


def test_check_env_passes():
    env = UnoDiffDriveEnv()
    check_env(env, skip_render_check=True)


@pytest.mark.parametrize("arena", ARENA_NAMES)
def test_check_env_each_arena_with_all_dr(arena):
    env = UnoDiffDriveEnv(arenas=[arena], overrides={"dr": {n: True for n in DRCfg.toggle_names()}})
    check_env(env, skip_render_check=True)


def test_spaces_and_obs_range():
    env = UnoDiffDriveEnv()
    assert env.observation_space.shape == (8,) == (OBS_DIM,) and env.action_space.shape == (2,)
    obs, _ = env.reset(seed=1)
    for _ in range(100):
        obs, r, te, tr, info = env.step(env.action_space.sample())
        assert obs.shape == (8,) and obs.dtype == np.float32 and np.all(np.abs(obs) <= 1.0)
        if te or tr:
            obs, _ = env.reset()


def test_seed_determinism():
    def rollout(seed):
        env = UnoDiffDriveEnv(overrides={"dr": {n: True for n in DRCfg.toggle_names()}})
        obs, _ = env.reset(seed=seed)
        out = [obs]
        rng = np.random.default_rng(0)
        for _ in range(30):
            obs, r, te, tr, _ = env.step(rng.uniform(-1, 1, 2))
            out.append(obs)
            if te or tr:
                break
        return np.array(out)
    assert np.array_equal(rollout(5), rollout(5))
    assert not np.array_equal(rollout(5), rollout(6))


def test_driving_straight_into_wall_terminates_with_collision():
    env = UnoDiffDriveEnv(arenas=["open"], overrides={"motor": {"gain_right": 1.0}})
    env.reset(seed=0, options={"arena": "open", "pose": (0.5, 1.0, 0.0)})
    total, term = 0.0, False
    for i in range(200):
        obs, r, term, trunc, info = env.step([1.0, 1.0])
        total += r
        if term or trunc:
            break
    assert term and not trunc and info["collided"]
    assert total < 0 or r <= -9.0           # collision penalty applied on the last step
    assert info["distance_m"] > 1.5          # ~2 m to the wall at x=3


def test_standing_still_times_out_and_obs_reflects_state():
    env = UnoDiffDriveEnv(arenas=["open"])
    env.reset(seed=0, options={"arena": "open", "pose": (1.5, 1.0, 0.0)})
    for i in range(500):
        obs, r, term, trunc, info = env.step([0.0, 0.0])
    assert trunc and not term and info["distance_m"] == 0.0
    assert obs[6] == 0 and obs[7] == 0 and obs[4] == -1.0      # no motion, encoder reads 0 rpm


def test_obs_encodes_last_action_and_encoder_speed():
    env = UnoDiffDriveEnv(arenas=["open"])
    env.reset(seed=0, options={"arena": "open", "pose": (0.4, 1.0, 0.0)})
    for _ in range(10):
        obs, *_ = env.step([0.8, 0.4])
    assert obs[6] == pytest.approx(0.8) and obs[7] == pytest.approx(0.4)
    assert obs[4] > -1.0                       # encoder (left wheel) is moving


def test_reward_forward_beats_spinning_and_smoothness_penalised():
    def run(act, n=20):
        env = UnoDiffDriveEnv(arenas=["open"])
        env.reset(seed=0, options={"arena": "open", "pose": (1.5, 1.0, 0.0)})
        return sum(env.step(act)[1] for _ in range(n))
    assert run([0.8, 0.8]) > 0 > run([-0.8, -0.8])
    assert run([0.8, 0.8]) > run([-0.5, 0.5])
    env = UnoDiffDriveEnv(arenas=["open"])
    env.reset(seed=0)
    env.step([1.0, 1.0])
    r_smooth = env.step([1.0, 1.0])[1]
    env.reset(seed=0)
    env.step([1.0, 1.0])
    r_jerky = env.step([-1.0, -1.0])[1]
    assert r_smooth > r_jerky


def test_dr_components_toggle_independently():
    nominal = load_config()
    rng = np.random.default_rng(0)
    base = sample_episode_params(nominal, rng).summary()
    assert base["tau_s"] == nominal.motor.tau_s and base["slip_left"] == 0.0
    pairs = {"motor_lag": ["tau_s"], "motor_deadband": ["deadband_pwm"], "slip": ["slip_left", "slip_right"],
             "gain_mismatch": ["gain_left", "gain_right"], "beam_width": ["half_angle_deg"],
             "sonar_noise": ["noise_scale", "dropout_prob", "bias_cm"]}
    for toggle, changed in pairs.items():
        cfg = load_config(overrides={"dr": {toggle: True}})
        s = sample_episode_params(cfg, np.random.default_rng(1)).summary()
        for k in base:
            if k in changed:
                assert s[k] != base[k], (toggle, k)
            else:
                assert s[k] == base[k], (toggle, k)


def test_rule_based_runs_and_beats_driving_blind():
    cfg = load_config()
    pol = RuleBasedAvoider(cfg, seed=0)
    res = evaluate(pol, n_episodes=5, arenas=["open", "sparse"], seed0=0)
    blind = evaluate(type("P", (), {"act": staticmethod(lambda o: np.array([0.7, 0.7], np.float32))})(),
                     n_episodes=5, arenas=["open", "sparse"], seed0=0)
    assert res["ALL"]["collision_rate"] < blind["ALL"]["collision_rate"]
    assert res["ALL"]["mean_distance_m"] > 1.0


def test_rule_based_turns_below_threshold():
    cfg = load_config()
    pol = RuleBasedAvoider(cfg, threshold_cm=35, median_filter=False)
    near = np.array([2 * 20 / 200 - 1] * 4 + [-1, -1, 0, 0], dtype=np.float32)    # 20 cm
    far = np.array([2 * 100 / 200 - 1] * 4 + [-1, -1, 0, 0], dtype=np.float32)    # 100 cm
    assert pol.act(far)[0] == pol.act(far)[1] > 0
    a = pol.act(near)
    assert a[0] == -a[1] and a[0] != 0
    mid = np.array([2 * 40 / 200 - 1] * 4 + [-1, -1, 0, 0], dtype=np.float32)      # 40 cm: inside hysteresis band
    b = pol.act(mid)
    assert b[0] == a[0] and b[1] == a[1]            # keeps turning the same way until > threshold + hysteresis
    assert pol.act(far)[0] == pol.act(far)[1] > 0   # 100 cm clears it
