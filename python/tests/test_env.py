import numpy as np
import pytest
import tui_fighter as tf


def test_shapes_bot_mode():
    env = tf.VecEnv(8, opponent="bot", frame_skip=4, seed=1)
    obs = env.reset()
    assert obs.shape == (8, tf.OBS_SIZE) and obs.dtype == np.float32
    obs, rew, done, result = env.step(np.zeros(8, dtype=np.int64))
    assert obs.shape == (8, tf.OBS_SIZE)
    assert rew.shape == (8,) and done.shape == (8,) and result.shape == (8,)


def test_shapes_selfplay():
    env = tf.VecEnv(4, opponent="none")
    obs = env.reset()
    assert obs.shape == (4, 2, tf.OBS_SIZE)
    obs, rew, done, result = env.step(np.zeros((4, 2), dtype=np.int64))
    assert rew.shape == (4, 2)
    # zero-sum shaping
    assert np.allclose(rew[:, 0], -rew[:, 1])


def test_bad_actions_rejected():
    env = tf.VecEnv(2)
    with pytest.raises(ValueError):
        env.step(np.zeros(3, dtype=np.int64))
    with pytest.raises(ValueError):
        env.step(np.full(2, tf.NUM_ACTIONS, dtype=np.int64))


def rollout(seed, steps=600):
    env = tf.VecEnv(4, opponent="bot", seed=seed)
    env.reset()
    rng = np.random.default_rng(seed)
    total = np.zeros(4)
    for _ in range(steps):
        _, r, _, _ = env.step(rng.integers(0, tf.NUM_ACTIONS, 4))
        total += r
    return total, env.state()


def test_deterministic():
    a, sa = rollout(3)
    b, sb = rollout(3)
    assert np.array_equal(a, b) and np.array_equal(sa, sb)


def test_episodes_finish_and_autoreset():
    env = tf.VecEnv(16, opponent="bot", bot_level=2, frame_skip=4)
    env.reset()
    rng = np.random.default_rng(0)
    results = []
    for _ in range(20000):
        _, _, done, result = env.step(rng.integers(0, tf.NUM_ACTIONS, 16))
        results.extend(result[done].tolist())
        if len(results) >= 16:
            break
    assert len(results) >= 16
    assert set(results) <= {-1, 0, 1}
