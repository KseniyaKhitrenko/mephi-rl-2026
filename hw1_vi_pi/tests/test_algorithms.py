import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from algorithms import (
    compute_value_function,
    extract_policy,
    extract_policy_from_v,
    policy_iteration,
    value_iteration,
)


def test_value_iteration_grid_world():
    V_star = value_iteration(verbose=False)
    pi_star = extract_policy(V_star)

    assert pi_star.item((1, 1)) in ["U", "R"]
    assert pi_star.item((0, 1)) == "R"
    assert pi_star.item((2, 0)) == "U"
    assert V_star.item((0, 2)) == 0 and V_star.item((2, 2)) == 0
    assert np.isclose(V_star.item((0, 1)), 10.0)


def test_policy_evaluation_and_improvement():
    env = gym.make("FrozenLake-v1", is_slippery=False, render_mode=None)
    try:
        test_policy = np.ones(16, dtype=int)
        test_policy.put(14, 2)
        test_policy.put(15, 0)

        V_eval = compute_value_function(test_policy, env, gamma=0.9, theta_eval=1e-10)

        assert np.isclose(V_eval.item(0), 0.0, atol=0.01)
        assert np.isclose(V_eval.item(14), 1.0, atol=0.01)

        policy_impr = extract_policy_from_v(V_eval, env, gamma=0.9)
        assert policy_impr.item(6) == 1 and policy_impr.item(1) == 2
    finally:
        env.close()


def test_policy_iteration_deterministic():
    env = gym.make("FrozenLake-v1", is_slippery=False, render_mode=None)
    try:
        optimal_policy, V_optimal = policy_iteration(env, gamma=0.9, theta_eval=1e-10, verbose=False)
        assert optimal_policy.item(10) == 1
        assert np.isclose(V_optimal.item(10), 0.9, atol=0.01)
    finally:
        env.close()


def test_policy_iteration_stochastic():
    env = gym.make("FrozenLake-v1", is_slippery=True, render_mode=None)
    try:
        _, V_optimal_slip = policy_iteration(env, gamma=0.9, theta_eval=1e-10, verbose=False)
        assert np.isclose(V_optimal_slip.item(14), 0.64, atol=0.05)
    finally:
        env.close()
