import numpy as np

from evaluation import evaluate
from main import _validate_graph_expected_hash


class _BCOnlyAgent:
    config = {
        "action_dim": 2,
        "horizon_length": 1,
        "action_chunking": True,
        "ob_dims": [3],
    }

    def sample_actions(self, observations, rng=None):
        return np.ones((2,), dtype=np.float32)

    def compute_flow_actions(self, observations, noises):
        return np.zeros_like(noises)


class _OneStepEnv:
    def __init__(self):
        self.actions = []

    def reset(self):
        return np.zeros((3,), dtype=np.float32), {}

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        return np.zeros((3,), dtype=np.float32), 0.0, True, False, {}


def test_bc_only_evaluation_uses_flow_actor_without_best_of_n_or_puzzle_readout():
    env = _OneStepEnv()
    stats, _, _ = evaluate(
        _BCOnlyAgent(), env, num_eval_episodes=1, action_dim=2, bc_only=True,
    )
    assert len(env.actions) == 1
    np.testing.assert_array_equal(env.actions[0], np.zeros((2,), dtype=np.float32))
    assert isinstance(stats, dict)


def test_graph_target_expected_hash_check():
    class Target:
        graph_hash = "expected"

    _validate_graph_expected_hash(Target(), "expected")
    try:
        _validate_graph_expected_hash(Target(), "different")
    except ValueError as exc:
        assert "target hash" in str(exc)
    else:
        raise AssertionError("expected a graph-hash mismatch to fail")

