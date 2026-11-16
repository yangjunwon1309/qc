import jax.numpy as jnp
import numpy as np

from agents.acfql import bc_flow_chunk_loss
from utils.datasets import Dataset


def test_none_mode_is_bitwise_legacy_chunk_loss():
    error = jnp.asarray(np.arange(60, dtype=np.float32).reshape(3, 5, 4) / 7.0)
    valid = jnp.asarray([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=jnp.float32)
    legacy = jnp.mean(error * valid[..., None])
    actual = bc_flow_chunk_loss(error, valid, mode='none')
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(legacy))


def test_graph_adv_weights_scale_only_bc_flow_rows():
    error = jnp.ones((2, 5, 3), dtype=jnp.float32)
    valid = jnp.asarray([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=jnp.float32)
    weights = jnp.asarray([1.0, 0.25], dtype=jnp.float32)
    loss = bc_flow_chunk_loss(error, valid, mode='graph_adv', weight=weights)
    expected = jnp.mean(error * valid[..., None] * weights[:, None, None])
    np.testing.assert_array_equal(np.asarray(loss), np.asarray(expected))


def test_sample_sequence_preserves_memmapped_weight_by_row(monkeypatch):
    import numpy as np

    n = 8
    weights = np.arange(n, dtype=np.float32) / 10.0
    dataset = Dataset.create(
        observations=np.zeros((n, 3), dtype=np.float32),
        next_observations=np.zeros((n, 3), dtype=np.float32),
        actions=np.zeros((n, 2), dtype=np.float32),
        rewards=np.zeros((n,), dtype=np.float32),
        terminals=np.zeros((n,), dtype=np.float32),
        masks=np.ones((n,), dtype=np.float32),
        bc_weight=weights,
    )
    monkeypatch.setattr(np.random, 'randint', lambda high, size: np.asarray([3], dtype=np.int64))
    batch = dataset.sample_sequence(batch_size=1, sequence_length=5, discount=0.99)
    np.testing.assert_array_equal(batch['bc_weight'], np.asarray([weights[3]]))
