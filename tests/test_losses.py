from typing import Any

import hypothesis.extra.numpy as hnp
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
from hypothesis import given, settings

from resonance_flow.losses import get_steric_clash_loss, rdc_loss


@settings(deadline=None)
@given(
    positions=hnp.arrays(dtype=float, shape=(2, 3), elements=st.floats(-10.0, 10.0)),
    radii=hnp.arrays(dtype=float, shape=(2,), elements=st.floats(0.1, 5.0)),
)
def test_steric_clash_gradient(positions: Any, radii: Any) -> None:
    loss_fn = get_steric_clash_loss()
    positions = jnp.array(positions, dtype=jnp.float32)
    radii = jnp.array(radii, dtype=jnp.float32)

    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(positions, radii)

    assert not jnp.isnan(loss)
    assert loss >= 0.0
    assert grads.shape == positions.shape
    assert not jnp.any(jnp.isnan(grads))


def test_steric_clash_perfect_overlap() -> None:
    """Edge case: exact overlap (distance 0) should not produce NaN gradients."""
    loss_fn = get_steric_clash_loss()
    positions = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    atom_radii = jnp.array([1.0, 1.0])

    grad_fn = jax.value_and_grad(loss_fn)
    loss, grads = grad_fn(positions, atom_radii)

    assert not jnp.isnan(loss)
    assert loss > 0.0
    assert not jnp.any(jnp.isnan(grads))


@settings(deadline=None)
@given(
    vectors=hnp.arrays(dtype=float, shape=(6, 3), elements=st.floats(-1.0, 1.0)),
    measured=hnp.arrays(dtype=float, shape=(6,), elements=st.floats(-10.0, 10.0)),
)
def test_rdc_gradient(vectors: Any, measured: Any) -> None:
    from hypothesis import assume

    norms = jnp.linalg.norm(vectors, axis=-1)
    assume(jnp.all(norms > 1e-4))

    vectors = vectors / norms[..., None]

    # Must have 5 independent basis directions to fit the 5-parameter Saupe tensor
    # otherwise jnp.linalg.lstsq gradients produce NaNs due to rank deficiency.
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    A = jnp.stack([x**2 - z**2, y**2 - z**2, 2 * x * y, 2 * x * z, 2 * y * z], axis=1)
    assume(jnp.linalg.matrix_rank(A) >= 5)

    vectors = jnp.array(vectors, dtype=jnp.float32)
    measured = jnp.array(measured, dtype=jnp.float32)

    grad_fn = jax.value_and_grad(rdc_loss)
    loss, grads = grad_fn(vectors, measured)

    assert not jnp.isnan(loss)
    assert loss >= 0.0
    assert grads.shape == vectors.shape
    assert not jnp.any(jnp.isnan(grads))
