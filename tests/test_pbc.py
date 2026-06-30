import jax
import jax.numpy as jnp

from resonance_flow.losses import get_steric_clash_loss


def test_periodic_boundary_conditions() -> None:
    """Verify steric clash loss works with PBC."""
    # Atoms at opposite ends of a 10.0 Angstrom box
    box_size = 10.0
    loss_fn = get_steric_clash_loss(box_size=box_size)

    # Atom 1 at 0.1, Atom 2 at 9.9
    # Real distance = 0.2 across boundary
    positions = jnp.array([[0.1, 0.0, 0.0], [9.9, 0.0, 0.0]])
    atom_radii = jnp.array([1.0, 1.0])  # Radii sum = 2.0

    loss = loss_fn(positions, atom_radii)
    # Distance = 0.2, Radii sum = 2.0 -> Overlap = 1.8
    # Loss = (1.8^2) / 2 * 2 (both directions) = 3.24
    assert jnp.isclose(loss, 3.24, atol=1e-5), (
        f"Expected exact PBC collision loss of 3.24, got {loss}"
    )

    # Gradients point in the direction that *increases* the loss.
    # d(Loss)/d(x0) = -3.6, d(Loss)/d(x1) = 3.6
    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(positions, atom_radii)
    assert jnp.isclose(grads[0, 0], -3.6, atol=1e-5)
    assert jnp.isclose(grads[1, 0], 3.6, atol=1e-5)
    print("PBC steric clash test passed!")


if __name__ == "__main__":
    test_periodic_boundary_conditions()
