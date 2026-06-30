import jax
import jax.numpy as jnp

from resonance_flow.model import TransformerCoordinatePredictor
from resonance_flow.train import create_train_state, train_step


def test_full_training_run() -> None:
    """Verify the end-to-end training loop runs and learning occurs."""
    rng = jax.random.PRNGKey(0)
    rng, init_rng = jax.random.split(rng)

    model = TransformerCoordinatePredictor(vocab_size=21, d_model=16, num_heads=2, num_layers=1)
    state = create_train_state(init_rng, model, learning_rate=0.01)

    batch_size = 1
    seq_len = 10
    batch = jax.random.randint(rng, (batch_size, seq_len), 0, 21)
    atom_radii = jnp.ones((seq_len,)) * 1.5
    measured_rdcs = jnp.ones((seq_len - 2,))

    initial_loss = None
    final_loss = None

    for step in range(25):
        rng, dropout_rng = jax.random.split(rng)
        state, loss, _, _, _ = train_step(state, batch, dropout_rng, atom_radii, measured_rdcs)
        if step == 0:
            initial_loss = loss
        if step == 24:
            final_loss = loss

    assert initial_loss is not None
    assert final_loss is not None
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"


def test_main_runs() -> None:
    """Verify main script executes without error to maintain coverage."""
    from resonance_flow.train import main

    state = main(num_steps=1)
    assert state is not None
