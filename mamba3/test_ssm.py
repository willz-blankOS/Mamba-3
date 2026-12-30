"""
Sanity tests for the Mamba-3 SSM on random input.

Run from the repo root:
    python -m mamba3.test_ssm
"""
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx

from mamba3.nn.ssm import apply_rotation, compute_discrete_rotary_blocks, ssm_chunked_forward
from mamba3.mamba3 import Mamba3, Mamba3_Config, Mamba3MLP

jax.config.update("jax_enable_x64", True)  # tight tolerances for the reference check


def rot2d(phi):
    """[[cos, -sin], [sin, cos]] for angles phi: (..., ) -> (..., 2, 2)."""
    c, s = jnp.cos(phi), jnp.sin(phi)
    return jnp.stack([jnp.stack([c, -s], -1), jnp.stack([s, c], -1)], -2)


def rotate_pairs(v, R):
    """Left-multiply pairs (i, i + D/2) of v: (D, H) by R: (D/2, 2, 2)."""
    v1, v2 = jnp.split(v, 2, axis=0)
    p = jnp.stack([v1, v2], axis=1)              # (D/2, 2, H)
    p = jnp.einsum("dij,djh->dih", R, p)
    return jnp.concatenate([p[:, 0], p[:, 1]], axis=0)


def naive_complex_ssm(x, A, B, C, theta, dt, lam):
    """
    Direct (non-RoPE-trick) exponential-trapezoidal complex SSM from the paper,
    one batch element, zero initial state:
        h_t = a_t R_t h_{t-1} + b_t R_t B_{t-1} x_{t-1}^T + g_t B_t x_t^T
        y_t = C_t^T h_t
    with R_t the rotation by -dt_t * theta_t (the convention used by ssm.py).
    x: (L, H, R)  A: (L, D)  B, C: (L, D, R)  theta: (L, D/2)  dt, lam: (L, 1)
    """
    L, H, _ = x.shape
    D = A.shape[1]
    h = jnp.zeros((D, H))
    prev_bx = jnp.zeros((D, H))
    ys = []
    for t in range(L):
        alpha = jnp.exp(A[t] * dt[t])[:, None]
        beta = (1 - lam[t]) * dt[t] * alpha
        gamma = lam[t] * dt[t]
        R = rot2d(-dt[t] * theta[t])
        bx = B[t] @ x[t].T                       # (D, H)
        h = alpha * rotate_pairs(h, R) + beta * rotate_pairs(prev_bx, R) + gamma * bx
        prev_bx = bx
        ys.append(C[t].T @ h)                    # (R, H)
    return jnp.stack(ys)                         # (L, R, H)


def random_inputs(key, Bsz, L, H, R, D, pair_shared_A):
    ks = jax.random.split(key, 7)
    x = jax.random.normal(ks[0], (Bsz, L, H, R))
    if pair_shared_A:
        a = -jax.nn.softplus(jax.random.normal(ks[1], (Bsz, L, D // 2)))
        A = jnp.concatenate([a, a], axis=-1)    # equal decay within each rotation pair
    else:
        A = -jax.nn.softplus(jax.random.normal(ks[1], (Bsz, L, D)))
    B = jax.random.normal(ks[2], (Bsz, L, D, R))
    C = jax.random.normal(ks[3], (Bsz, L, D, R))
    theta = jax.random.normal(ks[4], (Bsz, L, D // 2))
    dt = jnp.exp(jax.random.uniform(ks[5], (Bsz, L, 1), minval=-4.0, maxval=0.0))
    lam = jax.nn.sigmoid(jax.random.normal(ks[6], (Bsz, L, 1)))
    return x, A, B, C, theta, dt, lam


def run_chunked(x, A, B, C, theta, dt, lam, chunk):
    """Drive ssm_chunked_forward over the sequence in chunks, carrying state."""
    Bsz, L, H, R = x.shape
    D = A.shape[-1]
    z = jnp.zeros((Bsz, D, H))
    last_x = jnp.zeros((Bsz, H, R))
    last_b = jnp.zeros((Bsz, D, R))
    rot = jnp.broadcast_to(jnp.eye(2), (Bsz, D // 2, 2, 2))
    ys = []
    for s in range(0, L, chunk):
        sl = slice(s, s + chunk)
        (z, rot, last_b), y = ssm_chunked_forward(
            x[:, sl], last_x, z, A[:, sl], B[:, sl], C[:, sl], last_b,
            theta[:, sl], dt[:, sl], lam[:, sl], last_cum_rotation=rot,
        )
        last_x = x[:, s + chunk - 1] if s + chunk <= L else x[:, -1]
        ys.append(y)
    return jnp.concatenate(ys, axis=1)          # (B, L, R, H)


def test_rotation():
    key = jax.random.key(0)
    v = jax.random.normal(key, (2, 8, 3))
    eye = jnp.broadcast_to(jnp.eye(2), (2, 4, 2, 2))
    np.testing.assert_allclose(apply_rotation(v, eye), v, atol=1e-12)

    # Rotation preserves the norm of each (i, i + D/2) pair
    blocks = compute_discrete_rotary_blocks(jax.random.normal(key, (2, 4)))
    out = apply_rotation(v, blocks)
    pair_norm = lambda u: u[:, :4] ** 2 + u[:, 4:] ** 2
    np.testing.assert_allclose(pair_norm(out), pair_norm(v), atol=1e-10)
    print("[ok] apply_rotation: identity + norm preservation")


def test_matches_naive_reference():
    Bsz, L, H, R, D = 2, 12, 4, 3, 8
    inp = random_inputs(jax.random.key(1), Bsz, L, H, R, D, pair_shared_A=True)
    y = run_chunked(*inp, chunk=L)
    x, A, B, C, theta, dt, lam = inp
    for b in range(Bsz):
        ref = naive_complex_ssm(x[b], A[b], B[b], C[b], theta[b], dt[b], lam[b])
        np.testing.assert_allclose(y[b], ref, rtol=1e-8, atol=1e-8)
    print("[ok] RoPE-trick scan matches direct complex SSM recurrence")


def test_chunk_invariance():
    Bsz, L, H, R, D = 2, 12, 4, 3, 8
    inp = random_inputs(jax.random.key(2), Bsz, L, H, R, D, pair_shared_A=False)
    full = run_chunked(*inp, chunk=L)
    for chunk in (1, 3, 4):
        np.testing.assert_allclose(run_chunked(*inp, chunk=chunk), full, rtol=1e-8, atol=1e-8)
    print("[ok] output independent of chunk size")


def test_full_model():
    cfg = Mamba3_Config(hidden_dims=64, state_dims=16, heads=4, rank_size=2,
                        chunk_size=4, mlp_inner_dims=128, num_mamba_layers=2)
    x = jax.random.normal(jax.random.key(3), (2, 16, cfg.hidden_dims))

    layer = Mamba3(cfg, rngs=nnx.Rngs(0))
    state, y = layer(x)
    assert y.shape == x.shape, y.shape
    assert state.shape == (2, cfg.state_dims, cfg.heads), state.shape
    assert jnp.all(jnp.isfinite(y)) and jnp.all(jnp.isfinite(state))

    # Causality: changing a future token must not affect earlier outputs
    x2 = x.at[:, 10:].set(jax.random.normal(jax.random.key(4), (2, 6, cfg.hidden_dims)))
    _, y2 = layer(x2)
    np.testing.assert_allclose(y[:, :10], y2[:, :10], rtol=1e-6, atol=1e-6)

    model = Mamba3MLP(cfg, rngs=nnx.Rngs(0))
    out = model(x)
    assert out.shape == x.shape and jnp.all(jnp.isfinite(out))
    assert not jnp.allclose(out, x), "model output equals its input"

    # Gradients flow and are finite
    grads = nnx.grad(lambda m: jnp.mean(m(x) ** 2))(model)
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(jnp.all(jnp.isfinite(g)) for g in leaves)
    assert any(jnp.any(g != 0) for g in leaves)
    print("[ok] Mamba3 / Mamba3MLP: shapes, finiteness, causality, gradients")


if __name__ == "__main__":
    test_rotation()
    test_matches_naive_reference()
    test_chunk_invariance()
    test_full_model()
    print("All tests passed.")
