"""Progress logging + chunked eigenstate-library build for the precompute scripts.

build_eigenstate_library() computes exactly the same (l, n) states as
jsp.init_eigenstate_library (or the capped variant), using the same per-state
solver, but calls it in fixed-size chunks so a timestamped progress line is
printed after each chunk. If a state never converges, the last line printed
tells you which l-range it is in.
"""
import time
from datetime import datetime

import numpy as np
import jax
import jax.numpy as jnp

_T0 = time.time()


def log(msg):
    """Print with wall-clock time and elapsed time since the module was imported."""
    elapsed = time.time() - _T0
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S} | +{h:d}:{m:02d}:{s:02d}] {msg}", flush=True)


def build_eigenstate_library(potential_params, r_min, r_max, a, b, N,
                             lmax_cap=None, nmax_cap=None,
                             batch_size=16, chunk_states=1024):
    from jaxsp.eigenstates_pruess import (eigenstate_library, init_radial_eigenmode_params,
                                          lmax as _lmax, nmax as _nmax)
    from jaxsp.utils import map_vmap

    init_radial_eigenmodes = jax.jit(
        map_vmap(init_radial_eigenmode_params,
                 in_axes=(0, 0, None, None, None, None, None, None),
                 batch_size=batch_size),
        static_argnames="N",
    )
    compute_all_nmax = jax.vmap(_nmax, in_axes=(0, None, None, None, None, None, None))

    log("  computing lmax / nmax(l)...")
    if lmax_cap is None:
        n_l = int(_lmax(potential_params, r_min, r_max, a, b, N))
    else:
        n_l = int(lmax_cap) + 1
    nn = np.array(compute_all_nmax(jnp.arange(n_l), potential_params, r_min, r_max, a, b, N))
    nn = nn[nn > 0]
    if nn.shape[0] == 0:
        return None
    if lmax_cap is not None and len(nn) - 1 < lmax_cap:
        log(f"  lmax_cap={lmax_cap} exceeds the highest l bound in the box ({len(nn) - 1}); using {len(nn) - 1}")
    log(f"  bound states before n cap: lmax={len(nn) - 1}, nmax(l=0)={nn[0]}, J={nn.sum()}")
    if nmax_cap is not None:
        nn = np.minimum(nn, int(nmax_cap))

    ls = np.repeat(np.arange(len(nn)), nn)
    ns = np.concatenate([np.arange(n) for n in nn])
    J = len(ls)
    n_chunks = -(-J // chunk_states)
    log(f"  building J={J} states in {n_chunks} chunks of {chunk_states}")

    name = jax.pure_callback(eigenstate_library.compute_name,
                             jax.ShapeDtypeStruct((), jnp.int64),
                             potential_params, r_min, r_max, a, b, N)

    pieces = []
    t_build = time.time()
    for c, i in enumerate(range(0, J, chunk_states)):
        l_c = ls[i:i + chunk_states]
        n_c = ns[i:i + chunk_states]
        k = len(l_c)
        if k < chunk_states:  # pad final chunk so the jitted function is compiled once
            l_c = np.concatenate([l_c, np.full(chunk_states - k, l_c[-1])])
            n_c = np.concatenate([n_c, np.full(chunk_states - k, n_c[-1])])
        out = init_radial_eigenmodes(jnp.asarray(l_c), jnp.asarray(n_c),
                                     potential_params, r_min, r_max, a, b, N)
        out = jax.block_until_ready(out)
        pieces.append(jax.tree.map(lambda x: x[:k], out))
        dt = time.time() - t_build
        eta = dt / (c + 1) * (n_chunks - c - 1)
        log(f"    chunk {c + 1}/{n_chunks}: l={ls[i]}..{ls[i + k - 1]} done "
            f"({dt:.0f}s total, ETA {eta:.0f}s)")

    params = jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *pieces)
    return eigenstate_library(
        radial_eigenmode_params=params,
        name=name,
        potential_params=potential_params.name,
    )
