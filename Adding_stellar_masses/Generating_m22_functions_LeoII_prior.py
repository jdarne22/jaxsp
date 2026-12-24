import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
#os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"   # or: "cuda_async"

#os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

import os
import pickle

from Sharding_manager import ShardingManager


import jaxsp as jsp

import jax
print(jax.devices())
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp

import gc

import sys


np.random.seed(42)

def Uniform_prior(lo, hi):
    return np.random.uniform(lo, hi)

def Uniform_log_prior(lo, hi):
    return 10**np.random.uniform(np.log10(lo), np.log10(hi))


sm = ShardingManager(use_multi_gpu=True)

m22_list = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
R_bins = 1000

n_draws = 100

# Max eigenstate library size; larger draws OOM on an 80GB A100 (J=4.36M crashed, 351k worked)
J_MAX = 1_000_000

if 'PBS_ARRAY_INDEX' in os.environ:
    draws = [int(os.environ['PBS_ARRAY_INDEX'])]
elif len(sys.argv) > 1:
    draws = [int(sys.argv[1])]
else:
    draws = range(n_draws)


for m22 in m22_list:
    for draw in draws:

        # Seed per (m22, draw) so each PBS array task gets a distinct, reproducible draw
        np.random.seed(42 + 1000 * m22 + draw)

        print(f"Precomputing for m22={m22}, R_bin={R_bins}, draw={draw}...")

        u = jsp.set_schroedinger_units(m22)

        r_min = 20
        r_max_enclosing_frac = 0.99



        sampled_M200 = Uniform_log_prior(1e8, 1e11) * u.from_Msun

        sampled_c200 = Uniform_prior(5, 20)

        sampled_n = Uniform_prior(0, 0.6)

        sampled_r_c = Uniform_log_prior(10**(-3), 10**(-1)) * u.from_Kpc

        sampled_r_t = Uniform_log_prior(10**(-0.8), 10**(0.5)) * u.from_Kpc

        sampled_delta = Uniform_prior(3, 5.0)

        cNFWtides_params = jnp.array([
        sampled_M200,
        sampled_c200,
        sampled_n,
        sampled_r_c,
        sampled_r_t,
        sampled_delta
        ])

        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed_wf", "LeoII", 'Uniform_prior', f'M22_{m22}')
        os.makedirs(cache_dir, exist_ok=True)
        cache_suffix = f"m22_{float(m22):.6g}_rbins_{int(R_bins)}_M200_{float(cNFWtides_params[0] * u.to_Msun):.6g}_c200_{float(cNFWtides_params[1]):.6g}"
        r_j_r_fname = os.path.join(cache_dir, f"precomputed_R_j_r_{cache_suffix}.npz")
        pkl_fname   = os.path.join(cache_dir, f"precomputed_objs_{cache_suffix}.pkl")

        cache_params = {
            'm22': float(m22),
            'r_min': float(r_min),
            'r_max_enclosing_frac': float(r_max_enclosing_frac),
            'no_radius_bins': int(R_bins),
            'M200': float(cNFWtides_params[0]),
            'c200': float(cNFWtides_params[1]),
            'n': float(cNFWtides_params[2]),
            'r_c': float(cNFWtides_params[3]),
            'r_t': float(cNFWtides_params[4]),
            'gamma': float(cNFWtides_params[5]),
        }


        print("Initializing density parameters...")

        density_params = jsp.init_core_NFW_tides_params_from_sample(cNFWtides_params)

        N = 512
        rmin = .1 * u.from_pc
        rmax = jsp.enclosing_radius(0.999, density_params)

        print("Initializing potential parameters...")
        potential_params = jsp.init_potential_params(density_params, rmin, rmax, N)



        eval_library = jax.vmap(jax.vmap(jsp.eval_radial_eigenmode, in_axes=(None, 0)), in_axes=(0,None))

        N = 1024
        a = 1
        b = 10

        rmax = jsp.enclosing_radius(r_max_enclosing_frac, density_params)

        print("Initializing eigenstate library...")
        cpu = jax.devices('cpu')[0]
        with jax.default_device(cpu):
            eigenstate_lib = jsp.init_eigenstate_library(potential_params, rmin, rmax, a, b, N)
        print(f"  eigenstate_lib.J={eigenstate_lib.J}, J % {len(jax.devices())} devices = {eigenstate_lib.J % len(jax.devices())}")

        # Skip draws whose eigenstate library is too large to fit on the GPU
        if eigenstate_lib.J > J_MAX:
            print(f"  SKIPPING m22={m22}, draw={draw}: J={eigenstate_lib.J} > J_MAX={J_MAX} "
                  f"(M200={cache_params['M200'] * u.to_Msun:.4g} Msun, c200={cache_params['c200']:.4g}, "
                  f"r_t={cache_params['r_t'] * u.to_Kpc:.4g} kpc)")
            del eigenstate_lib, potential_params, density_params
            gc.collect()
            jax.clear_caches()
            continue

        rmin = r_min * u.from_pc

        tol = 1e-7
        print("Initializing wavefunction parameters...")
        wavefunction_params = jsp.init_wavefunction_params(eigenstate_lib, density_params, rmin, rmax, tol, sharding_manager=sm)

        r = jnp.logspace(jnp.log10(rmin), jnp.log10(rmax), R_bins)

        Nj = eigenstate_lib.J
        chunk = 256
        R_j_r_chunks = []
        for i in range(0, Nj, chunk):
            chunk_result = eval_library(r, jax.tree.map(lambda x: x[i:i+chunk], eigenstate_lib.radial_eigenmode_params))
            R_j_r_chunks.append(np.array(chunk_result))

        R_j_r = np.concatenate(R_j_r_chunks, axis=1)

        l          = np.array(eigenstate_lib.radial_eigenmode_params.l)
        E          = np.array(eigenstate_lib.radial_eigenmode_params.E)
        aj_2       = np.array(wavefunction_params.aj_2)
        total_mass = float(wavefunction_params.total_mass)

        np.savez(r_j_r_fname,
                R_j_r=R_j_r.astype(np.float32),
                l=l, E=E, aj_2=aj_2, total_mass=np.float64(total_mass),
                rmin=rmin, rmax=rmax, **cache_params)
        with open(pkl_fname, 'wb') as f:
            pickle.dump({'eigenstate_lib': eigenstate_lib, 'wavefunction_params': wavefunction_params}, f)

        del eigenstate_lib, wavefunction_params, R_j_r, potential_params, density_params, r
        gc.collect()
        jax.clear_caches()
        gc.collect()

