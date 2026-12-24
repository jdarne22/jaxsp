import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
#os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"   # or: "cuda_async"

#os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

import sys
import pickle
from time import time

from Sharding_manager import ShardingManager

import jaxsp as jsp

import jax
print(jax.devices())
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp

import gc


sm = ShardingManager(use_multi_gpu=True)

m22_list = [10]
R_bins = [1000]


## (logM200, c200) points along / across the LeoII banana
# Taken from the printed output of simple_sim/Plotting/Sys_vary_profile.ipynb (cell 7).
# Hard-coded because samples_equal() there is unseeded, so re-deriving them would drift.
#   parallel:      16%, 50%, 84% quantiles of logM200 along the ridge
#   perpendicular: k = -2, -1, +1, +2 sigma across the ridge, through the central parallel point

par_pts = np.array([
    [ 8.68839538, 26.03252855],
    [ 9.42099875, 14.0576016 ],
    [10.2780582 ,  7.8573291 ],
])

perp_pts = np.array([
    [ 9.17583764,  8.76673293],
    [ 9.29841819, 11.41216726],
    [ 9.5435793 , 16.70303593],
    [ 9.66615985, 19.34847026],
])

profile_points = (
    [('par',  i, p) for i, p in enumerate(par_pts)] +
    [('perp', i, p) for i, p in enumerate(perp_pts)]
)   # 7 points: indices 0-2 parallel, 3-6 perpendicular

# Remaining coreNFWtides parameters held fixed at the LeoII values
# used in Generating_m22_functions_LeoII.py
n_fixed     = 0.409
r_c_fixed   = 10**(-1.510)   # kpc
r_t_fixed   = 10**0.430   # kpc
gamma_fixed = 3.991

# One point per process (PBS array job) so host memory is fully released between points
if 'PBS_ARRAY_INDEX' in os.environ:
    points = [int(os.environ['PBS_ARRAY_INDEX'])]
elif len(sys.argv) > 1:
    points = [int(sys.argv[1])]
else:
    points = range(len(profile_points))


cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed_wf", "LeoII", "Par_perp")
os.makedirs(cache_dir, exist_ok=True)


def _cache_valid(data, expected):
    for k, v in expected.items():
        if k not in data.files:
            return False
        cached = data[k].item() if data[k].shape == () else data[k]
        if isinstance(v, float):
            if not np.isclose(cached, v):
                return False
        elif cached != v:
            return False
    return True


for m22 in m22_list:
    for R_bin in R_bins:
        for ip in points:

            direction, idx, (logM200, c200) = profile_points[ip]
            M200_Msun = 10.0**logM200

            print(f"Precomputing for m22={m22}, R_bin={R_bin}, {direction}_{idx} "
                  f"(logM200={logM200:.4f}, c200={c200:.4f})...")

            u = jsp.set_schroedinger_units(m22)

            r_min = 20
            r_max_enclosing_frac = 0.99

            cNFWtides_params = np.array([
                M200_Msun * u.from_Msun,
                c200,
                n_fixed,
                r_c_fixed * u.from_Kpc,
                r_t_fixed * u.from_Kpc,
                gamma_fixed,
            ])

            print(f"cNFWtides_params: {cNFWtides_params}")

            cache_suffix = (f"{direction}_{idx}_m22_{float(m22):.6g}_rbins_{int(R_bin)}"
                            f"_logM200_{float(logM200):.6g}_c200_{float(c200):.6g}")
            r_j_r_fname = os.path.join(cache_dir, f"precomputed_R_j_r_{cache_suffix}.npz")
            pkl_fname   = os.path.join(cache_dir, f"precomputed_objs_{cache_suffix}.pkl")

            cache_params = {
                'm22': float(m22),
                'r_min': float(r_min),
                'r_max_enclosing_frac': float(r_max_enclosing_frac),
                'no_radius_bins': int(R_bin),
                'M200': float(cNFWtides_params[0]),
                'c200': float(cNFWtides_params[1]),
                'n': float(cNFWtides_params[2]),
                'r_c': float(cNFWtides_params[3]),
                'r_t': float(cNFWtides_params[4]),
                'gamma': float(cNFWtides_params[5]),
                'logM200_Msun': float(logM200),
                'direction': direction,
                'point_index': int(idx),
            }

            Compute = True

            if os.path.isfile(r_j_r_fname):
                data = np.load(r_j_r_fname)
                if _cache_valid(data, cache_params) and 'l' in data.files:
                    print(f"Cache already v2 for {direction}_{idx}, m22={m22}, R_bin={R_bin}; skipping.")
                    Compute = False
                elif _cache_valid(data, cache_params):
                    print(f"Cache is v1 (float64, no embedded arrays); recomputing as v2...")
                else:
                    print(f"Cached {r_j_r_fname} stale (parameter mismatch); recomputing.")

            if Compute:

                print("Initializing density parameters...")

                density_params = jsp.init_core_NFW_tides_params_from_sample(jnp.array(cNFWtides_params))

                N = 512
                rmin = .1 * u.from_pc
                rmax = jsp.enclosing_radius(0.999, density_params)

                print("Initializing potential parameters...")
                potential_params = jsp.init_potential_params(density_params, rmin, rmax, N)


                eval_library = jax.vmap(jax.vmap(jsp.eval_radial_eigenmode, in_axes=(None, 0)), in_axes=(0, None))

                N = 1024
                a = 1
                b = 10

                rmax = jsp.enclosing_radius(r_max_enclosing_frac, density_params)

                print("Initializing eigenstate library...")
                cpu = jax.devices('cpu')[0]
                with jax.default_device(cpu):
                    eigenstate_lib = jsp.init_eigenstate_library(potential_params, rmin, rmax, a, b, N)
                print(f"  eigenstate_lib.J={eigenstate_lib.J}, J % {len(jax.devices())} devices = {eigenstate_lib.J % len(jax.devices())}")

                rmin = r_min * u.from_pc

                tol = 1e-7
                print("Initializing wavefunction parameters...")
                wavefunction_params = jsp.init_wavefunction_params(eigenstate_lib, density_params, rmin, rmax, tol, sharding_manager=sm)


                r = jnp.logspace(jnp.log10(rmin), jnp.log10(rmax), R_bin)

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

                print(f"Saved {r_j_r_fname}")

                del eigenstate_lib, wavefunction_params, R_j_r, potential_params, density_params, r
                gc.collect()
                jax.clear_caches()
                gc.collect()
