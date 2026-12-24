import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
#os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"   # or: "cuda_async"

#os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

import os
import pickle
from time import time

from Sharding_manager import ShardingManager
from precomp_progress import log, build_eigenstate_library

import jaxsp as jsp

import jax
print(jax.devices())
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp

import gc



sm = ShardingManager(use_multi_gpu=True)


ls_file = '/gpfs/home/jd925/Adding_stellar_masses/Simulation_emulator/Combined_ma_R0_emulator/best_latin_square_sample.txt'
m22_all = np.loadtxt(ls_file, skiprows=1, usecols=0)

idx = os.environ.get("PBS_ARRAY_INDEX")
# Optional: LS_INDICES="3:7:14:15" maps array index 0,1,2,... onto those rows of the
# latin square, so only selected points are rerun (submit with -J 0-<len-1>).
# Use ':' as separator -- qsub -v splits its argument on commas.
ls_subset = os.environ.get("LS_INDICES")
if idx is not None and ls_subset:
    idx = [s for s in ls_subset.replace(",", ":").split(":") if s.strip()][int(idx)].strip()
m22_list = [m22_all[int(idx)]] if idx is not None else m22_all
log(f"Latin-square row {idx} of {len(m22_all)}: m22 = {list(m22_list)}")
R_bins = [1000]


density_pars_gravsph = [10**6.411006, 13.274292, 0.510810, 10**-1.952592, 10**-0.268462, 4.507214]


for m22 in m22_list:
    for R_bin in R_bins:

        
        log(f"Precomputing for m22={m22}, R_bin={R_bin}...")

        u = jsp.set_schroedinger_units(m22)

        r_min = 0.05
        r_max_enclosing_frac = 0.99

        cNFWtides_params = np.array(density_pars_gravsph)

        multiplier = [u.from_Msun, 1.0, 1.0, u.from_Kpc, u.from_Kpc, 1.0]

        cNFWtides_params = cNFWtides_params * np.array(multiplier)

        print(f"cNFWtides_params: {cNFWtides_params}")


        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed_wf", "SegII", 'Latin_square_ma_R0')
        os.makedirs(cache_dir, exist_ok=True)
        cache_suffix = f"m22_{float(m22):.6g}_rbins_{int(R_bin)}_M200_{float(cNFWtides_params[0] * u.to_Msun):.6g}_c200_{float(cNFWtides_params[1]):.6g}"
        r_j_r_fname = os.path.join(cache_dir, f"precomputed_R_j_r_{cache_suffix}.npz")
        pkl_fname   = os.path.join(cache_dir, f"precomputed_objs_{cache_suffix}.pkl")
        y_lm_fname  = os.path.join(cache_dir, f"precomputed_Y_lm_{cache_suffix}.npz")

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
        }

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

        Compute = True

        if os.path.isfile(r_j_r_fname):
            data = np.load(r_j_r_fname)
            if _cache_valid(data, cache_params) and 'l' in data.files:
                log(f"Cache already v2 for m22={m22}, R_bin={R_bin}; skipping.")
                Compute = False
            elif _cache_valid(data, cache_params):
                print(f"Cache is v1 (float64, no embedded arrays); recomputing as v2...")
            else:
                print(f"Cached {r_j_r_fname} stale (parameter mismatch); recomputing.")

        if Compute:

            log("Initializing density parameters...")

            density_params = jsp.init_core_NFW_tides_params_from_sample(cNFWtides_params)

            N = 512
            rmin = 0.01 * u.from_pc
            rmax = jsp.enclosing_radius(r_max_enclosing_frac, density_params)


            log("Initializing potential parameters...")
            potential_params = jsp.init_potential_params(density_params, rmin, rmax, N)



            eval_library = jax.vmap(jax.vmap(jsp.eval_radial_eigenmode, in_axes=(None, 0)), in_axes=(0,None))

            N = 1024
            a = 1
            b = 10


            log("Initializing eigenstate library...")
            cpu = jax.devices('cpu')[0]
            with jax.default_device(cpu):
                # Same states/solver as jsp.init_eigenstate_library, built in chunks with progress lines
                eigenstate_lib = build_eigenstate_library(potential_params, rmin, rmax, a, b, N)
            log(f"  eigenstate_lib.J={eigenstate_lib.J}, J % {len(jax.devices())} devices = {eigenstate_lib.J % len(jax.devices())}")

            rmin = r_min * u.from_pc

            tol = 1e-7
            log("Initializing wavefunction parameters...")
            wavefunction_params = jsp.init_wavefunction_params(eigenstate_lib, density_params, rmin, rmax, tol, sharding_manager=sm)


            r = jnp.logspace(jnp.log10(rmin), jnp.log10(rmax), R_bin)

            log("Evaluating R_j(r) on the radial grid...")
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
            M200       = float(cNFWtides_params[0])
            c200       = float(cNFWtides_params[1])
            n          = float(cNFWtides_params[2])
            r_c        = float(cNFWtides_params[3])
            r_t        = float(cNFWtides_params[4])
            gamma      = float(cNFWtides_params[5])

            np.savez(r_j_r_fname,
                    R_j_r=R_j_r.astype(np.float32),
                    l=l, E=E, aj_2=aj_2, total_mass=np.float64(total_mass),
                    rmin=rmin, rmax=rmax, **cache_params)
            with open(pkl_fname, 'wb') as f:
                pickle.dump({'eigenstate_lib': eigenstate_lib, 'wavefunction_params': wavefunction_params}, f)
            log(f"Saved {r_j_r_fname}")

            del eigenstate_lib, wavefunction_params, R_j_r, potential_params, density_params, r
            gc.collect()
            jax.clear_caches()
            gc.collect()