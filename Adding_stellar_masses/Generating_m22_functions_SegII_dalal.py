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

import jaxsp as jsp

import jax
print(jax.devices())
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp

import gc


from scipy.optimize import brentq


sm = ShardingManager(use_multi_gpu=True)

m22_list = [1000]
R_bins = [1000]


## Getting Dalal parameter draws


G = 4.30091e-3                     # pc (km/s)^2 / Msun

# --- Segue 2 inputs from the paper ---
R_half_2D = 40.5                   # pc, projected Plummer half-light radius (distance-corrected)
r_half = 1.34 * R_half_2D          # pc, 3D half-light radius (their factor 1.34)
v_half_prior = (1.0, 5.0)          # km/s, uniform prior on v_1/2 for Segue 2


m   = lambda x: np.log1p(x) - x / (1 + x)      # NFW mass function
X_MAX = brentq(lambda x: (1 + x)**2 * np.log1p(x) - x * (1 + 2 * x), 1, 3)  # 2.16258
F_MAX = m(X_MAX) / X_MAX


def nfw_params(v_half, k):
    """Return (rho_s [Msun/pc^3], r_s [pc]) given v_1/2 at r_half and v_max = k v_1/2."""
    target = F_MAX / k**2                          # m(y)/y at y = r_half / r_s
    y = brentq(lambda y: m(y) / y - target, 1e-8, X_MAX)   # inner branch: r_half < r_max
    r_s = r_half / y
    v_max = k * v_half
    rho_s = v_max**2 / (4 * np.pi * G * r_s**2 * F_MAX)
    return rho_s, r_s

H0 = 70e-6                               # km/s/pc (70 km/s/Mpc)
rho_crit = 3 * H0**2 / (8 * np.pi * G)   # Msun/pc^3 (~1.36e-7)

def rhos_rs_to_m200_c200(rho_s, r_s):
    # mean density inside r200 = 200 rho_crit  =>  m(c)/c^3 = 200 rho_crit / (3 rho_s)
    c200 = brentq(lambda c: m(c) / c**3 - 200 * rho_crit / (3 * rho_s), 1e-3, 1e5)
    M200 = 4 * np.pi * rho_s * r_s**3 * m(c200)
    return M200, c200


vh_vals = [1, 3]
k_vals = [1.1, 1.5]

nfw_params_dalal = []
for vh in vh_vals:
    for k in k_vals:
        rs_, rss = nfw_params(vh, k)
        m200, c200 = rhos_rs_to_m200_c200(rs_, rss)
        nfw_params_dalal.append((m200, c200, 0, 0.01, c200*rss/1e3, 5))


# param order m200, c200, n, r_c, r_t, gamma
cNFWt_params = np.array(nfw_params_dalal)


for m22 in m22_list:
    for R_bin in R_bins:

        for gravdraw in range(len(cNFWt_params)):

            print(f"Precomputing for m22={m22}, R_bin={R_bin}...")

            u = jsp.set_schroedinger_units(m22)

            r_min = 0.05
            r_max_enclosing_frac = 0.99

            cNFWtides_params = cNFWt_params[gravdraw, :]

            multiplier = [u.from_Msun, 1.0, 1.0, u.from_Kpc, u.from_Kpc, 1.0]

            cNFWtides_params = cNFWtides_params * np.array(multiplier)

            print(f"cNFWtides_params: {cNFWtides_params}")


            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed_wf", "SegII", 'Dalal')
            os.makedirs(cache_dir, exist_ok=True)
            cache_suffix = f"m22_{float(m22):.6g}_rbins_{int(R_bin)}_M200_{float(cNFWtides_params[0]):.6g}_c200_{float(cNFWtides_params[1]):.6g}"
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
                    print(f"Cache already v2 for m22={m22}, R_bin={R_bin}; skipping.")
                    Compute = False
                elif _cache_valid(data, cache_params):
                    print(f"Cache is v1 (float64, no embedded arrays); recomputing as v2...")
                else:
                    print(f"Cached {r_j_r_fname} stale (parameter mismatch); recomputing.")

            if Compute:

                print("Initializing density parameters...")

                density_params = jsp.init_core_NFW_tides_params_from_sample(cNFWtides_params)

                N = 512
                rmin = 0.01 * u.from_pc
                rmax = jsp.enclosing_radius(r_max_enclosing_frac, density_params)

                print("Initializing potential parameters...")
                potential_params = jsp.init_potential_params(density_params, rmin, rmax, N)



                eval_library = jax.vmap(jax.vmap(jsp.eval_radial_eigenmode, in_axes=(None, 0)), in_axes=(0,None))

                N = 1024
                a = 1
                b = 10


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

                del eigenstate_lib, wavefunction_params, R_j_r, potential_params, density_params, r
                gc.collect()
                jax.clear_caches()
                gc.collect()

            