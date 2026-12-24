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

os.environ['GS2_OBJECT'] = 'Seg2'

import sys

sys.path.append('/gpfs/home/jd925/GravSphere2')
from gravsphere2 import *
from dynesty import DynamicNestedSampler
from time import perf_counter  # after the star import so it can't be shadowed



sm = ShardingManager(use_multi_gpu=True)

m22_list = [10000]
R_bins = [1000]

# Box radius: r_box = min(R_BOX_OVER_R200 * R200, radius enclosing R_MAX_ENCLOSING_FRAC of the
# total mass). Eigenmodes satisfy R(r_box) = 0 and the fit runs over [r_min, r_box].
R_BOX_OVER_R200 = 1.0
R_MAX_ENCLOSING_FRAC = 0.99


# Only build the modes the sim will keep. The sim keeps l < round(L_out_frac * (2L - 1)),
# with L = l_max + 1 of the FULL library, so with L_out_frac = 0.1 that is ~20% of the l
# values. Set to None to build the full library. The resulting file must be run with
# L_out_frac <= L_out_frac_cap (a larger value cannot be recovered from it).
L_out_frac_cap = 0.1

## Getting Gravsphere posterior draws 


#open sampling chain, in this case we open one that should have been already run (Fornax sim for 100 tracers + PMs)

diro = '/gpfs/home/jd925/GravSphere2/Output/Segue2_new_priors/'
print(diro)
resu = DynamicNestedSampler.restore(str(diro + 'Sampler Chains/seg2_chk')).results

s1flat = resu.samples_equal(rstate=np.random.default_rng(1))      # equal-weight posterior samples, shape (Nsamp, ndims)

ndraws = 2
rng_p = np.random.default_rng(5)

iM = 2*n_betpars + nu_components

density_pars_gravsph = np.zeros((ndraws, 6))

for j in range(ndraws):
    random_draw = rng_p.integers(0, len(s1flat))
    theta = np.copy(s1flat[random_draw])
    for i in logthis:                    # exponentiate the log-sampled parameters
        theta[i] = 10.0**theta[i]
    Mppars = theta[iM:iM+6]  # coreNFWtides
    Mppars[2], Mppars[3] = Mppars[3], Mppars[2]  
    density_pars_gravsph[j, :] = Mppars # shape (ndraws, 6)

# One draw per process (PBS array job) so host memory is fully released between draws
if 'PBS_ARRAY_INDEX' in os.environ:
    draws = [int(os.environ['PBS_ARRAY_INDEX'])]
elif len(sys.argv) > 1:
    draws = [int(sys.argv[1])]
else:
    draws = range(ndraws)

for m22 in m22_list:
    for R_bin in R_bins:
        for draw in draws:

            print(f"Precomputing for m22={m22}, R_bin={R_bin}, draw={draw}...")

            u = jsp.set_schroedinger_units(m22)

            r_min = 0.05

            cNFWtides_params = density_pars_gravsph[draw, :]

            cNFWtides_params

            multiplier = [u.from_Msun, 1.0, 1.0, u.from_Kpc, u.from_Kpc, 1.0]

            cNFWtides_params = cNFWtides_params * np.array(multiplier)

            print(f"cNFWtides_params: {cNFWtides_params}")


            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precomputed_wf", "SegII", 'Gravsphere')
            os.makedirs(cache_dir, exist_ok=True)
            cache_suffix = f"m22_{float(m22):.6g}_rbins_{int(R_bin)}_M200_{float(cNFWtides_params[0]):.6g}_c200_{float(cNFWtides_params[1]):.6g}_rbox_{R_BOX_OVER_R200:.3g}R200"
            if L_out_frac_cap is not None:
                cache_suffix += f"_Lcap_{L_out_frac_cap:g}"
            r_j_r_fname = os.path.join(cache_dir, f"precomputed_R_j_r_{cache_suffix}.npz")
            pkl_fname   = os.path.join(cache_dir, f"precomputed_objs_{cache_suffix}.pkl")

            cache_params = {
                'm22': float(m22),
                'r_min': float(r_min),
                'r_box_over_R200': float(R_BOX_OVER_R200),
                'r_max_enclosing_frac': float(R_MAX_ENCLOSING_FRAC),
                'no_radius_bins': int(R_bin),
                'M200': float(cNFWtides_params[0]),
                'c200': float(cNFWtides_params[1]),
                'n': float(cNFWtides_params[2]),
                'r_c': float(cNFWtides_params[3]),
                'r_t': float(cNFWtides_params[4]),
                'gamma': float(cNFWtides_params[5]),
            }
            if L_out_frac_cap is not None:
                cache_params['L_out_frac_cap'] = float(L_out_frac_cap)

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
                # R200 = rs * c200 for this draw (code units)
                r_R200 = R_BOX_OVER_R200 * float(density_params.rs * density_params.c)
                r_enc = float(jsp.enclosing_radius(R_MAX_ENCLOSING_FRAC, density_params))
                rmax = min(r_R200, r_enc)
                print(f"  {R_BOX_OVER_R200:g} R200 = {r_R200 * u.to_Kpc * 1e3:.4g} pc, "
                      f"r_enc({R_MAX_ENCLOSING_FRAC:g}) = {r_enc * u.to_Kpc * 1e3:.4g} pc; "
                      f"box set by {'R200' if r_R200 <= r_enc else 'enclosed mass'}")
                M_box = float(jsp.enclosed_mass(rmax, density_params))
                M_tot = float(jsp.total_mass(density_params))
                print(f"  r_box = {rmax * u.to_Kpc * 1e3:.4g} pc, M(<r_box) = {M_box * u.to_Msun:.4g} Msun, "
                      f"total mass = {M_tot * u.to_Msun:.4g} Msun (enclosed fraction {M_box / M_tot:.4f})")


                print("Initializing potential parameters...")
                potential_params = jsp.init_potential_params(density_params, rmin, rmax, N)



                eval_library = jax.vmap(jax.vmap(jsp.eval_radial_eigenmode, in_axes=(None, 0)), in_axes=(0,None))

                N = 1024
                a = 1
                b = 10


                print("Initializing eigenstate library...")
                cpu = jax.devices('cpu')[0]
                with jax.default_device(cpu):
                    # lmax only counts bound states per l (cheap); the expensive part is
                    # building the modes, which l_cap restricts.
                    L_full = int(jsp.lmax(potential_params, rmin, rmax, a, b, N))
                    if L_out_frac_cap is not None:
                        l_cap = int(round(L_out_frac_cap * (2 * L_full - 1)))
                        print(f"  Full library has L = {L_full} (l = 0..{L_full - 1}); "
                              f"building only l < {l_cap} (L_out_frac_cap = {L_out_frac_cap})")
                    else:
                        l_cap = L_full
                    eigenstate_lib = jsp.init_eigenstate_library(potential_params, rmin, rmax, a, b, N, l_cap=l_cap)
                print(f"  eigenstate_lib.J={eigenstate_lib.J}, J % {len(jax.devices())} devices = {eigenstate_lib.J % len(jax.devices())}")

                rmin = r_min * u.from_pc

                tol = 1e-7
                print("Initializing wavefunction parameters...")
                wavefunction_params = jsp.init_wavefunction_params(eigenstate_lib, density_params, rmin, rmax, tol, sharding_manager=sm)


                r = jnp.logspace(jnp.log10(rmin), jnp.log10(rmax), R_bin)

                Nj = eigenstate_lib.J
                chunk = 256
                R_j_r_chunks = []
                n_chunks = -(-Nj // chunk)
                print(f"Evaluating {Nj} radial modes in {n_chunks} chunks of {chunk}...", flush=True)
                t_start = perf_counter()
                for i in range(0, Nj, chunk):
                    chunk_result = eval_library(r, jax.tree.map(lambda x: x[i:i+chunk], eigenstate_lib.radial_eigenmode_params))
                    R_j_r_chunks.append(np.array(chunk_result))
                    done = i // chunk + 1
                    if done == 1 or done % 100 == 0 or done == n_chunks:
                        elapsed = perf_counter() - t_start
                        eta = elapsed / done * (n_chunks - done)
                        print(f"    chunk {done}/{n_chunks} ({100 * done / n_chunks:.1f}%), "
                              f"{elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left", flush=True)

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
                        L_full=np.int64(L_full), l_cap=np.int64(l_cap),
                        rmin=rmin, rmax=rmax, **cache_params)
                with open(pkl_fname, 'wb') as f:
                    pickle.dump({'eigenstate_lib': eigenstate_lib, 'wavefunction_params': wavefunction_params}, f)

                del eigenstate_lib, wavefunction_params, R_j_r, potential_params, density_params, r
                gc.collect()
                jax.clear_caches()
                gc.collect()