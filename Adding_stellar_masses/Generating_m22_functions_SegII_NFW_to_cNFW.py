import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
#os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"   # or: "cuda_async"

#os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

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

import sys


sm = ShardingManager(use_multi_gpu=True)

m22_list = [1000, 3000]
R_bins = [1000]

base_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------- User settings ----------------
# Box radius: eigenmodes satisfy R(r_box) = 0 and the fit runs over [r_min, r_box].
R_BOX_OVER_R200 = 1.0
# Optional caps on the basis (None = keep every state bound inside the box).
# Caps keep l = 0..LMAX_CAP and, for each l, the lowest NMAX_CAP radial states.
LMAX_CAP = 400
NMAX_CAP = 300
# Tidal truncation of the truncated_cNFW profile: rho ~ r^-DELTA_TRUNC beyond RT_TRUNC_PC.
RT_TRUNC_PC = 100.0
DELTA_TRUNC = 5.0
# -----------------------------------------------

# --- Profiles from the end of simple_sim/Plotting/Dalal_vs_gravsphere_prof.ipynb ---
# Base halo: GravSphere run 3 (density_pars_gravsph[2]). Parameters in the precomp file are
# in Schroedinger code units for m22 = 1000 (M200, r_c, r_t); build_profiles converts them
# to the code units of the m22 being run.
grav_ref_file = os.path.join(base_dir, "precomputed_wf", "SegII", "Gravsphere",
                             "precomputed_R_j_r_m22_1000_rbins_1000_M200_246465_c200_3.93152.npz")
_ref = np.load(grav_ref_file)

M22_REF = 1000   # m22 the reference params' code units belong to

truncated_name = f"truncated_cNFW_rt_{RT_TRUNC_PC:g}pc_delta_{DELTA_TRUNC:g}"
profile_names = ['full_NFW', 'cored_NFW', truncated_name]


def build_profiles(m22):
    """Profile parameters and box radius, both in the code units of this m22."""
    u_ref_file = jsp.set_schroedinger_units(M22_REF)
    u_target   = jsp.set_schroedinger_units(m22)

    # Convert code units (m22=1000) -> physical -> code units (target m22), so the physical halo is unchanged.
    # c200 and n are dimensionless.
    M200_ref = _ref['M200'].item() * u_ref_file.to_Msun * u_target.from_Msun
    c200_ref = _ref['c200'].item()
    n_ref    = _ref['n'].item()
    r_c_ref  = _ref['r_c'].item() * u_ref_file.to_Kpc * u_target.from_Kpc

    _tmp = jsp.init_core_NFW_tides_params_from_sample(jnp.array([M200_ref, c200_ref, 0.0, r_c_ref, 1.0, 5.0]))
    R200_ref = float(_tmp.rs * _tmp.c)
    r_box = R_BOX_OVER_R200 * R200_ref

    # full_NFW / cored_NFW have no truncation inside the box: the profile is pure NFW / cNFW
    # for r < r_box. The cNFWt model still needs an r_t, so it is placed at r_box with a very
    # steep fall-off (gamma=100). That only (i) makes total_mass ~= M(<r_box), which is the
    # normalisation the fit needs, and (ii) shifts the potential inside the box by a constant
    # (shell theorem), which leaves the eigenfunctions, and E - Phi(0), unchanged.
    gamma_outside = 100.0
    r_c_full = 0.01 * u_target.from_Kpc     # irrelevant when n = 0

    # truncated_cNFW is cored_NFW with a real truncation inside the same box.
    r_t_trunc = RT_TRUNC_PC * u_target.from_pc

    # param order: M200, c200, n, r_c, r_t, gamma (= delta in jaxsp)  (code units)
    profiles = {
        'full_NFW':     np.array([M200_ref, c200_ref, 0.0,   r_c_full, r_box,     gamma_outside]),
        'cored_NFW':    np.array([M200_ref, c200_ref, n_ref, r_c_ref,  r_box,     gamma_outside]),
        truncated_name: np.array([M200_ref, c200_ref, n_ref, r_c_ref,  r_t_trunc, DELTA_TRUNC]),
    }
    return profiles, r_box


# One (profile, m22) pair per process (PBS array job) so host memory is fully released between
# runs. With m22_list = [1000, 3000]: 0,1 = full_NFW; 2,3 = cored_NFW; 4,5 = truncated_cNFW.
# The array range in job_precomp_NFW_to_cNFW.sh must cover 0..len(runs)-1.
runs = [(name, m22) for name in profile_names for m22 in m22_list]

if 'PBS_ARRAY_INDEX' in os.environ:
    runs = [runs[int(os.environ['PBS_ARRAY_INDEX'])]]
elif len(sys.argv) > 1:
    runs = [runs[int(sys.argv[1])]]

for profile_name, m22 in runs:
    profiles, r_box = build_profiles(m22)

    for R_bin in R_bins:

        log(f"Precomputing for m22={m22}, R_bin={R_bin}, profile={profile_name}...")

        u = jsp.set_schroedinger_units(m22)

        r_min = 0.05

        cNFWtides_params = profiles[profile_name]

        print(f"cNFWtides_params (code units): {cNFWtides_params}")
        print(f"  M200 = {cNFWtides_params[0] * u.to_Msun:.6g} Msun, c200 = {cNFWtides_params[1]:.6g}, "
              f"n = {cNFWtides_params[2]:.6g}, r_c = {cNFWtides_params[3] * u.to_Kpc * 1e3:.6g} pc, "
              f"r_t = {cNFWtides_params[4] * u.to_Kpc * 1e3:.6g} pc, gamma = {cNFWtides_params[5]:.6g}")

        cache_dir = os.path.join(base_dir, "precomputed_wf", "SegII", 'NFW_to_cNFW')
        os.makedirs(cache_dir, exist_ok=True)
        cache_suffix = (f"m22_{float(m22):.6g}_rbins_{int(R_bin)}_M200_{float(cNFWtides_params[0] * u.to_Msun):.6g}"
                        f"_c200_{float(cNFWtides_params[1]):.6g}_{profile_name}"
                        f"_rbox_{R_BOX_OVER_R200:.3g}R200_lmax_{LMAX_CAP}_nmax_{NMAX_CAP}")
        r_j_r_fname = os.path.join(cache_dir, f"precomputed_R_j_r_{cache_suffix}.npz")
        pkl_fname   = os.path.join(cache_dir, f"precomputed_objs_{cache_suffix}.pkl")

        cache_params = {
            'm22': float(m22),
            'r_min': float(r_min),
            'r_box_over_R200': float(R_BOX_OVER_R200),
            'lmax_cap': int(-1 if LMAX_CAP is None else LMAX_CAP),
            'nmax_cap': int(-1 if NMAX_CAP is None else NMAX_CAP),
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
                log(f"Cache already exists for m22={m22}, R_bin={R_bin}, {profile_name}; skipping.")
                Compute = False
            else:
                log(f"Cached {r_j_r_fname} stale (parameter mismatch); recomputing.")

        if Compute:

            log(f"Initializing density parameters...")

            density_params = jsp.init_core_NFW_tides_params_from_sample(cNFWtides_params)

            N = 512
            rmin = 0.01 * u.from_pc
            rmax = r_box
            print(f"  r_box = {rmax * u.to_Kpc * 1e3:.4g} pc, "
                  f"M(<r_box) = {float(jsp.enclosed_mass(rmax, density_params)) * u.to_Msun:.4g} Msun, "
                  f"total mass = {float(jsp.total_mass(density_params)) * u.to_Msun:.4g} Msun")


            log(f"Initializing potential parameters...")
            potential_params = jsp.init_potential_params(density_params, rmin, rmax, N)



            eval_library = jax.vmap(jax.vmap(jsp.eval_radial_eigenmode, in_axes=(None, 0)), in_axes=(0,None))

            N = 1024
            a = 1
            b = 10


            log(f"Initializing eigenstate library...")
            cpu = jax.devices('cpu')[0]
            with jax.default_device(cpu):
                eigenstate_lib = build_eigenstate_library(potential_params, rmin, rmax, a, b, N,
                                                                lmax_cap=LMAX_CAP, nmax_cap=NMAX_CAP)
            log(f"  lmax = {int(np.max(eigenstate_lib.radial_eigenmode_params.l))}, "
                  f"nmax = {int(np.max(eigenstate_lib.radial_eigenmode_params.n)) + 1}")
            log(f"  eigenstate_lib.J={eigenstate_lib.J}, J % {len(jax.devices())} devices = {eigenstate_lib.J % len(jax.devices())}")

            rmin = r_min * u.from_pc

            tol = 1e-7
            log(f"Initializing wavefunction parameters...")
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
                    rmin=rmin, rmax=rmax, profile=profile_name, **cache_params)
            with open(pkl_fname, 'wb') as f:
                pickle.dump({'eigenstate_lib': eigenstate_lib, 'wavefunction_params': wavefunction_params}, f)

            log(f"Saved {r_j_r_fname}")

            del eigenstate_lib, wavefunction_params, R_j_r, potential_params, density_params, r
            gc.collect()
            jax.clear_caches()
            gc.collect()
