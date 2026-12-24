
import os

#os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


import jax

jax.config.update("jax_enable_x64", True)


import Master_sim as MS


import numpy as np
import jax.numpy as jnp

import glob


import importlib
importlib.reload(MS)

#Either 'SegII' or 'LeoII'
gal_name = "SegII"

#LeoII: 20pc (or 1pc) , SegII: 0.05pc
r_min = 0.05  # pc

#Minimum dt_override = 2
dt_override = 2

ramp_time = 0

L_out_frac = 0.5

m22_list = [1000, 3000]

R0 = 0.001

# shortens the grid the density lives on and the Poisson integrals run over.
r_cut_kpc_list = [None, 0.1]


no_of_particles = 3000

no_radius_bins = 1000

# Both False is a normal time-dependent, anisotropic run.
frozen = False
sph_sym = False

# Seed for the random phases on the wave amplitudes a_nlm. 42 is the original
# default; any other integer gives a new realisation of the halo (and gets a
# phases<N>_ tag in the checkpoint directory so it doesn't resume a 42 run).
amplitude_phases = 42

# Density the stellar ICs are put in equilibrium with:
#   'auto'     - realised if ramp_time == 0, static otherwise (original behaviour)
#   'static'   - time-averaged density, as in Dalal (stars then feel the full
#                realised field from step 0 if ramp_time == 0)
#   'realised' - step-0 realisation of the wavefunction
ic_density = 'static'

# Modes per chunk in the Poisson solve's (l, m) loop. 
l_band_size = 128
use_multi_gpu = True

#128
r_chunk_size = 32

# (l, m) chunks batched per lax.map step in the merged solver. 
chunk_batch_size = 32

# Particles per streamed chunk inside rho_lm_at_particles. 
particle_chunk_size = 50

# Particles per pass through construct_acc_master_func - the Poisson solve AND
# the angular contraction that follows it, which now run in the same batch.
particle_batch_size = 100

compute_dtype = jnp.complex64


for m22 in m22_list:

    for r_cut_kpc in r_cut_kpc_list:

        if r_cut_kpc is None:

            precomp_file = glob.glob(f'/gpfs/home/jd925/Adding_stellar_masses/precomputed_wf/SegII/NFW_to_cNFW/*m22_{m22}_*truncated*.npz')[0]

        else:

            precomp_file = glob.glob(f'/gpfs/home/jd925/Adding_stellar_masses/precomputed_wf/SegII/NFW_to_cNFW/*m22_{m22}_*cored*.npz')[0]

        precomp_file = 'NFW_to_cNFW/' + precomp_file.split('/')[-1].split('R_j_r_')[-1].split('.npz')[0]

        print(f'Completing sim with: m22 = {m22}, R0 = {R0}, dt = {dt_override}, L_out_frac = {L_out_frac}, r_cut = {r_cut_kpc}')

        sim = MS.StellarSimTDep(gal_name = gal_name, m22 = m22, r_half = R0, r_half_width = 0.05, no_of_particles = no_of_particles, total_evolve_time = 10, r_min = r_min,
                                    r_max_enclosing_frac = 0.99, no_radius_bins = no_radius_bins, dt_override = dt_override, ramp_time=ramp_time,
                                    r_chunk_size=r_chunk_size, l_band_size=l_band_size, compute_dtype=compute_dtype,
                                    use_multi_gpu=use_multi_gpu, L_out_frac=L_out_frac, chunk_batch_size=chunk_batch_size,
                                    frozen=frozen, sph_sym=sph_sym, amplitude_phases=amplitude_phases, r_cut_kpc=r_cut_kpc,
                                    particle_chunk_size=particle_chunk_size,
                                    particle_batch_size=particle_batch_size, precomp_file=precomp_file,
                                    ic_density=ic_density)

        # Keep frozen / sph_sym / truncated runs in their own checkpoint directory -
        # otherwise they resume from, and overwrite, a normal run's checkpoints.
        mode_tag = (('frozen_' if frozen else '') + ('sphsym_' if sph_sym else '')
                    + ('' if r_cut_kpc is None else f'rcut{r_cut_kpc:g}_')
                    + ('' if amplitude_phases == 42 else f'phases{amplitude_phases}_')
                    + ('' if ic_density == 'auto' else f'IC{ic_density}_'))

        precomp_tag = precomp_file.split('3.93152_')[-1]

        sim.run_simulation(checkpoint_every=100,
        checkpoint_dir=f'/gpfs/home/jd925/Adding_stellar_masses/Checkpoints/{gal_name}/NFW_to_cNFW/checkpoints_{mode_tag}m22_{m22}_r0_{R0}_Lout_{L_out_frac}_dt_{dt_override}_{precomp_tag}')


