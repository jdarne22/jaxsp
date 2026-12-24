"""
Computes everything Plotting/Testing_phases_scatter.ipynb plots and saves it
to Plotting/Phases_scatter_data/, so the notebook never has to load the
(~5 GB each) final checkpoints itself. Run with job_phases_scatter_plot_data.sh.

Output files (all radii in pc, times in Gyr):
    subsample_scatter_high_ma.npz - 100 random sets of 25 stars from one high m_a run
    subsample_scatter_low_ma.npz  - the same for one low m_a run
    phase_scatter_high_ma.npz     - final half-light radius of each high m_a run
    phase_scatter_low_ma.npz      - final half-light radius of each low m_a run
    vel_disp_scatter_high_ma.npz  - line-of-sight velocity dispersion against projected
    vel_disp_scatter_low_ma.npz     radius (km/s): mean and scatter over sets and phases
"""

import gc
import glob
import os
import pickle
import re
import sys
import time

sys.path.append('/gpfs/home/jd925/Adding_stellar_masses')

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jaxsp as jsp


sim_dir = '/gpfs/home/jd925/Adding_stellar_masses/Checkpoints/SegII/Varying_amplitude_phases'
out_dir = '/gpfs/home/jd925/Adding_stellar_masses/simple_sim/Plotting/Phases_scatter_data'

m22_high = 3000
m22_low = 250

# Random subsets drawn from the first run at each m_a
no_of_sets = 100
stars_per_set = 25
subset_seed = 42

# Projected-radius bins for the velocity dispersion
no_R_bins = 5
min_stars_per_bin = 3


def find_runs(m22):
    runs = sorted(glob.glob(f'{sim_dir}/checkpoints_rcut2_*ICstatic*m22_{m22}_*'))
    if not runs:
        raise FileNotFoundError(f'No m22 = {m22} runs found in {sim_dir}')
    return runs


def load_checkpoint(run_dir):
    print(f'Loading {run_dir}', flush=True)
    start = time.time()

    # The pickle holds tens of millions of small objects. Garbage collection
    # repeatedly rescans them while loading, so switch it off for the load.
    gc.disable()
    try:
        with open(os.path.join(run_dir, 'checkpoint_final.pkl'), 'rb') as f:
            state = pickle.load(f)
    finally:
        gc.enable()

    print(f'  loaded in {time.time() - start:.0f} s', flush=True)
    return state


def projected_radius(xy):
    """Projected radius from the median centre. xy: (..., stars, 2)."""
    centred = xy - np.median(xy, axis=-2, keepdims=True)
    return np.sqrt(np.sum(centred**2, axis=-1))


def gaussian_log_likelihood(x, mu, sigma):
    x = np.asarray(x)[:, None, None]      # (N, 1, 1)
    mu = mu[None, :, None]                # (1, Nmu, 1)
    sigma = sigma[None, None, :]          # (1, 1, Nsigma)
    logL = -0.5*((x - mu)/sigma)**2 - np.log(sigma) - 0.5*np.log(2*np.pi)
    return logL.sum(axis=0)               # (Nmu, Nsigma)


def save(file_name, **data):
    path = os.path.join(out_dir, file_name)
    np.savez(path, **data)
    print(f'Saved {path}', flush=True)


def subsample_scatter(state, run_dir, u, m22, file_name):
    to_pc = float(u.to_Kpc) * 1000
    particles = state['particle_states']

    # (stars, times, 2)
    xy = np.array([np.asarray(p['positions_xyz'], dtype=float)[:, :2] for p in particles])
    no_times = xy.shape[1]
    print(f'  position history: {xy.shape}', flush=True)

    rng = np.random.default_rng(subset_seed)
    star_idx = np.array([rng.choice(len(particles), stars_per_set, replace=False)
                         for _ in range(no_of_sets)])

    r_half = np.empty((no_of_sets, no_times))
    for i, idx in enumerate(star_idx):
        r = projected_radius(xy[idx].transpose(1, 0, 2))     # (times, stars)
        r_half[i] = np.median(r, axis=1) * to_pc

    final_r_half = r_half[:, -1]

    mu = np.linspace(np.min(final_r_half), np.max(final_r_half), 100)
    # At least 0.1-50 pc, extended at the same spacing if the scatter is larger
    std_max = max(50, 3 * np.std(final_r_half))
    std = np.linspace(0.1, std_max, int(round(100 * std_max / 50)))
    logL = gaussian_log_likelihood(final_r_half, mu, std)
    i, j = np.unravel_index(np.argmax(logL), logL.shape)
    print(f'  best fit: mu = {mu[i]:.2f} pc, sigma = {std[j]:.2f} pc', flush=True)

    save(file_name,
         time=np.arange(no_times) * state['sim_time'] / no_times * float(u.to_Gyr),
         r_half=r_half, final_r_half=final_r_half, star_idx=star_idx,
         mu=mu, std=std, logL=logL, best_mu=mu[i], best_std=std[j],
         m22=m22, run_dir=run_dir)
    return star_idx


def binned_dispersion(r, vz, inner_edges):
    """
    Line-of-sight velocity dispersion in bins of projected radius, about the
    mean velocity of the whole sample (not of each bin, which would be badly
    biased with ~5 stars per bin). Bins with < min_stars_per_bin stars are NaN.
    Returns (dispersion per bin, stars per bin, dispersion of the whole sample).
    """
    n = len(vz)
    dv2 = (vz - np.mean(vz))**2 * n / (n - 1)
    which_bin = np.searchsorted(inner_edges, r, side='right')

    counts = np.bincount(which_bin, minlength=no_R_bins)
    disp = np.full(no_R_bins, np.nan)
    for b in range(no_R_bins):
        if counts[b] >= min_stars_per_bin:
            disp[b] = np.sqrt(np.mean(dv2[which_bin == b]))
    return disp, counts, np.sqrt(np.mean(dv2))


def velocity_dispersion_scatter(xy, vz, star_idx, seeds, m22, file_name):
    """
    Mean (mu) and scatter (sigma) of the velocity dispersion against projected
    radius, at the final time, across (a) the 25-star sets drawn from the first
    run and (b) all stars of each run with different phases.
    xy: (runs, stars, 2) in pc, vz: (runs, stars) in km/s.
    """
    radii = projected_radius(xy)

    # The same equal-number bins, from all runs pooled, are used throughout
    inner_edges = np.quantile(radii, np.linspace(0, 1, no_R_bins + 1)[1:-1])
    pooled_bin = np.searchsorted(inner_edges, radii, side='right')
    R_bin = np.array([np.median(radii[pooled_bin == b]) for b in range(no_R_bins)])

    phase = [binned_dispersion(radii[k], vz[k], inner_edges) for k in range(len(xy))]
    subset = [binned_dispersion(projected_radius(xy[0, idx]), vz[0, idx], inner_edges)
              for idx in star_idx]

    out = {}
    for name, results in [('subset', subset), ('phase', phase)]:
        disp, counts, total = (np.array(a) for a in zip(*results))
        out[f'{name}_disp'] = disp                           # (samples, bins)
        out[f'{name}_counts'] = counts
        out[f'{name}_mu'] = np.nanmean(disp, axis=0)
        out[f'{name}_sigma'] = np.nanstd(disp, axis=0, ddof=1)
        out[f'{name}_no_valid'] = np.sum(np.isfinite(disp), axis=0)
        out[f'{name}_total_disp'] = total                    # all radii together
        out[f'{name}_total_mu'] = np.mean(total)
        out[f'{name}_total_sigma'] = np.std(total, ddof=1)
        print(f'  m22 = {m22}, {name}: R = {np.round(R_bin, 1)} pc\n'
              f'    mu    = {np.round(out[f"{name}_mu"], 4)} km/s\n'
              f'    sigma = {np.round(out[f"{name}_sigma"], 4)} km/s\n'
              f'    valid samples per bin = {out[f"{name}_no_valid"]}\n'
              f'    all radii: mu = {out[f"{name}_total_mu"]:.4f}, '
              f'sigma = {out[f"{name}_total_sigma"]:.4f} km/s', flush=True)

    save(file_name, R_bin=R_bin, inner_edges=inner_edges, phase_seeds=np.array(seeds),
         m22=m22, **out)


def phase_scatter(m22, file_name, subsample_file, vel_disp_file):
    u = jsp.set_schroedinger_units(m22)
    to_pc = float(u.to_Kpc) * 1000
    runs = find_runs(m22)

    seeds, xy, vz = [], [], []
    for k, run_dir in enumerate(runs):
        state = load_checkpoint(run_dir)

        final_xy = np.array([p['positions_xyz'][-1][:2] for p in state['particle_states']],
                            dtype=float)
        xy.append(final_xy * to_pc)
        vz.append(np.array([p['velocities_cart'][-1][2] for p in state['particle_states']],
                           dtype=float) * float(u.to_kms))
        seeds.append(int(re.search(r'phases(\d+)_', run_dir).group(1)))

        if k == 0:
            star_idx = subsample_scatter(state, run_dir, u, m22, subsample_file)

        # Free this checkpoint before the next one is read
        del state

    xy, vz = np.array(xy), np.array(vz)
    radii = projected_radius(xy)                             # (runs, stars)
    final_r_half = np.median(radii, axis=1)
    print(f'm22 = {m22}: R_half = {final_r_half} pc, std = {np.std(final_r_half):.4f} pc',
          flush=True)

    save(file_name, phase_seeds=np.array(seeds), final_r=radii,
         final_r_half=final_r_half, scatter=np.std(final_r_half),
         m22=m22, run_dirs=np.array(runs))

    velocity_dispersion_scatter(xy, vz, star_idx, seeds, m22, vel_disp_file)


if __name__ == '__main__':
    os.makedirs(out_dir, exist_ok=True)
    phase_scatter(m22_low, 'phase_scatter_low_ma.npz', 'subsample_scatter_low_ma.npz',
                  'vel_disp_scatter_low_ma.npz')
    phase_scatter(m22_high, 'phase_scatter_high_ma.npz', 'subsample_scatter_high_ma.npz',
                  'vel_disp_scatter_high_ma.npz')
    print('Done', flush=True)
