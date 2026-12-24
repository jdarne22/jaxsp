"""
Where does the isotropic Eddington inversion in SimInit.Teodori_ICs fail across
the (m22, R0) Latin square run by Running_sims_NN.py?

For every m22 with a precomputed .npz this rebuilds the exact potential the
stellar ICs are inverted in - the full-library step-0 monopole
(Rho_lm_Builder.full_library_initial_monopole, same amplitude_phases and
ramp_time as the runs) - then sweeps the Plummer scale R0 on a fine grid and
records min f / max |f| over the energies build_f1 checks
(eps > 1e-2 psi_max). Negative => Teodori_ICs raises ValueError.

Only the R_j_r .npz is read, not the eigenstate .pkl, so this runs on CPU.

The f(eps) quadrature below is a line-for-line copy of build_f1 in Sim_init.py,
vectorised over R0. As a check it ALSO calls the real Teodori_ICs at each Latin
square point and records whether it raised; the two must agree (printed and
stored).

Outputs (Plotting/Eddington_scan/):
    eddington_scan.npz   - the grid, the metric, the Latin-square points
    eddington_scan.png/.pdf - the heatmap
"""
import os
import sys

import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")
import jax.numpy as jnp
import numpy as np

sys.path.append('/gpfs/home/jd925/Adding_stellar_masses')
import jaxsp as jsp
from jaxsp.constants import GN

import Sim_init
import Building_rho_lms
import Maths_funcs as MF

# ---- must match Running_sims_NN.py ---------------------------------------
gal_name = "SegII"
r_min = 0.05
no_radius_bins = 1000
r_max_enclosing_frac = 0.99
ramp_time = 0
amplitude_phases = 42
ls = '/gpfs/home/jd925/Adding_stellar_masses/Simulation_emulator/Combined_ma_R0_emulator/best_latin_square_sample.txt'
precomp_dir = '/gpfs/home/jd925/Adding_stellar_masses/precomputed_wf/SegII/Latin_square_ma_R0'
halo_suffix = 'rbins_1000_M200_2.57636e+06_c200_13.2743'
# Teodori_ICs: a_plummer = r_half * 0.7, M_plummer = 1e6 Msun (f is linear in
# M_plummer, so its sign - and min f / max|f| - does not depend on it).
A_OVER_R0 = 0.7
M_PLUMMER_MSUN = 1e6
# ---------------------------------------------------------------------------

R0_grid_pc = np.logspace(-1.5, 2.0, 141)

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Plotting', 'Eddington_scan')
os.makedirs(out_dir, exist_ok=True)
cache_dir = os.path.join(out_dir, 'rho_mono_cache')
os.makedirs(cache_dir, exist_ok=True)

m22_list = np.loadtxt(ls, skiprows=1, usecols=0)
R0_list = np.loadtxt(ls, skiprows=1, usecols=1) / 1000  # kpc


def make_sim_init(m22):
    """SimInit with the full library loaded from the .npz only (no .pkl)."""
    cache_suffix = f'm22_{m22:.6g}_{halo_suffix}'
    si = Sim_init.SimInit(m22, 0.01, r_min, r_max_enclosing_frac, no_radius_bins, gal_name,
                          precomp_file=f'Latin_square_ma_R0/{cache_suffix}')
    si.u = jsp.set_schroedinger_units(m22)
    si.G = GN.value * (si.u.from_cm**3) / (si.u.from_g * si.u.from_s**2)

    data = np.load(si.r_j_r_fname)
    if not si._cache_valid(data, si.cache_params):
        raise RuntimeError(f'{si.r_j_r_fname} does not match the run parameters')
    si.rmin = data['rmin'].item()
    si.rmax = data['rmax'].item()
    si.l = data['l']
    si.l_full = np.asarray(si.l).copy()
    si.aj_2 = data['aj_2']
    si.total_mass = data['total_mass'].item()
    si.R_j_r = data['R_j_r']
    si.r = jnp.logspace(jnp.log10(si.rmin), jnp.log10(si.rmax), no_radius_bins)
    return si


def rho_mono_for(m22):
    """Step-0 IC monopole for this m22, cached to disk."""
    fname = os.path.join(cache_dir, f'rho_mono_m22_{m22:.6g}_phases{amplitude_phases}.npz')
    si = None
    if os.path.isfile(fname):
        d = np.load(fname)
        r, rho, rho_static = d['r'], d['rho_mono'], d['rho_static']
    else:
        si = make_sim_init(m22)
        rb = Building_rho_lms.Rho_lm_Builder(si, None, jnp.complex64, 32, ramp_time,
                                             amplitude_phases=amplitude_phases)
        rho = np.asarray(rb.full_library_initial_monopole())
        rb.ic_density = 'static'
        rho_static = np.asarray(rb.full_library_initial_monopole())
        r = np.asarray(si.r)
        np.savez(fname, r=r, rho_mono=rho, rho_static=rho_static)
    return si, r, rho, rho_static


def eddington_metric(r, rho_mono, G, M_plummer, a_plummer):
    """build_f1 from Sim_init.Teodori_ICs, returning min f / max|f| over the
    checked energies (eps > 1e-2 psi_max) instead of raising."""
    r = jnp.asarray(r)
    rho_mono = jnp.asarray(rho_mono)

    M_enc_arr = MF.Enclosed_mass(r, rho_mono)
    M_core = 4/3 * jnp.pi * rho_mono[0] * r[0]**3
    M_enc_arr = M_enc_arr + M_core
    M_tot = M_enc_arr[-1]

    integrand_in = G * M_enc_arr / r**2
    dA_in = 0.5 * (integrand_in[1:] + integrand_in[:-1]) * jnp.diff(r)
    psi_in = jnp.concatenate([jnp.cumsum(dA_in[::-1])[::-1], jnp.array([0.0])])

    s_out = (1.0 - 1e-10)**(1/3)
    r_out = jnp.maximum(a_plummer * s_out / jnp.sqrt(1 - s_out**2), r[-1] * 10.0)
    r_tail = jnp.logspace(jnp.log10(r[-1] * 1.0001), jnp.log10(r_out), 2000)
    r_tab = jnp.concatenate([r, r_tail])
    M_tab = jnp.concatenate([M_enc_arr, jnp.full_like(r_tail, M_tot)])
    rho_bg = jnp.concatenate([rho_mono, jnp.zeros_like(r_tail)])
    psi_r = jnp.concatenate([psi_in + G * M_tot / r[-1], G * M_tot / r_tail])

    dpsi_dr = - G * M_tab / r_tab**2
    drho_dr = -15 * M_plummer * r_tab / (4 * jnp.pi * a_plummer**5) * (1 + r_tab**2 / a_plummer**2)**(-7/2)
    drho_dpsi = drho_dr / dpsi_dr
    d2rho_dr2 = -15 * M_plummer / (4 * jnp.pi * a_plummer**5) * ((1 + r_tab**2 / a_plummer**2)**(-7/2) - r_tab * 7 * (1 + r_tab**2/a_plummer**2)**(-9/2) * r_tab/a_plummer**2)
    d2psi_dr2 = 2 * G * M_tab / r_tab**3 - 4 * jnp.pi * G * rho_bg
    d2rho_dpsi2 = (d2rho_dr2 * dpsi_dr - drho_dr * d2psi_dr2) / dpsi_dr**3

    epsilons = psi_r[::-1][1:]
    psi_asc = psi_r[::-1]
    d2rho_dpsi2_asc = d2rho_dpsi2[::-1]

    u_q = jnp.linspace(0.0, 1.0, 1000)**2
    integrand_Q = jnp.interp(epsilons[:, None] * (1 - u_q[None, :]**2), psi_asc, d2rho_dpsi2_asc)
    dA_Q = 0.5 * (integrand_Q[:, 1:] + integrand_Q[:, :-1]) * jnp.diff(u_q)
    second_term = jnp.sqrt(epsilons) * jnp.sum(dA_Q, axis=1)
    f_eps = (drho_dpsi[-1] / jnp.sqrt(epsilons) + 2 * second_term) / (jnp.sqrt(8.0) * jnp.pi**2)

    checked = epsilons > 1e-2 * epsilons[-1]
    f_chk = jnp.where(checked, f_eps, jnp.nan)
    metric = jnp.nanmin(f_chk) / jnp.nanmax(jnp.abs(f_chk))
    n_neg = jnp.sum((f_eps < 0) & checked)
    return float(metric), int(n_neg)


class _StubBuilder:
    def initialise(self):
        pass


def teodori_raises(si, rho_mono, R0_kpc):
    """Run the real Teodori_ICs at this point; True if it raises ValueError."""
    si.Rho_lm_builder = _StubBuilder()
    si.rho_mono_IC = jnp.asarray(rho_mono)
    si.no_of_particles = 1000
    try:
        si.Teodori_ICs(M_PLUMMER_MSUN * si.u.from_Msun, R0_kpc * si.u.from_Kpc * A_OVER_R0)
        return False
    except ValueError:
        return True


metric = np.full((len(m22_list), len(R0_grid_pc)), np.nan)
r_core_pc = np.full(len(m22_list), np.nan)
latin_metric = np.full(len(m22_list), np.nan)
latin_fails_real = np.zeros(len(m22_list), dtype=bool)

for i, (m22, R0) in enumerate(zip(m22_list, R0_list)):
    if not os.path.isfile(f'{precomp_dir}/precomputed_R_j_r_m22_{m22:.6g}_{halo_suffix}.npz'):
        print(f'm22 = {m22:.6g}: no .npz, skipping', flush=True)
        continue
    si, r, rho, rho_static = rho_mono_for(m22)
    if si is None:
        si = Sim_init.SimInit(m22, 0.01, r_min, r_max_enclosing_frac, no_radius_bins, gal_name,
                              precomp_file=f'Latin_square_ma_R0/m22_{m22:.6g}_{halo_suffix}')
        si.u = jsp.set_schroedinger_units(m22)
        si.G = GN.value * (si.u.from_cm**3) / (si.u.from_g * si.u.from_s**2)
        si.r = jnp.asarray(r)
    u, G = si.u, si.G
    to_pc = u.to_Kpc * 1000

    # Soliton core radius: where the time-averaged density first drops to half its centre.
    half = np.nonzero(rho_static < 0.5 * rho_static[0])[0]
    if half.size:
        r_core_pc[i] = r[half[0]] * to_pc

    M_pl = M_PLUMMER_MSUN * u.from_Msun
    for j, R0_pc in enumerate(R0_grid_pc):
        metric[i, j], _ = eddington_metric(r, rho, G, M_pl, R0_pc / 1000 * u.from_Kpc * A_OVER_R0)

    latin_metric[i], n_neg = eddington_metric(r, rho, G, M_pl, R0 * u.from_Kpc * A_OVER_R0)
    latin_fails_real[i] = teodori_raises(si, rho, R0)
    agree = (n_neg > 0) == latin_fails_real[i]
    print(f'm22 = {m22:8.6g}  R0 = {R0*1000:7.3f} pc  r_c = {r_core_pc[i]:.3g} pc  '
          f'metric = {latin_metric[i]: .3e}  n_neg = {n_neg:4d}  '
          f'Teodori_ICs raises = {latin_fails_real[i]}  {"OK" if agree else "MISMATCH"}', flush=True)

np.savez(os.path.join(out_dir, 'eddington_scan.npz'),
         m22=m22_list, R0_latin_pc=R0_list * 1000, R0_grid_pc=R0_grid_pc, metric=metric,
         r_core_pc=r_core_pc, latin_metric=latin_metric, latin_fails_real=latin_fails_real,
         amplitude_phases=amplitude_phases, a_over_R0=A_OVER_R0)

# ------------------------------------------------------------------ plot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

x = np.log10(m22_list) - 22  # log10(m_a / eV)
dx = np.diff(x).mean()
x_edges = np.concatenate([x - dx/2, [x[-1] + dx/2]])
y = np.log10(R0_grid_pc)
dy = np.diff(y).mean()
y_edges = np.concatenate([y - dy/2, [y[-1] + dy/2]])

# min f / max|f| lies in [-1, 1] by construction.
bounds = [-1.0, -0.5, -0.2, -0.1, -0.05, -0.01, 0.0, 1.0]
colors = ['#7f1418', '#a8201f', '#cf3a2f', '#e8705a', '#f1a08a', '#fbd3c6', '#f0f0f0']
cmap = ListedColormap(colors)
norm = BoundaryNorm(bounds, cmap.N)

fig, ax = plt.subplots(figsize=(8.5, 6.5))
pcm = ax.pcolormesh(x_edges, y_edges, metric.T, cmap=cmap, norm=norm, shading='flat')
ax.contour(x, y, metric.T, levels=[0.0], colors='k', linestyles='--', linewidths=1.2)

ax.plot(x, np.log10(r_core_pc), color='#2a7ae2', lw=2, label=r'soliton core $r_c$ ($\bar\rho = \rho_0/2$)')

ok = ~latin_fails_real & np.isfinite(latin_metric)
bad = latin_fails_real
ax.scatter(x[ok], np.log10(R0_list[ok] * 1000), marker='o', s=55, facecolor='white',
           edgecolor='k', lw=1.2, zorder=5, label='Latin-square run: ICs OK')
ax.scatter(x[bad], np.log10(R0_list[bad] * 1000), marker='X', s=80, facecolor='k',
           edgecolor='white', lw=1.0, zorder=5, label='Latin-square run: Teodori_ICs raises')

ax.set_xlim(x_edges[0], x_edges[-1])
ax.set_ylim(y_edges[0], y_edges[-1])
ax.set_xlabel(r'$\log_{10}(m_a\,/\,\mathrm{eV})$')
ax.set_ylabel(r'$\log_{10}(R_0\,/\,\mathrm{pc})$   (Plummer $a = %.1f\,R_0$)' % A_OVER_R0)
ax.set_title('Isotropic Eddington inversion (Teodori_ICs), Plummer tracer in Segue 2 FDM halo\n'
             r'$M_{200} = 2.58\times10^6\,M_\odot$, $c_{200} = 13.27$, step-0 realised monopole, phases = %d'
             % amplitude_phases, fontsize=10)
ax.legend(loc='lower left', fontsize=8, framealpha=0.9)

secx = ax.secondary_xaxis('top', functions=(lambda v: v + 22, lambda v: v - 22))
secx.set_xlabel(r'$\log_{10}\,m_{22}$')

labels = ['< −0.5', '−0.5…−0.2', '−0.2…−0.1', '−0.1…−0.05', '−0.05…−0.01', '−0.01…0', 'consistent']
cb = fig.colorbar(pcm, ax=ax, spacing='uniform',
                  ticks=[(lo + hi) / 2 for lo, hi in zip(bounds[:-1], bounds[1:])])
cb.ax.set_yticklabels(labels)
cb.ax.minorticks_off()
cb.set_label(r'$\min_{\varepsilon} f\,/\,\max_{\varepsilon}|f|$   ($\varepsilon > 10^{-2}\psi_{\max}$)')

fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'eddington_scan.png'), dpi=200)
fig.savefig(os.path.join(out_dir, 'eddington_scan.pdf'))
print('n Latin points failing:', int(latin_fails_real.sum()), '/', int(np.isfinite(latin_metric).sum()))
print('saved to', out_dir)
