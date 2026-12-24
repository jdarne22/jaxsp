"""
Eddington scan (see Eddington_scan.py) for the Dalal & Kravtsov 2022
(arXiv:2203.05750) stellar profile instead of a Plummer sphere.

DK22 tracer: exponential projected surface density Sigma(R) = Sigma0 exp(-R / r0),
which deprojects to

    rho(r) = Sigma0 / (pi r0) * K0(r / r0)

with projected half-light radius R_1/2 = 1.678 r0. R0 from the Latin square is
taken to be the projected half-light radius, so r0 = R0 / 1.678.

(DK22 themselves drew velocities from a local Maxwellian with the isotropic
Jeans dispersion, which never fails. This scan asks the stricter question:
does an isotropic equilibrium DF f(eps) >= 0 exist for their profile in our
potentials - i.e. could Teodori_ICs be used unchanged with this profile?)

Reads the potentials cached by Eddington_scan.py
(Plotting/Eddington_scan/rho_mono_cache/), so run that first.

Checks:
  * the generic inversion reproduces Eddington_scan.py's Plummer metric at
    the Latin-square points (same code path, a = 0.7 R0);
  * rho -> f -> rho round trip at each Latin-square point for the K0
    profile, so a negative f near the cusp is not mistaken for quadrature
    noise (and vice versa).
"""
import os
import sys

import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")
import numpy as np
from scipy.special import k0e, k1e

sys.path.append('/gpfs/home/jd925/Adding_stellar_masses')
import jaxsp as jsp
from jaxsp.constants import GN

amplitude_phases = 42
R_HALF_OVER_R0 = 1.678     # projected half-light radius / exponential scale length
M_STAR_MSUN = 1e6          # f is linear in it: sign and min f / max|f| independent of it

here = os.path.dirname(os.path.abspath(__file__))
plummer_dir = os.path.join(here, 'Plotting', 'Eddington_scan')
cache_dir = os.path.join(plummer_dir, 'rho_mono_cache')
out_dir = os.path.join(here, 'Plotting', 'Eddington_scan_DK22')
os.makedirs(out_dir, exist_ok=True)

plum = np.load(os.path.join(plummer_dir, 'eddington_scan.npz'))
m22_list = plum['m22']
R0_latin_pc = plum['R0_latin_pc']
R0_grid_pc = plum['R0_grid_pc']


# ---- tracer profiles: (rho, drho/dr, d2rho/dr2) on r --------------------------
def k0_profile(r, M, r0):
    """rho = M / (2 pi^2 r0^3) K0(r / r0); total mass M (since M = 2 pi Sigma0 r0^2).
    k0e/k1e (K * e^x) avoid overflow/underflow; e^-x underflows cleanly to 0."""
    x = r / r0
    C = M / (2 * np.pi**2 * r0**3)
    ex = np.exp(-x)
    K0 = k0e(x) * ex
    K1 = k1e(x) * ex
    rho = C * K0
    drho = -C * K1 / r0
    d2rho = C * (K0 + K1 / x) / r0**2          # K1' = -K0 - K1/x
    return rho, drho, d2rho


def plummer_profile(r, M, a):
    rho = 3 * M / (4 * np.pi * a**3) * (1 + r**2 / a**2)**(-5/2)
    drho = -15 * M * r / (4 * np.pi * a**5) * (1 + r**2 / a**2)**(-7/2)
    d2rho = -15 * M / (4 * np.pi * a**5) * ((1 + r**2 / a**2)**(-7/2)
                                             - 7 * r**2 / a**2 * (1 + r**2 / a**2)**(-9/2))
    return rho, drho, d2rho


def potential_table(r, rho_mono, G, r_out):
    """psi(r) on the sim grid plus a Keplerian tail, exactly as build_f1."""
    M_enc = np.concatenate([[0.0], np.cumsum(0.5 * (4*np.pi*r[1:]**2*rho_mono[1:]
                                                    + 4*np.pi*r[:-1]**2*rho_mono[:-1]) * np.diff(r))])
    M_enc = M_enc + 4/3 * np.pi * rho_mono[0] * r[0]**3
    M_tot = M_enc[-1]
    integrand = G * M_enc / r**2
    dA = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(r)
    psi_in = np.concatenate([np.cumsum(dA[::-1])[::-1], [0.0]])

    r_out = max(r_out, r[-1] * 10.0)
    r_tail = np.logspace(np.log10(r[-1] * 1.0001), np.log10(r_out), 2000)
    r_tab = np.concatenate([r, r_tail])
    M_tab = np.concatenate([M_enc, np.full_like(r_tail, M_tot)])
    rho_bg = np.concatenate([rho_mono, np.zeros_like(r_tail)])
    psi_r = np.concatenate([psi_in + G * M_tot / r[-1], G * M_tot / r_tail])
    return r_tab, M_tab, rho_bg, psi_r


def eddington(r, rho_mono, G, profile, M, scale, r_out):
    """build_f1's inversion for an arbitrary tracer profile."""
    r_tab, M_tab, rho_bg, psi_r = potential_table(r, rho_mono, G, r_out)
    _, drho_dr, d2rho_dr2 = profile(r_tab, M, scale)

    dpsi_dr = -G * M_tab / r_tab**2
    d2psi_dr2 = 2 * G * M_tab / r_tab**3 - 4 * np.pi * G * rho_bg
    drho_dpsi = drho_dr / dpsi_dr
    d2rho_dpsi2 = (d2rho_dr2 * dpsi_dr - drho_dr * d2psi_dr2) / dpsi_dr**3

    epsilons = psi_r[::-1][1:]
    psi_asc = psi_r[::-1]
    d2_asc = d2rho_dpsi2[::-1]

    u_q = np.linspace(0.0, 1.0, 1000)**2
    integrand_Q = np.interp(epsilons[:, None] * (1 - u_q[None, :]**2), psi_asc, d2_asc)
    dA_Q = 0.5 * (integrand_Q[:, 1:] + integrand_Q[:, :-1]) * np.diff(u_q)
    second = np.sqrt(epsilons) * dA_Q.sum(axis=1)
    f_eps = (drho_dpsi[-1] / np.sqrt(epsilons) + 2 * second) / (np.sqrt(8.0) * np.pi**2)

    checked = epsilons > 1e-2 * epsilons[-1]
    if not np.all(np.isfinite(f_eps[checked])) or not checked.any():
        raise FloatingPointError('non-finite f(eps) in the checked range')
    metric = f_eps[checked].min() / np.abs(f_eps[checked]).max()
    n_neg = int(((f_eps < 0) & checked).sum())
    return metric, n_neg, (r_tab, psi_r, epsilons, f_eps)


def round_trip_error(tab, profile, M, scale, r_lo, r_hi):
    """Median and max |rho_rec / rho - 1| for r in [r_lo, r_hi], with
    rho_rec(r) = 4 pi int_0^psi f(eps) sqrt(2 (psi - eps)) deps."""
    r_tab, psi_r, epsilons, f_eps = tab
    sel = (r_tab >= r_lo) & (r_tab <= r_hi)
    r_s, psi_s = r_tab[sel][::max(1, sel.sum() // 200)], psi_r[sel][::max(1, sel.sum() // 200)]
    # eps = psi (1 - w^2): deps = 2 psi w dw, sqrt(2 (psi - eps)) = sqrt(2 psi) w.
    # f ~ eps^-1/2 at the w -> 1 end: cluster there with w = 1 - (1 - t)^2.
    t = np.linspace(0.0, 1.0, 20001)
    w = 1 - (1 - t)**2
    eps_w = psi_s[:, None] * (1 - w[None, :]**2)
    f_w = np.interp(eps_w, epsilons, f_eps, left=np.nan)
    f_w = np.where(eps_w < epsilons[0], f_eps[0] * np.sqrt(epsilons[0] / np.maximum(eps_w, 1e-300)), f_w)
    integ = f_w * np.sqrt(2 * psi_s[:, None]) * w[None, :] * 2 * psi_s[:, None] * w[None, :]
    integ[:, -1] = 0.0  # integrable eps^-1/2 endpoint
    rho_rec = 4 * np.pi * np.sum(0.5 * (integ[:, 1:] + integ[:, :-1]) * np.diff(w), axis=1)
    rho_true = profile(r_s, M, scale)[0]
    err = np.abs(rho_rec / rho_true - 1)
    return float(np.median(err)), float(err.max())


metric = np.full((len(m22_list), len(R0_grid_pc)), np.nan)
latin_metric = np.full(len(m22_list), np.nan)
latin_nneg = np.zeros(len(m22_list), dtype=int)
latin_rt = np.full((len(m22_list), 2), np.nan)
latin_rt_plummer = np.full((len(m22_list), 2), np.nan)

for i, (m22, R0_pc) in enumerate(zip(m22_list, R0_latin_pc)):
    fname = os.path.join(cache_dir, f'rho_mono_m22_{m22:.6g}_phases{amplitude_phases}.npz')
    if not os.path.isfile(fname):
        print(f'm22 = {m22:.6g}: no cached potential, skipping', flush=True)
        continue
    d = np.load(fname)
    r, rho = np.asarray(d['r'], dtype=np.float64), np.asarray(d['rho_mono'], dtype=np.float64)
    u = jsp.set_schroedinger_units(m22)
    G = float(GN.value * (u.from_cm**3) / (u.from_g * u.from_s**2))
    pc = float(u.from_Kpc) / 1000
    M = M_STAR_MSUN * float(u.from_Msun)

    # K0 tail ~ e^-x: by x = 60 it is e^-60 of the centre.
    for j, R0g in enumerate(R0_grid_pc):
        r0 = R0g / R_HALF_OVER_R0 * pc
        metric[i, j] = eddington(r, rho, G, k0_profile, M, r0, 60 * r0)[0]

    r0 = R0_pc / R_HALF_OVER_R0 * pc
    latin_metric[i], latin_nneg[i], tab = eddington(r, rho, G, k0_profile, M, r0, 60 * r0)
    latin_rt[i] = round_trip_error(tab, k0_profile, M, r0, max(0.05 * r0, r[0]), min(5 * r0, r[-1]))

    # Sanity: same generic code, Plummer at a = 0.7 R0, against Eddington_scan.py.
    a = 0.7 * R0_pc * pc
    s_out = (1.0 - 1e-10)**(1/3)
    pl_metric, pl_nneg, pl_tab = eddington(r, rho, G, plummer_profile, M, a, a * s_out / np.sqrt(1 - s_out**2))
    latin_rt_plummer[i] = round_trip_error(pl_tab, plummer_profile, M, a, max(0.05 * a, r[0]), min(5 * a, r[-1]))
    same_sign = (pl_metric < 0) == (plum['latin_metric'][i] < 0)

    print(f'm22 = {m22:8.6g}  R0 = {R0_pc:7.3f} pc  '
          f'K0: metric = {latin_metric[i]: .3e} n_neg = {latin_nneg[i]:4d} '
          f'round-trip med/max = {latin_rt[i, 0]:.2e}/{latin_rt[i, 1]:.2e}  | '
          f'Plummer check: {pl_metric: .3e} vs {plum["latin_metric"][i]: .3e} '
          f'{"OK" if same_sign else "MISMATCH"} (rt med {latin_rt_plummer[i, 0]:.2e})', flush=True)

np.savez(os.path.join(out_dir, 'eddington_scan_DK22.npz'),
         m22=m22_list, R0_latin_pc=R0_latin_pc, R0_grid_pc=R0_grid_pc, metric=metric,
         latin_metric=latin_metric, latin_nneg=latin_nneg, latin_round_trip=latin_rt,
         latin_round_trip_plummer=latin_rt_plummer, r_core_pc=plum['r_core_pc'],
         R_half_over_r0=R_HALF_OVER_R0, amplitude_phases=amplitude_phases)

print(f'K0 grid: {np.sum(metric < 0)} of {np.isfinite(metric).sum()} (m22, R0) cells have f < 0')
print(f'K0 Latin points failing: {int(np.sum(latin_nneg > 0))} / {int(np.isfinite(latin_metric).sum())}')

# ------------------------------------------------------------------ plot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

x = np.log10(m22_list) - 22
dx = np.diff(x).mean()
x_edges = np.concatenate([x - dx/2, [x[-1] + dx/2]])
y = np.log10(R0_grid_pc)
dy = np.diff(y).mean()
y_edges = np.concatenate([y - dy/2, [y[-1] + dy/2]])

bounds = [-1.0, -0.5, -0.2, -0.1, -0.05, -0.01, 0.0, 1.0]
colors = ['#7f1418', '#a8201f', '#cf3a2f', '#e8705a', '#f1a08a', '#fbd3c6', '#f0f0f0']
cmap = ListedColormap(colors)
norm = BoundaryNorm(bounds, cmap.N)

fig, ax = plt.subplots(figsize=(8.5, 6.5))
pcm = ax.pcolormesh(x_edges, y_edges, metric.T, cmap=cmap, norm=norm, shading='flat')
handles = []
if np.nanmin(metric) < 0:
    ax.contour(x, y, metric.T, levels=[0.0], colors='k', linestyles='--', linewidths=1.2)
    handles.append(Line2D([], [], color='k', ls='--', label='DK22 $K_0$ profile: $f = 0$'))

# Plummer boundaries for comparison: as run (a = 0.7 R0) and with a = R0
# (Plummer's projected half-light radius is a, so a = R0 shifts by log10 0.7).
pm = plum['metric']
ax.contour(x, y, pm.T, levels=[0.0], colors='#6a3d9a', linestyles=':', linewidths=1.4)
ax.contour(x, y + np.log10(0.7), pm.T, levels=[0.0], colors='#6a3d9a', linestyles='-.', linewidths=1.2)
handles += [Line2D([], [], color='#6a3d9a', ls=':', label='Plummer, $a = 0.7R_0$ (as run): $f = 0$'),
            Line2D([], [], color='#6a3d9a', ls='-.', label='Plummer, $a = R_0$: $f = 0$')]

ax.plot(x, np.log10(plum['r_core_pc']), color='#2a7ae2', lw=2)
handles.append(Line2D([], [], color='#2a7ae2', lw=2, label=r'soliton core $r_c$ ($\bar\rho = \rho_0/2$)'))

ok = latin_nneg == 0
ax.scatter(x[ok], np.log10(R0_latin_pc[ok]), marker='o', s=55, facecolor='white', edgecolor='k', lw=1.2, zorder=5)
ax.scatter(x[~ok], np.log10(R0_latin_pc[~ok]), marker='X', s=80, facecolor='k', edgecolor='white', lw=1.0, zorder=5)
handles += [Line2D([], [], marker='o', ls='', mfc='white', mec='k', ms=8, label='Latin-square point: $f \\geq 0$'),
            Line2D([], [], marker='X', ls='', mfc='k', mec='white', ms=9, label='Latin-square point: $f < 0$')]

ax.set_xlim(x_edges[0], x_edges[-1])
ax.set_ylim(y_edges[0], y_edges[-1])
ax.set_xlabel(r'$\log_{10}(m_a\,/\,\mathrm{eV})$')
ax.set_ylabel(r'$\log_{10}(R_0\,/\,\mathrm{pc})$   (projected $R_{1/2}$; $r_0 = R_0/1.678$)')
ax.set_title('Isotropic Eddington inversion, DK22 exponential tracer '
             r'$\rho_\star \propto K_0(r/r_0)$, Segue 2 FDM halo' '\n'
             r'$M_{200} = 2.58\times10^6\,M_\odot$, $c_{200} = 13.27$, step-0 realised monopole, phases = %d'
             % amplitude_phases, fontsize=10)
ax.legend(handles=handles, loc='lower left', fontsize=8, framealpha=0.9)

secx = ax.secondary_xaxis('top', functions=(lambda v: v + 22, lambda v: v - 22))
secx.set_xlabel(r'$\log_{10}\,m_{22}$')

labels = ['< −0.5', '−0.5…−0.2', '−0.2…−0.1', '−0.1…−0.05', '−0.05…−0.01', '−0.01…0', 'consistent']
cb = fig.colorbar(pcm, ax=ax, spacing='uniform',
                  ticks=[(lo + hi) / 2 for lo, hi in zip(bounds[:-1], bounds[1:])])
cb.ax.set_yticklabels(labels)
cb.ax.minorticks_off()
cb.set_label(r'$\min_{\varepsilon} f\,/\,\max_{\varepsilon}|f|$   ($\varepsilon > 10^{-2}\psi_{\max}$)')

fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'eddington_scan_DK22.png'), dpi=200)
fig.savefig(os.path.join(out_dir, 'eddington_scan_DK22.pdf'))
print('saved to', out_dir)
