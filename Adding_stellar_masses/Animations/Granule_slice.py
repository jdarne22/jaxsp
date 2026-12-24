"""
Granule_Slice rebuilds the exact wavefunction a simulation run evolved its
stars in, and evaluates two things from it at any timestep:

  - rho(r, t): the spherically averaged density, including the interference
    terms between eigenmodes that make it change in time;
  - rho(r, phi, t) on the z = 0 plane: the granules.

"Exact" matters: the amplitudes' random phases come from a single
jax.random.uniform(PRNGKey(42), shape=(n_k_modes,)) draw, so getting n_k_modes
wrong by even one mode would give a completely different realisation. All of
the setup therefore goes through the simulation's own SimInit / Rho_lm_Builder
methods, in the same order Sim_init.Run_initialisation runs them - only the
eigenmode spline library (21 GB at m22 = 5000, and needed only for particle
radii) is skipped.

Both outputs come from the same psi_lm(r, t) the simulation builds every step:

    psi(r, theta, phi, t) = sum_lm psi_lm(r, t) Y_lm(theta, phi)
    rho                   = total_mass * |psi|^2

    monopole: rho_00(r, t)  = total_mass / (4 pi) * sum_lm |psi_lm(r, t)|^2   (Parseval)
    z = 0   : rho(r, phi)   = total_mass * |sum_m c_m(r) e^{i m phi}|^2,
              c_m(r)        = sum_l psi_lm(r) Y_lm(pi/2, 0)
"""

import os
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

SIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simple_sim")
sys.path.append(SIM_DIR)
sys.path.append(os.path.join(SIM_DIR, ".."))     # jaxsp lives in Adding_stellar_masses

import jaxsp as jsp

import Sim_init
import Building_rho_lms
import Sharding_manager as SM
import Memory_speed_savers as MSS


class Granule_Slice:

    def __init__(self, gal_name, m22, no_radius_bins, L_out_frac, r_cut_kpc=None,
                 r_chunk_size=32, run_n_devices=2, compute_dtype=jnp.complex64,
                 frozen=False, sph_sym=False, n_ramp_steps=0, precomp_file=None):
        """
        Every argument has to match the run being animated - they are what
        Running_sims.py passed to StellarSimTDep.

        run_n_devices: how many GPUs the *simulation* ran on. Truncating_L
        rounds L_max_out down to a multiple of it, which changes how many modes
        survive the prune and so every random phase. The animator itself only
        ever uses one device.
        """
        self.m22 = m22
        self.u = jsp.set_schroedinger_units(m22)
        self.n_ramp_steps = int(n_ramp_steps)
        self.sph_sym = bool(sph_sym)

        # Single device regardless of what is visible: see run_n_devices.
        sharding = SM.ShardingManager(use_multi_gpu=False)

        # r_half / r_min / r_max_enclosing_frac are only used by the parts of
        # SimInit this class never calls.
        si = Sim_init.SimInit(m22, 0.0, 0.0, 0.0, no_radius_bins, gal_name, r_cut_kpc=r_cut_kpc,
                              precomp_file=precomp_file)
        si.u = self.u
        si.L_out_frac = L_out_frac
        si.sharding = sharding
        si.r_chunk_size = r_chunk_size

        self._load_wavefunction_data(si)
        si.Truncate_radial_grid()

        # Rho_lm_Builder draws the k-mode phases over the full library (see
        # Rho_lm_Builder._draw_amplitudes), so it needs the unpruned l list to
        # reproduce the run's realisation.
        si.l_full = np.asarray(si.l).copy()

        si.Truncating_L()
        if run_n_devices > 1 and si.L_max_out % run_n_devices != 0:
            si.L_max_out = (si.L_max_out // run_n_devices) * run_n_devices
            print(f"L_max_out rounded down to {si.L_max_out} to match the run's {run_n_devices} devices.")

        self._prune_radial_modes(si)
        si.lm_pairs = jnp.asarray(MSS.build_lm_pairs(si.l))

        rb = Building_rho_lms.Rho_lm_Builder(si, sharding, compute_dtype, r_chunk_size,
                                             ramp_time=0, frozen=frozen, sph_sym=sph_sym)
        self.rho_static = np.asarray(rb.initialise())
        rb.n_ramp_steps = self.n_ramp_steps

        self.si = si
        self.rb = rb
        self.L = int(si.L_max_out)

        self.to_rho_Msun_kpc3 = float(self.u.to_Msun) / float(self.u.to_Kpc) ** 3
        self.r_kpc = np.asarray(si.r) * float(self.u.to_Kpc)
        self.rho_static_Msun_kpc3 = self.rho_static * self.to_rho_Msun_kpc3

        # Y_lm(pi/2, phi) = Y_lm(pi/2, 0) e^{i m phi}, so the equatorial
        # harmonics are one (n_lm,) vector plus a Fourier sum over m.
        Y, _ = MSS.compute_Ylm_and_dtheta_jit(si.lm_pairs, jnp.array([jnp.pi / 2]),
                                              jnp.array([0.0]), n_max=self.L - 1)
        self.Y_eq = Y[:, 0].astype(compute_dtype)
        self.m_index = np.asarray(si.lm_pairs[:, 1]) + (self.L - 1)

        self._field_fn = None

    @staticmethod
    def _load_wavefunction_data(si):
        """Sim_init.Load_files, minus the eigenmode spline library."""
        data = np.load(si.r_j_r_fname)
        si.rmin = data['rmin'].item()
        si.rmax = data['rmax'].item()
        si.l = data['l']
        si.aj_2 = data['aj_2']
        si.total_mass = data['total_mass'].item()
        si.eigen_energies = jnp.asarray(data['E'], dtype=jnp.float64)
        si.r = jnp.logspace(jnp.log10(si.rmin), jnp.log10(si.rmax), si.no_radius_bins)
        si.R_j_r = data['R_j_r']

    @staticmethod
    def _prune_radial_modes(si):
        """Sim_init.Prune_radial_modes, minus the eigenmode spline library."""
        keep = np.flatnonzero(np.asarray(si.l) < si.L_max_out)
        si.l = np.asarray(si.l)[keep]
        si.aj_2 = np.asarray(si.aj_2)[keep]
        si.eigen_energies = si.eigen_energies[keep]
        si.R_j_r = np.ascontiguousarray(np.asarray(si.R_j_r)[:, keep])
        print(f"Radial modes kept (l < L_max_out = {si.L_max_out}): {keep.shape[0]}")

    def setup_slice(self, r_view_kpc, n_phi=256):
        """
        Fixes the z = 0 slice's extent and angular resolution. Only radii out
        to r_view_kpc are kept, but the monopole always uses the full grid.
        """
        self.n_view = int(np.searchsorted(self.r_kpc, r_view_kpc, side='right'))
        self.n_view = int(np.clip(self.n_view, 2, self.r_kpc.shape[0]))
        self.phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

        m = np.arange(-(self.L - 1), self.L)
        e_imphi = jnp.asarray(np.exp(1j * m[:, None] * self.phi[None, :]), dtype=self.Y_eq.dtype)

        groups = self.rb.l_groups
        m_index = jnp.asarray(self.m_index)
        n_m = 2 * self.L - 1
        n_view = self.n_view
        total_mass = float(self.si.total_mass)
        exact = jax.lax.Precision.HIGHEST

        # The big arrays are arguments, not closed over: a closed-over
        # jax.Array becomes a compile-time constant (see R_j_at_radii).
        @jax.jit
        def field(amplitudes, phase_c, R_j_r, Y_eq, e_imphi):
            psi_lm = MSS.psi_lm_at_rows(amplitudes, phase_c, R_j_r, groups)        # (n_r, n_lm)
            rho_mono = total_mass / (4.0 * jnp.pi) * jnp.sum(jnp.abs(psi_lm) ** 2, axis=1)

            c_m = jax.ops.segment_sum((psi_lm[:n_view] * Y_eq).T, m_index, num_segments=n_m).T
            psi_eq = jnp.matmul(c_m, e_imphi, precision=exact)                       # (n_view, n_phi)
            return rho_mono, total_mass * jnp.abs(psi_eq) ** 2

        self._e_imphi = e_imphi
        self._field_fn = field

    def ramp_frac(self, time_step):
        """Rho_lm_Builder.ramp_frac_for_step, with no ramp meaning 1."""
        if self.n_ramp_steps <= 0:
            return 1.0
        return min((time_step + 1) / self.n_ramp_steps, 1.0)

    def frame(self, time_step, dt_code):
        """
        rho(r) on the full radial grid and rho(r, phi) on the z = 0 plane out
        to r_view, both in Msun / kpc^3, at this timestep.
        """
        if self._field_fn is None:
            raise RuntimeError("Call setup_slice() before frame().")

        self.si.dt = dt_code
        phase = self.rb.phase_for_step(time_step).astype(self.rb.compute_dtype)
        rho_mono, rho_eq = self._field_fn(self.rb.amplitudes, phase, self.rb.R_j_r_fixed,
                                          self.Y_eq, self._e_imphi)
        rho_mono = np.asarray(rho_mono, dtype=np.float64)
        rho_eq = np.asarray(rho_eq, dtype=np.float64)

        if self.sph_sym:
            rho_eq = np.repeat(rho_mono[:self.n_view, None], self.phi.shape[0], axis=1)

        # Same blend as build_rho_lms_for_timestep. The static density is
        # isotropic, so it adds the same amount at every phi.
        f = self.ramp_frac(time_step)
        if f < 1.0:
            rho_mono = f * rho_mono + (1.0 - f) * self.rho_static
            rho_eq = f * rho_eq + (1.0 - f) * self.rho_static[:self.n_view, None]

        return rho_mono * self.to_rho_Msun_kpc3, rho_eq * self.to_rho_Msun_kpc3

    def sim_monopole(self, time_step, dt_code):
        """
        The simulation's own rho_00(r) at this step, via the full
        build_rho_lms_for_timestep + s2fft round trip, in Msun / kpc^3.
        Slow - only for checking frame() against.
        """
        self.si.dt = dt_code
        rho_lms = self.rb.build_rho_lms_for_timestep(time_step, ramp_frac=self.ramp_frac(time_step))
        rho_00 = np.asarray(rho_lms[:, 0, self.L - 1]).real / np.sqrt(4.0 * np.pi)
        return rho_00 * self.to_rho_Msun_kpc3
