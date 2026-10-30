"""
Side_Plotter loads a run's star histories out of its checkpoint once, as
plain arrays, and computes the stellar side-panel quantities from them:
R_1/2(t) and the symmetrised anisotropy beta~(r) at any timestep.

The checkpoint holds everything as per-particle Python lists, and turning
those into arrays is by far the slowest part of the job - so it happens once
here, never per frame.
"""

import os
import sys
import pickle

import numpy as np

SIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simple_sim")
sys.path.append(SIM_DIR)
sys.path.append(os.path.join(SIM_DIR, ".."))     # jaxsp lives in Adding_stellar_masses

import jaxsp as jsp

import Checkpoint_manager


class Side_Plotter:

    def __init__(self, m22, checkpoint_dir):

        self.m22 = m22
        self.u = jsp.set_schroedinger_units(m22)
        self.to_Kpc = float(self.u.to_Kpc)
        self.to_kms = float(self.u.to_kms)
        self.to_Gyr = float(self.u.to_Gyr)

        state = self.get_star_data(checkpoint_dir)

        # A mid-run checkpoint stops at time_step, not no_time_steps, and the
        # histories hold time_step + 1 entries (step 0 included). dt itself
        # isn't saved, but rebound's clock is.
        self.time_step = int(state['time_step'])
        self.n_ramp_steps = int(state.get('n_ramp_steps', 0))
        self.dt_code = float(state['sim_time']) / self.time_step

        particles = state['particle_states']
        self.no_of_particles = len(particles)

        print(f"Converting {self.no_of_particles} star histories ({self.time_step + 1} steps) to arrays...", flush=True)
        self.pos = np.array([p['positions_xyz'] for p in particles], dtype=np.float64)         # (N, n_steps+1, 3)
        self.vel = np.array([np.asarray(p['velocities_cart']) for p in particles], dtype=np.float64)
        del state, particles

        self.r = np.linalg.norm(self.pos, axis=2)                                               # (N, n_steps+1)
        self.t_Gyr = np.arange(self.time_step + 1) * self.dt_code * self.to_Gyr

    @staticmethod
    def get_star_data(checkpoint_dir):
        """
        The run's final checkpoint, or its latest step checkpoint if it is
        still going - the same choice Checkpoint_manager makes on resume.
        """
        path = Checkpoint_manager.Checkpoint_manager(checkpoint_dir)._find_checkpoint_to_load()
        if path is None:
            raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")

        print(f"Loading star data from {path}", flush=True)
        with open(path, "rb") as f:
            return pickle.load(f)

    def Calculate_R_half(self):
        """
        Half-number radii at every timestep, in kpc:

          R_half_proj: projected (2D) R_1/2 - the observable one - averaged
                       over the three lines of sight x, y, z;
          r_half_3d  : 3D median radius.
        """
        R_proj = np.mean([
            np.median(np.hypot(self.pos[:, :, a], self.pos[:, :, b]), axis=0)
            for a, b in ((1, 2), (0, 2), (0, 1))
        ], axis=0)

        r_half_3d = np.median(self.r, axis=0)

        return R_proj * self.to_Kpc, r_half_3d * self.to_Kpc

    def beta_bin_edges(self, n_bins=None, sample_steps=50):
        """
        Fixed radial bins for beta~(r), equal-count on average over the run,
        so the beta panel's x positions don't jump between frames. Defaults
        to ~100 stars per bin.
        """
        if n_bins is None:
            n_bins = max(self.no_of_particles // 100, 2)

        steps = np.linspace(0, self.time_step, min(sample_steps, self.time_step + 1)).astype(int)
        return np.quantile(self.r[:, steps].ravel(), np.linspace(0.0, 1.0, n_bins + 1))

    def calculate_beta(self, time_step, r_edges, window=0, min_per_bin=20):
        """
        Symmetrised anisotropy beta~ = beta / (2 - beta), in [-1, 1], with

            beta = 1 - (sigma_theta^2 + sigma_phi^2) / (2 sigma_r^2)

        in each of the fixed bins r_edges. Velocities are pooled over
        time_step +/- window steps, which steadies a profile from a
        few hundred stars without blurring anything slower than that window.

        Returns (bin centres in kpc, beta~); beta~ is NaN where a bin holds
        fewer than min_per_bin samples.
        """
        lo = max(time_step - window, 0)
        hi = min(time_step + window, self.time_step) + 1

        x, y, z = (self.pos[:, lo:hi, k].ravel() for k in range(3))
        vx, vy, vz = (self.vel[:, lo:hi, k].ravel() for k in range(3))
        r = self.r[:, lo:hi].ravel()

        rho_xy = np.hypot(x, y)
        vr = (x * vx + y * vy + z * vz) / r
        vtheta = (z * (x * vx + y * vy) - rho_xy**2 * vz) / (r * rho_xy)
        vphi = (x * vy - y * vx) / rho_xy

        n_bins = r_edges.shape[0] - 1
        bin_index = np.digitize(r, r_edges) - 1

        beta_tilde = np.full(n_bins, np.nan)
        for i in range(n_bins):
            mask = bin_index == i
            if np.count_nonzero(mask) < min_per_bin:
                continue
            sigma_r2 = np.var(vr[mask])
            sigma_t2 = np.var(vtheta[mask]) + np.var(vphi[mask])
            beta = 1.0 - sigma_t2 / (2.0 * sigma_r2)
            beta_tilde[i] = beta / (2.0 - beta)

        bin_centres = np.sqrt(r_edges[:-1] * r_edges[1:]) * self.to_Kpc
        return bin_centres, beta_tilde
