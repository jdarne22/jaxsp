"""
Animates a finished (or in-progress) simulation run.

Two passes, so the expensive one only ever runs once:

    python Master_animation.py compute   # GPU for large m22: rebuilds the
                                         # wavefunction, writes frames_<run>.npz
    python Master_animation.py render    # CPU: npz -> gif
    python Master_animation.py all       # both

Layout: the stars in 3D in the middle; rho(r) and beta~(r) on the left; the
z = 0 granule slice and R_1/2(t) on the right.

Edit RUN below to match the Running_sims.py settings of the run to animate.
"""

import os

import sys

import numpy as np

ANIM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Animations")


# ---------------------------------------------------------------------------
# The run to animate. Everything above the blank line has to match what
# Running_sims.py used - it decides which wavefunction realisation is rebuilt.
# ---------------------------------------------------------------------------
RUN = dict(
    gal_name="SegII",
    m22=1000,
    no_radius_bins=1000,
    L_out_frac=0.5,
    r_cut_kpc=None,
    r_chunk_size=32,
    run_n_devices=2,          # GPUs the simulation ran on
    frozen=False,
    sph_sym=False,

    checkpoint_dir="/gpfs/home/jd925/Adding_stellar_masses/Checkpoints/SegII/checkpoints_m22_1000_r0_0.001_Lout_0.5_dt_2",
    precomp_file='m22_1000_rbins_1000',  # suffix of precomputed_wf/<gal_name>/ files

    # Render-only option (does not affect the compute pass or frames_*.npz).
    # True: rho(r) in the top-left panel is measured about the wandering
    # density peak (the red dot) instead of r = 0. See Animator.render.
    centered=True,
)

if RUN['gal_name'] == "SegII":
    os.environ['GS2_OBJECT'] = 'Seg2'

sys.path.append('/gpfs/home/jd925/GravSphere2')
from gravsphere2 import *

from dynesty import DynamicNestedSampler


FRAMES = dict(
    n_frames=2500,             # capped at the number of saved steps
    beta_window=5,            # beta~ pools velocities over +/- this many steps
    r_view_kpc= None,          # extent of the 3D box; None = 95th pct of star radii
    slice_r_view_kpc=None,    # extent of the granule slice; None = r_view_kpc
    n_phi=256,                # azimuthal resolution of the granule slice
    slab_frac=0.05,           # stars with |z| < slab_frac * r_view are drawn on the slice
)

RENDER = dict(
    fps=30,
    dpi=150,
    spin_degrees=180,         # total camera rotation of the 3D panel over the movie
)


def run_tag(run):
    mode = ('frozen_' if run['frozen'] else '') + ('sphsym_' if run['sph_sym'] else '')
    # Runs that differ only by halo profile share everything else, so tag the
    # M200/c200 from the precomp file to keep their frames and movies apart.
    precomp = run.get('precomp_file') or ''
    profile = f"_M200_{precomp.split('M200_')[-1]}" if 'M200_' in precomp else ''
    return f"{run['gal_name']}_{mode}m22_{run['m22']:g}{profile}"


class Animator:

    def __init__(self, run=RUN, frames=FRAMES, render=RENDER, out_dir=ANIM_DIR):
        self.run = run
        self.frames = frames
        self.render_opts = render
        self.frames_path = os.path.join(out_dir, f"frames_{run_tag(run)}.npz")
        self.movie_stem = os.path.join(out_dir, f"anim_{run_tag(run)}" + ("_centered" if run.get('centered') else ""))

    # ------------------------------------------------------------------
    # Pass 1: compute every frame's data
    # ------------------------------------------------------------------
    def compute_frames(self):
        from time import time
        import Side_plots
        import Granule_slice

        run, opts = self.run, self.frames

        stars = Side_plots.Side_Plotter(run['m22'], run['checkpoint_dir'])
        to_Kpc = stars.to_Kpc

        n_frames = min(opts['n_frames'], stars.time_step + 1)
        steps = np.unique(np.linspace(0, stars.time_step, n_frames).round().astype(int))

        r_view_kpc = opts['r_view_kpc']
        if r_view_kpc is None:
            r_view_kpc = float(np.percentile(stars.r[:, steps], 95)) * to_Kpc
        slice_r_view_kpc = opts.get('slice_r_view_kpc') or r_view_kpc
        print(f"{steps.shape[0]} frames, view radius {r_view_kpc:.3g} kpc, slice radius {slice_r_view_kpc:.3g} kpc", flush=True)

        field = Granule_slice.Granule_Slice(
            run['gal_name'], run['m22'], run['no_radius_bins'], run['L_out_frac'],
            r_cut_kpc=run['r_cut_kpc'], r_chunk_size=run['r_chunk_size'],
            run_n_devices=run['run_n_devices'], frozen=run['frozen'], sph_sym=run['sph_sym'],
            n_ramp_steps=stars.n_ramp_steps, precomp_file=run['precomp_file'])
        field.setup_slice(slice_r_view_kpc, n_phi=opts['n_phi'])

        R_half_proj, r_half_3d = stars.Calculate_R_half()
        r_edges = stars.beta_bin_edges()

        rho_r = np.empty((steps.shape[0], field.r_kpc.shape[0]))
        rho_eq = np.empty((steps.shape[0], field.n_view, field.phi.shape[0]), dtype=np.float32)
        beta = np.empty((steps.shape[0], r_edges.shape[0] - 1))

        t0 = time()
        for i, step in enumerate(steps):
            rho_r[i], rho_eq[i] = field.frame(int(step), stars.dt_code)
            beta_r, beta[i] = stars.calculate_beta(int(step), r_edges, window=opts['beta_window'])
            if i % 50 == 0 or i == steps.shape[0] - 1:
                print(f"  frame {i + 1}/{steps.shape[0]} (step {step}), {time() - t0:.1f} s", flush=True)

        np.savez_compressed(
            self.frames_path,
            gal_name=run['gal_name'], m22=run['m22'],
            steps=steps,
            t_Gyr=stars.t_Gyr,                                   # every step, for the R_1/2 curve
            R_half_proj=R_half_proj, r_half_3d=r_half_3d,        # every step
            pos=(stars.pos[:, steps] * to_Kpc).astype(np.float32),   # (N, n_frames, 3)
            r_kpc=field.r_kpc, rho_r=rho_r, rho_static=field.rho_static_Msun_kpc3,
            r_view_kpc=r_view_kpc, slice_r_view_kpc=slice_r_view_kpc, phi=field.phi, rho_eq=rho_eq,
            beta_r=beta_r, beta=beta,
        )
        print(f"Frames saved: {self.frames_path}", flush=True)

    # ------------------------------------------------------------------
    # Pass 2: draw them
    # ------------------------------------------------------------------
    def render(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import animation
        from matplotlib.colors import LogNorm
        from matplotlib.patches import Circle

        F = dict(np.load(self.frames_path))
        opts = self.render_opts

        steps = F['steps']
        n_frames = steps.shape[0]
        t_all = F['t_Gyr']
        pos = F['pos']
        r_view = float(F['r_view_kpc'])
        slice_view = float(F.get('slice_r_view_kpc', r_view))    # older npz files have no separate slice radius
        r_kpc = F['r_kpc']

        kpc_to_pc = 1e3
        r_view_pc = r_view * kpc_to_pc

        plt.style.use("dark_background")
        fig = plt.figure(figsize=(16, 9))
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.25, 1.25, 1],
                              left=0.05, right=0.92, bottom=0.08, top=0.9, wspace=0.3, hspace=0.32)
        ax_rho = fig.add_subplot(gs[0, 0])
        ax_beta = fig.add_subplot(gs[1, 0])
        ax_3d = fig.add_subplot(gs[:, 1:3], projection="3d")
        ax_gran = fig.add_subplot(gs[0, 3])
        ax_rh = fig.add_subplot(gs[1, 3])

        fig.suptitle(f"{F['gal_name']}  -  m$_{{22}}$ = {float(F['m22']):g}", fontsize=16)
        time_text = fig.text(0.5, 0.93, "", ha="center", fontsize=13)

        # ---- 3D stars, coloured by starting radius so the mixing shows ----
        r0 = np.linalg.norm(pos[:, 0], axis=1)
        star_colours = plt.cm.plasma(LogNorm(np.percentile(r0, 2), np.percentile(r0, 98), clip=True)(r0))
        scat = ax_3d.scatter(*pos[:, 0].T * kpc_to_pc, s=3, c=star_colours, alpha=0.85, depthshade=False)
        ax_3d.set_xlim(-r_view_pc, r_view_pc); ax_3d.set_ylim(-r_view_pc, r_view_pc); ax_3d.set_zlim(-r_view_pc, r_view_pc)
        ax_3d.set_box_aspect((1, 1, 1))
        for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
            axis.set_pane_color((0, 0, 0, 0))
            axis.line.set_color((1, 1, 1, 0.25))
        ax_3d.grid(False)
        ax_3d.set_xlabel("x [pc]"); ax_3d.set_ylabel("y [pc]"); ax_3d.set_zlabel("z [pc]")


        # ---- rho(r) of the dark matter ----
        in_view = (r_kpc > 0) & (r_kpc <= r_kpc[-1])
        rho_all = F['rho_r'][:, in_view]
        ax_rho.loglog(r_kpc * kpc_to_pc, F['rho_static'] / kpc_to_pc**3, color="white", alpha=0.35, ls="--", lw=1, label="time-averaged")
        rho_line, = ax_rho.loglog(r_kpc * kpc_to_pc, F['rho_r'][0] / kpc_to_pc**3, color="#4cc9f0", lw=1.6, label=r"$\rho(r, t)$")
        ax_rho.set_ylim(np.nanmin(rho_all[rho_all > 0]) * 0.5 / kpc_to_pc**3, np.nanmax(rho_all) * 2 / kpc_to_pc**3)
        ax_rho.set_xlim(r_kpc[0] * kpc_to_pc, r_kpc[-1] * kpc_to_pc)
        rh_marker_rho = ax_rho.axvline(F['R_half_proj'][0] * kpc_to_pc, color="#f72585", lw=1, alpha=0.7, label=r"$R_{1/2}$ (projected)")
        ax_rho.set_xlabel("r [pc]"); ax_rho.set_ylabel(r"$\rho_{\rm DM}$ [M$_\odot$ pc$^{-3}$]")
        ax_rho.set_title("Dark matter density")
        ax_rho.legend(fontsize=8, frameon=False, loc="lower left")

        # ---- beta~(r) ----
        beta_r = F['beta_r']
        ax_beta.axhline(0, color="white", lw=0.8, alpha=0.4, linestyle="--")
        ax_beta.semilogx(beta_r * kpc_to_pc, F['beta'][0], color="white", alpha=0.25, lw=1, label="t = 0")
        beta_line, = ax_beta.semilogx(beta_r * kpc_to_pc, F['beta'][0], "o-", color="#80ffdb", ms=3, lw=1.4)
        ax_beta.set_ylim(-1.05, 1.05)
        ax_beta.set_xlim(beta_r[0] / 1.3 * kpc_to_pc, beta_r[-1] * 1.3 * kpc_to_pc)
        ax_beta.set_xlabel("r [pc]"); ax_beta.set_ylabel(r"$\tilde\beta = \beta / (2 - \beta)$")
        ax_beta.set_title("Stellar anisotropy")

        if RUN['gal_name'] == "SegII":
            diro = '/gpfs/home/jd925/GravSphere2/Output/Segue2/'

        resu = DynamicNestedSampler.restore(str(diro + 'Sampler Chains/seg2_chk')).results

        s1flat = resu.samples_equal()      # equal-weight posterior samples, shape (Nsamp, ndims)

        def band(samples_2d, levels=(0.0275, 0.16, 0.5, 0.84, 0.975)):
            """95%, 68% and median envelopes of an (Nsamp, Nr) array of profiles."""
            return np.nanpercentile(samples_2d, 100*np.array(levels), axis=0)

        upacs = np.zeros((len(s1flat), len(beta_r)))
        for k in range(len(s1flat)):
            theta = np.copy(s1flat[k])
            theta[0] = 2.0*theta[0]/(1 + theta[0])       # symmetrised -> ordinary beta
            theta[1] = 2.0*theta[1]/(1 + theta[1])
            for i in logthis:
                theta[i] = 10.0**theta[i]
            be = beta(beta_r, theta[:4])
            upacs[k, :] = be / (2 - be)

        b = band(upacs)
        ax_beta.fill_between(beta_r * kpc_to_pc, b[0], b[4], color='white', alpha=0.1, zorder=-1)
        ax_beta.fill_between(beta_r * kpc_to_pc, b[1], b[3], color='white', alpha=0.25, label='Posterior', zorder=-1)
        ax_beta.plot(beta_r * kpc_to_pc, b[2], color='white', lw=2.0)
        ax_beta.legend(fontsize=8, frameon=False, loc="lower left")



        # ---- z = 0 granule slice, drawn straight from its polar grid ----
        phi = np.append(F['phi'], 2 * np.pi)                     # close the circle
        r_slice = r_kpc[:F['rho_eq'].shape[1]]
        X = r_slice[:, None] * np.cos(phi)[None, :]
        Y = r_slice[:, None] * np.sin(phi)[None, :]
        # Msun / pc^3 before the norm is built, so the norm and the mesh share units
        rho_eq = np.concatenate([F['rho_eq'], F['rho_eq'][:, :, :1]], axis=2) / kpc_to_pc**3
        positive = rho_eq[rho_eq > 0]
        gran_norm = LogNorm(np.percentile(positive, 1), np.percentile(positive, 99.9), clip=True)
        mesh = ax_gran.pcolormesh(X * kpc_to_pc, Y * kpc_to_pc, rho_eq[0], norm=gran_norm, cmap="inferno", shading="gouraud", rasterized=True)
        slab = FRAMES['slab_frac'] * r_view
        in_slab = np.abs(pos[:, 0, 2]) < slab
        slab_scat = ax_gran.scatter(pos[in_slab, 0, 0] * kpc_to_pc, pos[in_slab, 0, 1] * kpc_to_pc, s=2, c="#4cc9f0", alpha=0.8, lw=0)
        # densest point of the slice each frame, to track the soliton wandering
        peak = rho_eq.reshape(n_frames, -1).argmax(axis=1)
        peak_x, peak_y = X.ravel()[peak] * kpc_to_pc, Y.ravel()[peak] * kpc_to_pc
        print("Slice density peak offset from centre [pc]: "
              f"median {np.median(np.hypot(peak_x, peak_y)):.3g}, max {np.hypot(peak_x, peak_y).max():.3g}", flush=True)
        peak_dot, = ax_gran.plot([peak_x[0]], [peak_y[0]], "o", color="red", ms=4, mec="white", mew=0.5, label=r"max $\rho$")
        # running mean distance of the peak from r = 0 so far, drawn as a circle
        peak_r = np.hypot(peak_x, peak_y)
        peak_rmean = np.cumsum(peak_r) / np.arange(1, peak_r.size + 1)  # running mean up to frame i
        peak_rmax = np.maximum.accumulate(peak_r)  # still needed for the centred-profile extent
        excursion = Circle((0, 0), peak_rmean[0], fill=False, ec="white", ls=":", lw=1.2, label="mean RW radius = {}".format(f"{peak_rmean[0]:.3g} pc"))
        ax_gran.add_patch(excursion)
        ax_gran.legend(fontsize=7, frameon=False, loc="upper right")

        # ---- optionally re-centre rho(r) on the density peak ----
        # The stored rho(r) is the 3D shell average about the origin. Re-doing
        # that about an offset point would mean re-evaluating psi on 3D shells,
        # so instead the centred profile is the ring average, in the z = 0
        # slice, about the slice's peak: bilinear interpolation of the polar
        # grid onto rings of radius r' around (peak_x, peak_y). It only reaches
        # out to where every frame's ring still lies inside the slice.
        if self.run.get('centered'):
            from scipy.ndimage import map_coordinates
            r_slice_pc = r_slice * kpc_to_pc
            r_c_max = r_slice_pc[-1] - peak_rmax[-1]
            if r_c_max <= r_slice_pc[0]:
                raise ValueError("Peak wanders past the slice edge; increase slice_r_view_kpc to centre the profile.")
            r_c = np.logspace(np.log10(r_slice_pc[0]), np.log10(r_c_max), 200)
            ang = np.linspace(0, 2 * np.pi, 128, endpoint=False)
            dphi = phi[1] - phi[0]
            rho_c = np.empty((n_frames, r_c.shape[0]))
            for i in range(n_frames):
                px = peak_x[i] + r_c[:, None] * np.cos(ang)[None, :]
                py = peak_y[i] + r_c[:, None] * np.sin(ang)[None, :]
                ir = np.interp(np.hypot(px, py), r_slice_pc, np.arange(r_slice_pc.shape[0]))
                ip = np.mod(np.arctan2(py, px), 2 * np.pi) / dphi
                rho_c[i] = map_coordinates(rho_eq[i], [ir, ip], order=1, mode="nearest").mean(axis=1)
            rho_line.set_data(r_c, rho_c[0])
            ax_rho.set_ylim(np.nanmin(rho_c[rho_c > 0]) * 0.5, np.nanmax(rho_c) * 2)
            ax_rho.set_xlabel(r"$r'$ from density peak [pc]")
            ax_rho.set_title("Dark matter density (peak-centred, z = 0 ring avg.)", fontsize=10)
            rho_frames = rho_c
        else:
            rho_frames = F['rho_r'] / kpc_to_pc**3
        ax_gran.set_xlim(-slice_view * kpc_to_pc, slice_view * kpc_to_pc)
        ax_gran.set_ylim(-slice_view * kpc_to_pc, slice_view * kpc_to_pc)
        ax_gran.set_aspect("equal")
        ax_gran.set_xlabel("x [pc]"); ax_gran.set_ylabel("y [pc]")
        ax_gran.set_title("Granules, z = 0 slice")
        # inset so the bar hugs the equal-aspect axes rather than the full grid slot
        cax = ax_gran.inset_axes([1.04, 0.0, 0.05, 1.0])
        cbar = fig.colorbar(mesh, cax=cax)
        cbar.set_label(r"$\rho$ [M$_\odot$ pc$^{-3}$]", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

        # ---- R_1/2(t), drawn up to the current time ----
        R_proj, r_3d = F['R_half_proj'], F['r_half_3d']
        ax_rh.set_xlim(0, t_all[-1])
        lo, hi = min(R_proj.min(), r_3d.min()), max(R_proj.max(), r_3d.max())
        ax_rh.set_ylim((lo - 0.1 * (hi - lo)) * kpc_to_pc, (hi + 0.1 * (hi - lo)) * kpc_to_pc)
        rh_line, = ax_rh.plot([], [], color="#f72585", lw=1.6, label=r"$R_{1/2}$ (projected)")
        r3_line, = ax_rh.plot([], [], color="#f72585", lw=1, ls="--", alpha=0.6, label=r"$r_{1/2}$ (3D)")
        rh_dot, = ax_rh.plot([], [], "o", color="#f72585", ms=5)

        if RUN['gal_name'] == "SegII":
            ax_rh.axhspan(46-3, 46+3, 0, t_all[-1], color="white", alpha=0.15, label="GravSphere $r_{1/2}$ (3D)")
        ax_rh.set_xlabel("t [Gyr]"); ax_rh.set_ylabel("[pc]")
        ax_rh.set_title("Half-light radius")
        ax_rh.legend(fontsize=8, frameon=False, loc="best")

        def update(i):
            step = steps[i]
            x, y, z = pos[:, i].T

            scat._offsets3d = (x * kpc_to_pc, y * kpc_to_pc, z * kpc_to_pc)
            ax_3d.view_init(elev=20, azim=-60 + opts['spin_degrees'] * i / max(n_frames - 1, 1))

            rho_line.set_ydata(rho_frames[i])
            rh_marker_rho.set_xdata([R_proj[step] * kpc_to_pc] * 2)
            beta_line.set_ydata(F['beta'][i])

            mesh.set_array(rho_eq[i])
            in_slab = np.abs(z) < slab
            slab_scat.set_offsets(np.column_stack([x[in_slab] * kpc_to_pc, y[in_slab] * kpc_to_pc]))
            peak_dot.set_data([peak_x[i]], [peak_y[i]])
            excursion.set_radius(peak_rmean[i])

            rh_line.set_data(t_all[:step + 1], R_proj[:step + 1] * kpc_to_pc)
            r3_line.set_data(t_all[:step + 1], r_3d[:step + 1] * kpc_to_pc)
            rh_dot.set_data([t_all[step]], [R_proj[step] * kpc_to_pc])

            time_text.set_text(f"t = {t_all[step]:.3f} Gyr")
            return scat, rho_line, beta_line, mesh, slab_scat, peak_dot, excursion, rh_line, r3_line, rh_dot, time_text

        anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)

        out = self.movie_stem + ".gif"
        writer = animation.PillowWriter(fps=opts['fps'])

        def progress(i, n):
            if i % 50 == 0 or i == n - 1:
                print(f"  rendered {i + 1}/{n}", flush=True)

        anim.save(out, writer=writer, dpi=opts['dpi'], progress_callback=progress)
        plt.close(fig)
        print(f"Animation saved: {out}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    animator = Animator()
    if mode in ("compute", "all"):
        animator.compute_frames()
    if mode in ("render", "all"):
        animator.render()
