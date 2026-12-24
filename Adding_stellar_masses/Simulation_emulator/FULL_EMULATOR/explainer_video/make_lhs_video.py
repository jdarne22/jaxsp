"""Explainer video: how the 8-D maximin Latin hypercube in Latin_square_priors.ipynb works.

Usage:  python make_lhs_video.py            -> renders latin_hypercube_explainer.mp4
        python make_lhs_video.py --preview  -> saves one still per scene to preview/
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Circle
import imageio_ffmpeg
from scipy.stats import qmc
from scipy.spatial.distance import pdist

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN_FILE = os.path.join(HERE, "..", "latin_hyper_cube.txt")
FPS = 24

BG, INK, MUTED = "#fbfaf7", "#1d2433", "#6b7280"
BLUE, RED, TEAL, GOLD, GRID, BAND = "#2f6fde", "#e4572e", "#17a398", "#f2a541", "#d9d6cf", "#efece5"

plt.rcParams.update({
    "font.size": 14, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": "white",
})

# Notebook settings
NAMES_TEX = [r"$\log m_a$", r"$R_0$", r"$\log M_{200}$", r"$c_{200}$",
             r"$\log r_c$", r"$n$", r"$\log r_t$", r"$\delta$"]
LOWER = np.array([np.log10(250), 1, 5, 1, -3, 0, -0.5, 3])
UPPER = np.array([np.log10(10000), 40, 8, 40, -1, 1, 0.7, 6])
LOGCOLS = [0, 2, 4, 6]


# ---------------------------------------------------------------- helpers
def seg(p, a, b):
    return float(np.clip((p - a) / (b - a), 0, 1))


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def T(fig, x, y, s, size=18, alpha=1.0, color=INK, **kw):
    return fig.text(x, y, s, fontsize=size, alpha=float(np.clip(alpha, 0, 1)), color=color, **kw)


def header(fig, num, title, p):
    a = ease(seg(p, 0, 0.05))
    T(fig, 0.04, 0.935, num, size=14, color=BLUE, alpha=a, weight="bold")
    T(fig, 0.04, 0.88, title, size=26, weight="bold", alpha=a)


def caption(fig, items, p):
    cur = None
    for s, t in items:
        if p >= s:
            cur = (s, t)
    fig.add_artist(Rectangle((0, 0), 1, 0.095, transform=fig.transFigure, color=BAND, zorder=-5))
    if cur:
        a = ease(seg(p, cur[0], cur[0] + 0.04))
        T(fig, 0.5, 0.047, cur[1], size=17, ha="center", va="center", alpha=a)


def unit_ax(fig, rect, nbins=None, title=None):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if nbins:
        for k in range(1, nbins):
            ax.axvline(k / nbins, color=GRID, lw=1, zorder=0)
            ax.axhline(k / nbins, color=GRID, lw=1, zorder=0)
    if title:
        ax.set_title(title, fontsize=15, color=INK)
    return ax


def lhs_from_bins(bins, jit):
    return (np.asarray(bins) + np.asarray(jit)) / len(bins)


def maximin_run(n, d, n_iter=50_000, p=50, rng=None, snap_its=None):
    """Same algorithm as the notebook's maximin_lhs (one restart), optionally recording snapshots
    at the iterations in snap_its."""
    snap_its = set() if snap_its is None else set(int(s) for s in snap_its)
    rng = np.random.default_rng(rng)
    X = qmc.LatinHypercube(d=d, rng=rng).random(n)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    Temp = 0.05
    cool = (1e-4 / Temp) ** (1 / n_iter)
    snaps = []
    for it in range(n_iter):
        if it % 1000 == 0:
            dref = D.min()
            F = (D / dref) ** (-p)
            S = F.sum() / 2
        if it in snap_its:
            snaps.append((it, X.copy(), D.min(), Temp))
        if rng.random() < 0.5:
            i = np.unravel_index(np.argmax(F), F.shape)[rng.integers(2)]
        else:
            i = rng.integers(n)
        j = rng.integers(n - 1)
        j += j >= i
        k = rng.integers(d)
        Xi, Xj = X[i].copy(), X[j].copy()
        Xi[k], Xj[k] = Xj[k], Xi[k]
        Di = np.sqrt(((X - Xi) ** 2).sum(1))
        Dj = np.sqrt(((X - Xj) ** 2).sum(1))
        Di[i] = Dj[j] = np.inf
        Di[j] = Dj[i] = D[i, j]
        Fi, Fj = (Di / dref) ** (-p), (Dj / dref) ** (-p)
        delta = (Fi.sum() - F[i].sum()) + (Fj.sum() - F[j].sum()) - (Fi[j] - F[i, j])
        if delta < 0 or rng.random() < np.exp(-delta / (S * Temp)):
            X[i], X[j] = Xi, Xj
            D[i], D[:, i], D[j], D[:, j] = Di, Di, Dj, Dj
            F[i], F[:, i], F[j], F[:, j] = Fi, Fi, Fj, Fj
            S = F.sum() / 2
        Temp *= cool
    if snap_its:
        snaps.append((n_iter, X.copy(), D.min(), Temp))
    return X, snaps


def closest_pair(X):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    i, j = np.unravel_index(np.argmin(D), D.shape)
    return i, j, D[i, j]


# ---------------------------------------------------------------- precomputed data
print("[precompute] demo designs ...", flush=True)
DEMO_N, DEMO_ITERS = 15, 15_000
# log-spaced snapshots: the big improvements happen in the first few hundred steps
_SNAP_ITS = np.unique(np.round(np.geomspace(1, DEMO_ITERS - 1, 520)).astype(int)) - 1
_, LIVE_SNAPS = maximin_run(DEMO_N, 2, n_iter=DEMO_ITERS, rng=7, snap_its=_SNAP_ITS)
RESTART_DMIN = []
for r in range(5):
    Xr, _ = maximin_run(DEMO_N, 2, n_iter=DEMO_ITERS, rng=100 + r)
    RESTART_DMIN.append(pdist(Xr).min())
GOOD8, _ = maximin_run(8, 2, n_iter=8000, rng=3)

design = np.loadtxt(DESIGN_FILE, skiprows=1)[:, :8]     # columns 9-10 are the random seeds
N_FILE = len(design)
design_t = design.copy()
design_t[:, LOGCOLS] = np.log10(design[:, LOGCOLS])
UNIT = (design_t - LOWER) / (UPPER - LOWER)
FILE_IS_LHS = all(np.array_equal(np.sort(np.floor(UNIT[:, c] * N_FILE)), np.arange(N_FILE)) for c in range(8))
print(f"[precompute] file rows = {N_FILE}, is LHS = {FILE_IS_LHS}, "
      f"min pair dist = {pdist(UNIT).min():.3f}", flush=True)


# ---------------------------------------------------------------- scenes
def s_title(fig, p, f):
    rng = np.random.default_rng(1)
    pts = lhs_from_bins(rng.permutation(12), rng.random(12)), lhs_from_bins(rng.permutation(12), rng.random(12))
    ax = fig.add_axes([0.0, 0.0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.scatter(pts[0], pts[1], s=900, color=BLUE, alpha=0.06 * ease(seg(p, 0, 0.3)))
    T(fig, 0.5, 0.60, "Building an 8-D Latin hypercube", size=42, weight="bold", ha="center",
      alpha=ease(seg(p, 0, 0.15)))
    T(fig, 0.5, 0.50, "a worked-example tour of Latin_square_priors.ipynb", size=21, ha="center",
      color=MUTED, alpha=ease(seg(p, 0.12, 0.3)))
    T(fig, 0.5, 0.41, "choosing 300 simulation settings for the SegueII emulator", size=19, ha="center",
      color=BLUE, alpha=ease(seg(p, 0.25, 0.45)))


def s_params(fig, p, f):
    header(fig, "1 · THE PROBLEM", "Eight parameters, one prior box", p)
    rows = [
        (r"$m_a$", r"$250$ – $10^{4}$  ($\times10^{-22}$ eV)", "log$_{10}$", r"$[2.40,\ 4]$"),
        (r"$R_0$", "1 – 40 pc", "linear", ""),
        (r"$M_{200}$", r"$10^{5}$ – $10^{8}$", "log$_{10}$", r"$[5,\ 8]$"),
        (r"$c_{200}$", "1 – 40", "linear", ""),
        (r"$r_c$", r"$10^{-3}$ – $10^{-1}$", "log$_{10}$", r"$[-3,\ -1]$"),
        (r"$n$", "0 – 1", "linear", ""),
        (r"$r_t$", r"$10^{-0.5}$ – $10^{0.7}$", "log$_{10}$", r"$[-0.5,\ 0.7]$"),
        (r"$\delta$", "3 – 6", "linear", ""),
    ]
    xs = [0.10, 0.25, 0.58, 0.75]
    for x, h in zip(xs, ["parameter", "prior range", "sampled in", "log range"]):
        T(fig, x, 0.77, h, size=15, color=MUTED, alpha=ease(seg(p, 0.03, 0.1)))
    for r, row in enumerate(rows):
        a = ease(seg(p, 0.06 + 0.05 * r, 0.12 + 0.05 * r))
        y = 0.70 - 0.068 * r
        col = BLUE if "log" in row[2] else INK
        T(fig, xs[0], y, row[0], size=22, alpha=a)
        T(fig, xs[1], y, row[1], size=19, alpha=a)
        T(fig, xs[2], y, row[2], size=19, alpha=a, color=col)
        T(fig, xs[3], y, row[3], size=19, alpha=a, color=col)
    caption(fig, [(0, "Every simulation is one point in this 8-dimensional box."),
                  (0.55, "Budget: N = 300 simulations. Where should the 300 points go?")], p)


def s_grid(fig, p, f):
    header(fig, "1 · THE PROBLEM", "Why not just use a grid?", p)
    lines = [("k = 2", "256"), ("k = 3", "6,561"), ("k = 5", "390,625"),
             ("k = 10", "100,000,000"), ("k = 256", r"$1.8\times10^{19}$")]
    T(fig, 0.06, 0.76, r"points per axis $k$  $\rightarrow$  grid size $k^8$", size=20, alpha=ease(seg(p, 0.03, 0.1)))
    for r, (a_, b_) in enumerate(lines):
        a = ease(seg(p, 0.08 + 0.06 * r, 0.13 + 0.06 * r))
        T(fig, 0.08, 0.68 - 0.065 * r, a_, size=20, alpha=a)
        T(fig, 0.36, 0.68 - 0.065 * r, b_, size=20, alpha=a, ha="right", color=RED if r == 4 else INK)
    a = ease(seg(p, 0.45, 0.52))
    T(fig, 0.06, 0.25, r"Budget: $k^8 = 300$   $\Rightarrow$   $k = 300^{1/8} \approx 2.04$",
      size=19, color=BLUE, alpha=a, weight="bold")
    a2 = ease(seg(p, 0.6, 0.68))
    if a2 > 0:
        ax = unit_ax(fig, [0.55, 0.16, 0.38, 0.62])
        ax.set_title(r"a $2^8 = 256$-run grid, viewed in any 2 parameters", fontsize=15)
        ax.set_xlabel("parameter A")
        ax.set_ylabel("parameter B")
        for x in (0.25, 0.75):
            for y in (0.25, 0.75):
                ax.scatter([x], [y], s=500, color=BLUE, alpha=a2, zorder=3)
                ax.text(x, y - 0.11, "64 runs stacked", ha="center", fontsize=13, alpha=a2, color=MUTED)
    caption(fig, [(0, "A grid is the obvious idea — but its size explodes in 8-D."),
                  (0.45, "With 300 runs a grid gets only ~2 values per parameter: 'low' and 'high'."),
                  (0.72, "Every parameter is probed at just 2 values — the emulator can't see any curvature.")], p)


def s_random(fig, p, f):
    header(fig, "1 · THE PROBLEM", "Why not just pick random points?", p)
    n = 10
    rng = np.random.default_rng(5)
    X = rng.random((n, 2))
    ax = unit_ax(fig, [0.06, 0.15, 0.40, 0.68], nbins=n)
    k = int(np.ceil(n * ease(seg(p, 0.05, 0.5))))
    shade = ease(seg(p, 0.6, 0.7))
    if shade > 0:
        bx = np.floor(X[:, 0] * n).astype(int)
        by = np.floor(X[:, 1] * n).astype(int)
        for b in range(n):
            cx, cy = np.sum(bx == b), np.sum(by == b)
            if cx == 0:
                ax.add_patch(Rectangle((b / n, 0), 1 / n, 1, color=RED, alpha=0.15 * shade, lw=0))
            if cy == 0:
                ax.add_patch(Rectangle((0, b / n), 1, 1 / n, color=RED, alpha=0.15 * shade, lw=0))
        ex, ey = np.sum(np.bincount(bx, minlength=n) == 0), np.sum(np.bincount(by, minlength=n) == 0)
        T(fig, 0.55, 0.62, f"empty x-bins: {ex} of {n}", size=22, color=RED, alpha=shade)
        T(fig, 0.55, 0.54, f"empty y-bins: {ey} of {n}", size=22, color=RED, alpha=shade)
        T(fig, 0.55, 0.40, "Expected for random sampling:", size=18, color=MUTED, alpha=shade)
        T(fig, 0.55, 0.33, r"$N\,(1-1/N)^N \approx 0.37\,N$  bins left empty", size=20, alpha=shade)
    ax.scatter(X[:k, 0], X[:k, 1], s=110, color=BLUE, zorder=3)
    for x, y in X[:k]:
        ax.plot([x, x], [-0.045, -0.01], color=BLUE, lw=2, clip_on=False)
        ax.plot([-0.045, -0.01], [y, y], color=BLUE, lw=2, clip_on=False)
    caption(fig, [(0, "Option 2: just draw N = 10 random points (ticks show their 1-D projections)."),
                  (0.6, "Clumps and holes: shaded columns / rows contain no point at all.")], p)


ROOK_PX = [3, 0, 4, 1, 2]
ROOK_PY = [1, 4, 0, 2, 3]
ROOK_UX = [0.42, 0.77, 0.15, 0.60, 0.33]
ROOK_UY = [0.55, 0.20, 0.81, 0.38, 0.66]


def s_rooks(fig, p, f):
    header(fig, "2 · THE LATIN HYPERCUBE", "Worked example: N = 5 points in 2-D", p)
    n = 5
    ax = unit_ax(fig, [0.05, 0.14, 0.42, 0.70], nbins=n if p > 0.02 else None)
    ax.set_xlabel("parameter x  (bins 0–4)")
    ax.set_ylabel("parameter y  (bins 0–4)")
    centres_x = (np.array(ROOK_PX) + 0.5) / n
    centres_y = (np.array(ROOK_PY) + 0.5) / n
    jx, jy = lhs_from_bins(ROOK_PX, ROOK_UX), lhs_from_bins(ROOK_PY, ROOK_UY)
    mv = ease(seg(p, 0.58, 0.72))
    xs = centres_x + mv * (jx - centres_x)
    ys = centres_y + mv * (jy - centres_y)
    placed = 0
    for i in range(n):
        a = ease(seg(p, 0.08 + 0.09 * i, 0.14 + 0.09 * i))
        if a <= 0:
            continue
        placed = i + 1
        ax.add_patch(Rectangle((ROOK_PX[i] / n, 0), 1 / n, 1, color=BLUE, alpha=0.07 * a, lw=0))
        ax.add_patch(Rectangle((0, ROOK_PY[i] / n), 1, 1 / n, color=BLUE, alpha=0.07 * a, lw=0))
        ax.scatter([xs[i]], [ys[i]], s=260 * a, color=BLUE, zorder=3)
        ax.text(xs[i] + 0.035, ys[i] + 0.03, str(i), fontsize=12, color=MUTED, alpha=a)
    hl = ease(seg(p, 0.78, 0.84))
    if hl > 0:
        ax.add_patch(Circle((xs[0], ys[0]), 0.06, fill=False, color=RED, lw=2.5, alpha=hl))
    # table
    cols = [0.56, 0.64, 0.73, 0.83, 0.92]
    heads = ["run", "x-bin", "y-bin", r"$u_x$", r"$u_y$"]
    ua = ease(seg(p, 0.6, 0.7))
    for c, h in zip(cols, heads):
        T(fig, c, 0.78, h, size=16, color=MUTED, ha="center", alpha=1 if c < 0.8 else ua)
    for i in range(placed):
        y = 0.71 - 0.06 * i
        col = RED if (hl > 0 and i == 0) else INK
        T(fig, cols[0], y, str(i), size=18, ha="center", color=col)
        T(fig, cols[1], y, str(ROOK_PX[i]), size=18, ha="center", color=col)
        T(fig, cols[2], y, str(ROOK_PY[i]), size=18, ha="center", color=col)
        T(fig, cols[3], y, f"{jx[i]:.3f}", size=18, ha="center", alpha=ua, color=col)
        T(fig, cols[4], y, f"{jy[i]:.3f}", size=18, ha="center", alpha=ua, color=col)
    if hl > 0:
        T(fig, 0.53, 0.30, r"run 0:  x-bin = 3,  $U$ = 0.42", size=19, alpha=hl, color=RED)
        T(fig, 0.53, 0.23, r"$u_x = (3 + 0.42)\,/\,5 = 0.684$", size=22, alpha=hl, color=RED)
    caption(fig, [(0, "Cut each axis into N = 5 equal bins (strata)."),
                  (0.08, "Shuffle the bins independently per axis: x-bins (3,0,4,1,2), y-bins (1,4,0,2,3)."),
                  (0.33, "Each point takes one row and one column — like rooks that can't attack each other."),
                  (0.58, "Then jitter inside the cell:  u = (bin + U) / N,  with U ~ Uniform(0, 1)."),
                  (0.86, "Result: every bin of every axis is used exactly once.")], p)


def s_eightd(fig, p, f):
    header(fig, "2 · THE LATIN HYPERCUBE", "Going to 8-D: just 8 independent shuffles", p)
    n = 5
    rng = np.random.default_rng(11)
    bins = np.stack([rng.permutation(n) for _ in range(8)], axis=1)
    jit = rng.random((n, 8))
    u = (bins + jit) / n
    xs = np.linspace(0.20, 0.92, 8)
    for c in range(8):
        a = ease(seg(p, 0.03 + 0.025 * c, 0.07 + 0.025 * c))
        T(fig, xs[c], 0.79, NAMES_TEX[c], size=17, ha="center", alpha=a)
        for r in range(n):
            T(fig, xs[c], 0.72 - 0.055 * r, str(bins[r, c]), size=19, ha="center", alpha=a)
    for r in range(n):
        T(fig, 0.06, 0.72 - 0.055 * r, f"run {r}", size=17, color=MUTED, alpha=ease(seg(p, 0.02, 0.06)))
    if 0.3 <= p < 0.62:
        c = min(int((p - 0.3) / 0.32 * 8), 7)
        fig.add_artist(Rectangle((xs[c] - 0.035, 0.475), 0.07, 0.355, transform=fig.transFigure,
                                 fill=False, color=BLUE, lw=2.5))
        T(fig, xs[c], 0.445, "{" + ",".join(map(str, sorted(bins[:, c]))) + "}", size=15, color=BLUE, ha="center")
    sa = ease(seg(p, 0.6, 0.7))
    if sa > 0:
        for c in range(8):
            row, colpos = divmod(c, 4)
            x0, y0 = 0.08 + 0.23 * colpos, 0.31 - 0.11 * row
            ax = fig.add_axes([x0, y0, 0.19, 0.045])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_xticks([])
            for k in range(1, n):
                ax.axvline(k / n, color=GRID, lw=1)
            ax.vlines(u[:, c], 0.1, 0.9, color=BLUE, lw=2.5, alpha=sa)
            ax.set_title(NAMES_TEX[c], fontsize=12, pad=2, alpha=sa)
            for s in ax.spines.values():
                s.set_alpha(sa)
    caption(fig, [(0, "Row = one simulation, column = one parameter, entry = which bin it lands in."),
                  (0.3, "Every column is a shuffle of {0,1,2,3,4}: each bin used exactly once."),
                  (0.6, "So every 1-D projection is perfectly evenly covered (one tick per bin)."),
                  (0.84, "In the notebook N = 300: each prior range is cut into 300 bins, 300 distinct values.")], p)


def s_goodbad(fig, p, f):
    header(fig, "3 · NOT ALL LATIN HYPERCUBES ARE EQUAL", "Passing the Latin test isn't enough", p)
    n = 8
    diag = (np.arange(n) + 0.5) / n
    a1 = ease(seg(p, 0.03, 0.15))
    a2 = ease(seg(p, 0.25, 0.37))
    ax = unit_ax(fig, [0.07, 0.17, 0.36, 0.60], nbins=n, title="the diagonal design")
    ax.scatter(diag, diag, s=140, color=RED, alpha=a1, zorder=3)
    T(fig, 0.25, 0.115 + 0.03, f"Latin ✓    d_min = {np.sqrt(2) / n:.3f}", size=17, ha="center", alpha=a1, color=RED)
    ax2 = unit_ax(fig, [0.57, 0.17, 0.36, 0.60], nbins=n, title="a maximin design")
    ax2.scatter(GOOD8[:, 0], GOOD8[:, 1], s=140, color=TEAL, alpha=a2, zorder=3)
    T(fig, 0.75, 0.115 + 0.03, f"Latin ✓    d_min = {pdist(GOOD8).min():.3f}", size=17, ha="center", alpha=a2, color=TEAL)
    caption(fig, [(0, "The diagonal is a valid Latin hypercube — and it ignores almost all of the box."),
                  (0.25, "We need a score for 'spread out', then search over Latin designs to improve it."),
                  (0.62, "Cell 3: scipy's 'random-cd' (discrepancy). Cell 4 (what gets saved): maximin.")], p)


def s_objective(fig, p, f):
    header(fig, "3 · NOT ALL LATIN HYPERCUBES ARE EQUAL", "The maximin score: the closest pair", p)
    n = 8
    X = np.stack([lhs_from_bins(np.random.default_rng(21).permutation(n), np.random.default_rng(22).random(n)),
                  lhs_from_bins(np.random.default_rng(23).permutation(n), np.random.default_rng(24).random(n))], 1)
    i, j, dmin = closest_pair(X)
    ax = unit_ax(fig, [0.06, 0.13, 0.42, 0.72], nbins=n)
    la = ease(seg(p, 0.05, 0.3))
    for a in range(n):
        for b in range(a + 1, n):
            ax.plot(X[[a, b], 0], X[[a, b], 1], color=MUTED, lw=0.6, alpha=0.35 * la, zorder=1)
    ra = ease(seg(p, 0.35, 0.45))
    ax.plot(X[[i, j], 0], X[[i, j], 1], color=RED, lw=3.5, alpha=ra, zorder=2)
    ca = ease(seg(p, 0.6, 0.8))
    for x, y in X:
        ax.add_patch(Circle((x, y), ca * dmin / 2, color=TEAL, alpha=0.25, lw=0))
    ax.scatter(X[:, 0], X[:, 1], s=110, color=BLUE, zorder=3)
    T(fig, 0.55, 0.70, f"{n * (n - 1) // 2} pairs  (N(N-1)/2)", size=20, alpha=la)
    T(fig, 0.55, 0.62, f"closest pair: runs {i} & {j}", size=20, color=RED, alpha=ra)
    T(fig, 0.55, 0.54, r"$d_{\min}$" + f" = {dmin:.3f}", size=24, color=RED, alpha=ra)
    T(fig, 0.55, 0.40, "disks of radius $d_{\\min}/2$ never overlap", size=16, color=TEAL, alpha=ca)
    T(fig, 0.55, 0.33, "maximin = make these disks as big as possible", size=16, color=TEAL, alpha=ca)
    caption(fig, [(0, "Distances are measured in the unit cube, so every parameter counts equally."),
                  (0.35, "The spread of a design = distance between its two closest simulations, d_min."),
                  (0.6, "Big d_min ⇒ no two simulations are near-duplicates anywhere in the box.")], p)


MM = "3b · THE MORRIS–MITCHELL CRITERION  φ_p"


def sci(v, digits=2):
    m, e = f"{v:.{digits}e}".split("e")
    e = int(e)
    return rf"${m}\times10^{{{e}}}$" if e != 0 else f"{float(m):.{digits}f}"


# --- slider scene data: one run slides along a line through a fixed design
SL_FIXED = np.array([[0.12, 0.15], [0.30, 0.12], [0.85, 0.20], [0.50, 0.88],
                     [0.15, 0.80], [0.85, 0.85], [0.93, 0.52]])
SL_Y = 0.5
SL_XS = np.linspace(0.04, 0.96, 500)
SL_DFIX = pdist(SL_FIXED).min()
_fi, _fj = np.unravel_index(np.argmin(np.where(np.eye(len(SL_FIXED)) == 1, np.inf,
                                               np.linalg.norm(SL_FIXED[:, None] - SL_FIXED[None], axis=-1))),
                            (len(SL_FIXED), len(SL_FIXED)))
SL_DMIN, SL_PEN = [], []
for _x in SL_XS:
    _dm = np.linalg.norm(SL_FIXED - [_x, SL_Y], axis=1)
    SL_DMIN.append(min(SL_DFIX, _dm.min()))
    SL_PEN.append(np.sum((_dm / SL_DFIX) ** -50.0))
SL_DMIN, SL_PEN = np.array(SL_DMIN), np.array(SL_PEN)
SL_BEST = SL_XS[np.argmin(SL_PEN)]


def s_mm_why(fig, p, f):
    header(fig, MM, "Why not maximise d_min directly?", p)
    x = 0.5 + 0.44 * np.sin(2 * np.pi * 1.25 * seg(p, 0.08, 0.97))
    M = np.array([x, SL_Y])
    ax = unit_ax(fig, [0.05, 0.13, 0.40, 0.71])
    ax.axhline(SL_Y, color=GOLD, ls="--", lw=1.2, alpha=0.7)
    ax.plot(SL_FIXED[[_fi, _fj], 0], SL_FIXED[[_fi, _fj], 1], color=RED, lw=3)
    dm = np.linalg.norm(SL_FIXED - M, axis=1)
    nn = np.argmin(dm)
    ax.plot([M[0], SL_FIXED[nn, 0]], [M[1], SL_FIXED[nn, 1]], color=GOLD, lw=1.5, ls=":")
    ax.scatter(SL_FIXED[:, 0], SL_FIXED[:, 1], s=120, color=BLUE, zorder=3)
    ax.scatter([M[0]], [M[1]], s=200, color=GOLD, zorder=4, edgecolor=INK)
    ba = ease(seg(p, 0.78, 0.85))
    if ba > 0:
        ax.scatter([SL_BEST], [SL_Y], s=260, facecolor="none", edgecolor=TEAL, lw=2.5, alpha=ba, zorder=5)
    ax.text(SL_FIXED[_fi, 0] + 0.02, SL_FIXED[_fi, 1] + 0.05, "closest pair", color=RED, fontsize=12)
    a1 = fig.add_axes([0.55, 0.52, 0.40, 0.27])
    a1.plot(SL_XS, SL_DMIN, color=RED, lw=2.5)
    a1.scatter([x], [np.interp(x, SL_XS, SL_DMIN)], s=70, color=GOLD, edgecolor=INK, zorder=3)
    a1.set_ylim(0, 0.25)
    a1.set_xlim(0, 1)
    a1.set_ylabel(r"$d_{\min}$ of design")
    a1.set_xticklabels([])
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_title("score 1: d_min  (bigger = better)", fontsize=13, loc="left")
    a2 = fig.add_axes([0.55, 0.18, 0.40, 0.25])
    ca = ease(seg(p, 0.55, 0.65))
    a2.semilogy(SL_XS, SL_PEN, color=TEAL, lw=2.5, alpha=ca)
    a2.scatter([x], [np.interp(x, SL_XS, SL_PEN)], s=70, color=GOLD, edgecolor=INK, zorder=3, alpha=ca)
    if ba > 0:
        a2.axvline(SL_BEST, color=TEAL, ls="--", alpha=ba)
    a2.set_xlim(0, 1)
    a2.set_ylim(1e-24, 1e4)
    a2.set_xlabel("position of the orange run along the line")
    a2.set_ylabel("its share of S")
    a2.spines[["top", "right"]].set_visible(False)
    a2.set_title(r"score 2: $\sum (d/d_{\min})^{-50}$ over its pairs  (smaller = better)", fontsize=13, loc="left",
                 alpha=ca)
    caption(fig, [(0, "Slide one run (orange) along the dashed line and watch the score."),
                  (0.3, "d_min doesn't move over most of the line: the closest pair (red) is elsewhere."),
                  (0.5, "To an optimiser that's a flat plateau: every position scores the same, no hint which way to go."),
                  (0.68, "The Morris–Mitchell sum changes everywhere (log scale!) and has a clear best spot."),
                  (0.86, "So swaps that don't touch the closest pair still get scored as better or worse.")], p)


BUILD_D = np.array([0.20, 0.25, 0.50, 0.80])


def s_mm_build(fig, p, f):
    header(fig, MM, r"Building $\phi_p$ step by step", p)
    d = BUILD_D
    inv = 1 / d
    cols = [0.07, 0.20, 0.34, 0.52, 0.74]
    heads = ["pair", "distance d", "1/d", r"$(1/d)^{2}$", r"$(1/d)^{50}$"]
    starts = [0.02, 0.05, 0.15, 0.32, 0.40]
    for c, (x, h, s) in enumerate(zip(cols, heads, starts)):
        a = ease(seg(p, s, s + 0.05))
        T(fig, x, 0.79, h, size=17, color=MUTED, alpha=a, ha="center" if c else "left")
        for r in range(4):
            y = 0.72 - 0.065 * r
            col = RED if r == 0 else INK
            if c == 0:
                txt = f"pair {r + 1}"
            elif c == 1:
                txt = f"{d[r]:.2f}"
            elif c == 2:
                txt = f"{inv[r]:.2f}"
            elif c == 3:
                txt = f"{inv[r] ** 2:.2f}"
            else:
                txt = sci(inv[r] ** 50)
            T(fig, x, y, txt, size=19, color=col, alpha=a, ha="center" if c else "left")
    sa = ease(seg(p, 0.52, 0.57))
    ra = ease(seg(p, 0.68, 0.73))
    fig.add_artist(Rectangle((0.05, 0.445), 0.86, 0.002, transform=fig.transFigure, color=MUTED, alpha=sa))
    T(fig, cols[0], 0.39, "sum", size=19, alpha=sa, weight="bold")
    T(fig, cols[0], 0.32, "p-th root", size=19, alpha=ra, weight="bold")
    s2, s50 = np.sum(inv ** 2), np.sum(inv ** 50)
    T(fig, cols[3], 0.39, f"{s2:.2f}", size=19, alpha=sa, ha="center")
    T(fig, cols[4], 0.39, sci(s50), size=19, alpha=sa, ha="center")
    T(fig, cols[3], 0.32, rf"$\sqrt{{{s2:.2f}}}$ = {s2 ** 0.5:.3f}", size=19, alpha=ra, ha="center", color=BLUE)
    T(fig, cols[4], 0.32, rf"$(\ldots)^{{1/50}}$ = {s50 ** (1 / 50):.4f}", size=19, alpha=ra, ha="center",
      color=BLUE)
    T(fig, cols[4], 0.265, f"compare: 1/d_min = {inv[0]:.2f}", size=15, alpha=ra, ha="center", color=RED)
    ga = ease(seg(p, 0.44, 0.5))
    T(fig, 0.07, 0.20, "how much bigger is the closest pair's penalty than the 2nd-closest's?", size=17, alpha=ga)
    T(fig, 0.07, 0.145, f"1/d: {inv[0] / inv[1]:.2f}×     p = 2: {(inv[0] / inv[1]) ** 2:.2f}×     "
                       f"p = 50: {(inv[0] / inv[1]) ** 50:,.0f}×", size=17, alpha=ga, color=RED)
    caption(fig, [(0, "Take a toy design with just 4 pairs, at distances 0.20, 0.25, 0.50, 0.80."),
                  (0.15, "Step 1 — flip, 1/d: close pairs become BIG numbers. Read 1/d as a 'too close' penalty."),
                  (0.32, "Step 2 — raise to the power p: this stretches the gaps between big and small penalties."),
                  (0.52, "Step 3 — add them up: the total penalty of the whole design."),
                  (0.68, "Step 4 — take the p-th root, which undoes the power so the units are 1/distance again."),
                  (0.84, "p = 2: every pair has a say (6.82).  p = 50: the closest pair is the answer (5.00).")], p)


def s_mm_bounds(fig, p, f):
    header(fig, MM, r"How close is $\phi_p$ to $1/d_{\min}$?", p)
    lines = [
        (0.03, "The sum has M positive terms, and the biggest of them is $d_{\\min}^{-p}$:", 19, INK),
        (0.10, r"$d_{\min}^{-p}\ \leq\ \sum_{i<j} d_{ij}^{-p}\ \leq\ M\, d_{\min}^{-p}$", 24, INK),
        (0.20, "take the p-th root of everything:", 19, INK),
        (0.27, r"$\frac{1}{d_{\min}}\ \leq\ \phi_p\ \leq\ \frac{M^{1/p}}{d_{\min}}$", 26, BLUE),
    ]
    for k, (s, t, sz, c) in enumerate(lines):
        T(fig, 0.06, 0.77 - 0.11 * k, t, size=sz, color=c, alpha=ease(seg(p, s, s + 0.06)))
    M = 300 * 299 // 2
    ps = [1, 5, 10, 50, 200]
    fac = [M ** (1 / q) for q in ps]
    ta = ease(seg(p, 0.42, 0.5))
    if ta > 0:
        ax = fig.add_axes([0.64, 0.20, 0.31, 0.52])
        ax.barh(range(len(ps)), [v - 1 for v in fac], left=1, color=[MUTED, MUTED, GOLD, TEAL, BLUE], alpha=ta,
                height=0.55)
        ax.set_xscale("log")
        ax.set_xlim(0.9, 1e5)
        ax.set_yticks(range(len(ps)), [f"p = {q}" for q in ps])
        ax.invert_yaxis()
        for k, v in enumerate(fac):
            ax.text(v * 1.15 if v < 1e3 else v / 1.15, k, f"×{v:,.0f}" if v > 100 else f"×{v:.3g}", va="center",
                    ha="left" if v < 1e3 else "right", fontsize=13, alpha=ta, color=INK if v < 1e3 else "white")
        ax.set_xlabel(r"$\phi_p \cdot d_{\min}$  can lie anywhere in the bar")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"your design: N = 300 → M = {M:,} pairs", fontsize=14, alpha=ta)
    ba = ease(seg(p, 0.7, 0.77))
    T(fig, 0.06, 0.25, "p = 50:  φ_p is always within ×1.24 of 1/d_min,", size=17, alpha=ba, color=TEAL)
    T(fig, 0.06, 0.20, "and ≈ 1/d_min when only a few pairs sit near d_min.", size=17, alpha=ba,
      color=TEAL)
    caption(fig, [(0, "A two-line bound tells us exactly how good the approximation is."),
                  (0.42, "M^(1/p) is the worst-case 'fuzz': it shrinks towards 1 as p grows."),
                  (0.7, "Larger p is closer to pure maximin but gets flat again — p = 50 is the usual compromise.")], p)


TIE_A = np.array([0.20, 0.31, 0.35, 0.42, 0.47, 0.55, 0.61, 0.70, 0.78, 0.86])
TIE_B = np.array([0.20, 0.20, 0.20, 0.20, 0.20, 0.55, 0.61, 0.70, 0.78, 0.86])


def s_mm_ties(fig, p, f):
    header(fig, MM, "Breaking ties: which design is better?", p)
    for k, (name, dd, y) in enumerate([("design A", TIE_A, 0.66), ("design B", TIE_B, 0.47)]):
        a = ease(seg(p, 0.03 + 0.1 * k, 0.09 + 0.1 * k))
        ax = fig.add_axes([0.16, y, 0.42, 0.09])
        ax.set_xlim(0.15, 0.92)
        ax.set_ylim(-0.5, 5)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        seen = {}
        for v in dd:
            h = seen.get(v, 0)
            seen[v] = h + 1
            ax.scatter([v], [h], s=80, color=RED if v == dd.min() else BLUE, alpha=a, zorder=3)
        ax.set_xlabel("pair distances", fontsize=11, alpha=a)
        T(fig, 0.06, y + 0.035, name, size=19, weight="bold", alpha=a)
        phi = np.sum(dd ** -50.0) ** (1 / 50)
        J1 = int(np.sum(dd == dd.min()))
        sa = ease(seg(p, 0.3, 0.36))
        T(fig, 0.63, y + 0.05, f"d_min = {dd.min():.2f}   ({J1} pair{'s' if J1 > 1 else ''})", size=17, alpha=sa)
        wa = ease(seg(p, 0.45, 0.51))
        T(fig, 0.63, y + 0.0, rf"$\phi_{{50}}$ = {phi:.3f}", size=19, alpha=wa, color=TEAL if k == 0 else RED)
    wa = ease(seg(p, 0.45, 0.51))
    T(fig, 0.82, 0.62, "A wins", size=22, color=TEAL, weight="bold", alpha=wa)
    T(fig, 0.63, 0.40, r"($5\times5^{1/50} = 5.165$)", size=14, color=MUTED, alpha=wa)
    oa = ease(seg(p, 0.62, 0.7))
    T(fig, 0.06, 0.33, "Morris & Mitchell (1995) rank designs by:", size=17, alpha=oa, weight="bold")
    T(fig, 0.06, 0.28, "1. largest closest distance d₁   2. then fewest pairs J₁ at d₁   "
                       "3. then largest next distance d₂, fewest J₂, …", size=16, alpha=oa)
    fa = ease(seg(p, 0.78, 0.85))
    T(fig, 0.06, 0.17, r"$\phi_p^{\,p} = J_1\, d_1^{-p} + J_2\, d_2^{-p} + J_3\, d_3^{-p} + \ldots$", size=22,
      alpha=fa, color=BLUE)
    T(fig, 0.53, 0.175, "large p: this one number reproduces that ranking", size=16, alpha=fa, color=BLUE)
    caption(fig, [(0, "Two designs with the same d_min. Which is better?"),
                  (0.3, "d_min says it's a tie. But B has five pairs at the minimum, A only one."),
                  (0.45, "φ_p counts every pair, so B pays 5× the penalty: A wins."),
                  (0.62, "This is exactly the tie-breaking rule Morris & Mitchell proposed…"),
                  (0.78, "…and grouping equal distances shows φ_p encodes it: J₁ matters, then d₂, …")], p)


REP_PTS = [0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0]


def s_mm_repulsion(fig, p, f):
    header(fig, MM, "Picture it as a repulsive force between runs", p)
    xr = np.linspace(0.9, 2.05, 300)
    ax = fig.add_axes([0.10, 0.16, 0.43, 0.62])
    for q, c, s in [(1, MUTED, 0.05), (5, GOLD, 0.3), (50, RED, 0.5)]:
        a = ease(seg(p, s, s + 0.08))
        ax.semilogy(xr, xr ** -q, color=c, lw=2.5, alpha=a, label=f"p = {q}")
    a50 = ease(seg(p, 0.6, 0.68))
    ax.scatter(REP_PTS, np.array(REP_PTS) ** -50.0, color=RED, s=50, zorder=3, alpha=a50)
    ax.set_ylim(1e-16, 1e3)
    ax.set_xlim(0.9, 2.05)
    ax.set_xlabel(r"pair distance $d\,/\,d_{\min}$")
    ax.set_ylabel(r"penalty of that pair  $(d/d_{\min})^{-p}$")
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    T(fig, 0.60, 0.77, r"$d\,/\,d_{\min}$", size=17, color=MUTED, alpha=a50)
    T(fig, 0.80, 0.77, "penalty (p = 50)", size=17, color=MUTED, alpha=a50)
    for k, v in enumerate(REP_PTS):
        y = 0.70 - 0.06 * k
        T(fig, 0.62, y, f"{v:.2f}", size=18, alpha=a50, color=RED if v < 1 else INK)
        T(fig, 0.82, y, sci(v ** -50.0, 1) if v != 1 else "1", size=18, alpha=a50, color=RED if v < 1 else INK)
    caption(fig, [(0, "Each pair of runs pays a penalty (d / d_min)^(−p): close pairs pay a lot. Runs 'repel'."),
                  (0.3, "p = 1 is like electric charges (energy ∝ 1/r): even far-away pairs push on each other."),
                  (0.6, "p = 50 is a very short-range force: a pair 20% further away than d_min counts 10,000× less."),
                  (0.84, "So all the effort goes on the few nearly-closest pairs — the maximin goal, made smooth.")], p)


def s_mm_code(fig, p, f):
    header(fig, MM, "How the notebook uses it: three worked swaps", p)
    code = ["F = (D / dref) ** (-p)     # penalty of every pair, scaled by d_ref = d_min",
            "S = F.sum() / 2            # the matrix lists each pair twice",
            "delta = S_new - S_old      # from rows i, j only",
            "accept if delta < 0  or  rand < exp(-delta / (S * T))"]
    for k, c in enumerate(code):
        T(fig, 0.06, 0.78 - 0.05 * k, c, size=15, family="monospace", color=BLUE, alpha=ease(seg(p, 0.02, 0.08)))
    T(fig, 0.06, 0.53, "start: d_ref = d_min = 0.20, one pair at 0.20, every other pair far away  →  S ≈ 1",
      size=16, alpha=ease(seg(p, 0.12, 0.18)))
    S0, Tt = 1.0, 0.05
    sA = (0.21 / 0.2) ** -50 + (0.205 / 0.2) ** -50
    sB = 1 + (0.19 / 0.2) ** -50
    dC = (0.45 / 0.2) ** -50 - (0.50 / 0.2) ** -50
    rows = [("A", "closest pair 0.20 → 0.21, but a new pair at 0.205", sA - S0, 0.30),
            ("B", "some pair moves in to 0.19", sB - S0, 0.50),
            ("C", "a far pair 0.50 → 0.45 (nothing near d_min)", dC, 0.70)]
    hx = [0.06, 0.12, 0.62, 0.76, 0.88]
    ha = ease(seg(p, 0.28, 0.33))
    for x, h in zip(hx, ["", "what the swap does", "ΔS", "ΔS / S", "P(accept)"]):
        T(fig, x, 0.46, h, size=15, color=MUTED, alpha=ha)
    for k, (lab, what, dS, s) in enumerate(rows):
        a = ease(seg(p, s, s + 0.06))
        y = 0.40 - 0.075 * k
        rel = dS / S0
        pacc = 1.0 if dS < 0 else float(np.exp(-rel / Tt))
        col = TEAL if pacc > 0.5 else RED
        T(fig, hx[0], y, lab, size=19, weight="bold", alpha=a, color=col)
        T(fig, hx[1], y, what, size=16, alpha=a)
        T(fig, hx[2], y, f"{dS:+.2f}" if abs(dS) > 1e-3 else sci(dS, 1), size=17, alpha=a)
        T(fig, hx[3], y, f"{rel:+.2f}" if abs(rel) > 1e-3 else "≈ 0", size=17, alpha=a)
        T(fig, hx[4], y, ("100%" if pacc == 1 else (sci(pacc, 0) if pacc < 1e-3 else f"{100 * pacc:.0f}%")),
          size=17, alpha=a, color=col)
    caption(fig, [(0, "The code never computes φ_p itself: S^(1/p) / d_ref is monotonic in S, so it minimises S."),
                  (0.3, "Swap A: d_min goes 0.200 → 0.205 and S drops by 62% — always accepted."),
                  (0.5, "Swap B: one pair 5% closer makes S 14× bigger — at T = 0.05 essentially never accepted."),
                  (0.7, "Swap C: far pairs barely register, so it's accepted freely — harmless exploration."),
                  (0.86, "T = 0.05 is the starting temperature; as T cools even small worsenings get rejected.")], p)


def s_phip(fig, p, f):
    header(fig, MM, r"Turning up p: the closest pair takes over", p)
    d = np.array([0.20, 0.25, 0.50, 0.80])
    pp = float(np.exp(np.log(50) * ease(seg(p, 0.15, 0.8))))
    terms = d ** (-pp)
    share = terms / terms.sum()
    phi = terms.sum() ** (1 / pp)
    ax = fig.add_axes([0.07, 0.17, 0.40, 0.58])
    ax.bar(range(4), share, color=[RED, GOLD, BLUE, TEAL], width=0.65)
    ax.set_xticks(range(4), [f"d = {x:.2f}" for x in d], fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"share of $\sum d^{-p}$")
    for k, s in enumerate(share):
        ax.text(k, s + 0.02, f"{100 * s:.1f}%", ha="center", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    T(fig, 0.55, 0.72, r"$\phi_p = \left(\sum_{i<j} d_{ij}^{-p}\right)^{1/p}$", size=28)
    T(fig, 0.55, 0.60, "toy design: 4 pair distances", size=16, color=MUTED)
    T(fig, 0.55, 0.52, f"p = {pp:5.1f}", size=24, color=BLUE)
    T(fig, 0.55, 0.44, r"$\phi_p$" + f" = {phi:.3f}", size=24)
    T(fig, 0.55, 0.36, r"$1/d_{\min}$ = 5.000", size=24, color=RED)
    T(fig, 0.55, 0.25, "notebook uses p = 50", size=18, color=MUTED, alpha=ease(seg(p, 0.8, 0.88)))
    caption(fig, [(0, "Same 4 pairs, now sweeping p continuously: how much of the sum does each pair supply?"),
                  (0.35, "As p grows, the closest pair takes over the sum…"),
                  (0.8, "…so φ_p → 1/d_min: the maximin score, but every pair still nudges it a little.")], p)


SW_PX = [0, 3, 5, 1, 4, 2]
SW_PY = [2, 0, 4, 5, 1, 3]
SW_UX = [0.5, 0.3, 0.6, 0.4, 0.7, 0.5]
SW_UY = [0.4, 0.6, 0.5, 0.3, 0.5, 0.7]


def s_swap(fig, p, f):
    header(fig, "4 · THE OPTIMISER", "The only move: swap one coordinate between two runs", p)
    n = 6
    X0 = np.stack([lhs_from_bins(SW_PX, SW_UX), lhs_from_bins(SW_PY, SW_UY)], 1)
    i, j = 1, 4
    X1 = X0.copy()
    X1[i, 0], X1[j, 0] = X0[j, 0], X0[i, 0]
    m = ease(seg(p, 0.35, 0.58))
    X = X0 + m * (X1 - X0)
    ax = unit_ax(fig, [0.05, 0.13, 0.42, 0.72], nbins=n)
    ax.set_xlabel("parameter k = x")
    ax.set_ylabel("parameter y")
    sh = ease(seg(p, 0.65, 0.72))
    if sh > 0:
        for b in range(n):
            ax.add_patch(Rectangle((b / n, 0), 1 / n, 1, color=TEAL if b % 2 else BLUE, alpha=0.07 * sh, lw=0))
    hi = ease(seg(p, 0.18, 0.26))
    cols = [BLUE] * n
    if hi > 0:
        cols[i] = cols[j] = RED
    la = ease(seg(p, 0.82, 0.88))
    if la > 0:
        ax.plot(X[[i, j], 0], X[[i, j], 1], color=GOLD, lw=3, alpha=la, zorder=2)
    if 0.35 < p < 0.62:
        for r in (i, j):
            ax.annotate("", xy=(X1[r, 0], X0[r, 1]), xytext=(X0[r, 0], X0[r, 1]),
                        arrowprops=dict(arrowstyle="->", color=RED, lw=1.5, alpha=0.5))
    ax.scatter(X[:, 0], X[:, 1], s=180, color=cols, zorder=3)
    for r in range(n):
        ax.text(X[r, 0] + 0.03, X[r, 1] + 0.03, str(r), fontsize=12, color=MUTED)
    # table
    cx = [0.58, 0.70, 0.82]
    for c, h in zip(cx, ["run", r"$u_x$  (k)", r"$u_y$"]):
        T(fig, c, 0.78, h, size=16, color=MUTED, ha="center")
    show = X1 if p > 0.47 else X0
    for r in range(n):
        y = 0.71 - 0.055 * r
        isij = hi > 0 and r in (i, j)
        T(fig, cx[0], y, str(r), size=18, ha="center", color=RED if isij else INK)
        T(fig, cx[1], y, f"{show[r, 0]:.3f}", size=18, ha="center", color=RED if isij else INK,
          weight="bold" if isij else "normal")
        T(fig, cx[2], y, f"{show[r, 1]:.3f}", size=18, ha="center")
    if sh > 0:
        T(fig, 0.54, 0.31, "x-bins after swap: " + str(sorted(np.floor(X1[:, 0] * n).astype(int).tolist())),
          size=17, color=TEAL, alpha=sh)
        T(fig, 0.54, 0.25, "→ still one run per bin: still Latin ✓", size=17, color=TEAL, alpha=sh)
    if la > 0:
        d0 = np.linalg.norm(X0[i] - X0[j])
        T(fig, 0.54, 0.18, f"|run{i} − run{j}|: {d0:.3f} before and after", size=17, color=GOLD, alpha=la)
    caption(fig, [(0, "Pick two runs i, j and one parameter k (here i = 1, j = 4, k = x)…"),
                  (0.35, "…and exchange their values of parameter k. Nothing else moves."),
                  (0.65, "Column k is just re-ordered, so the Latin property can never break."),
                  (0.82, "Bonus: the distance between i and j themselves is unchanged by the swap.")], p)


def s_fast(fig, p, f):
    header(fig, "4 · THE OPTIMISER", "Cheap bookkeeping: only two rows change", p)
    n = 12
    rng = np.random.default_rng(4)
    X = rng.random((n, 2))
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.nan)
    i, j = 3, 8
    ax = fig.add_axes([0.05, 0.15, 0.36, 0.64])
    ax.imshow(D, cmap="Blues_r", vmin=0, vmax=1)
    ax.set_title("distance matrix D (N × N)", fontsize=15)
    ax.set_xticks([])
    ax.set_yticks([])
    a = ease(seg(p, 0.08, 0.18))
    for r in (i, j):
        ax.add_patch(Rectangle((-0.5, r - 0.5), n, 1, fill=True, color=RED, alpha=0.35 * a, lw=0))
        ax.add_patch(Rectangle((r - 0.5, -0.5), 1, n, fill=True, color=RED, alpha=0.35 * a, lw=0))
    lines = [
        (0.08, "A swap moves only runs i and j:", 17, INK),
        (0.08, "only rows / columns i, j of D change (red).", 17, INK),
        (0.22, "N = 300: 44,850 pairs, only 597 recomputed.", 17, BLUE),
        (0.38, r"$\Delta S = \sum_m (F^{\prime}_{im}-F_{im}) + \sum_m (F^{\prime}_{jm}-F_{jm})$", 18, INK),
        (0.38, r"$\qquad\quad - \ (F^{\prime}_{ij}-F_{ij})$", 18, INK),
        (0.46, "last term: pair (i, j) sits in both sums (it's 0: d_ij is unchanged)", 14, MUTED),
        (0.62, r"$F_{ij} = (d_{ij}/d_{\rm ref})^{-p}$,   $S = \sum_{i<j} F_{ij}$", 18, INK),
        (0.70, r"$d_{\rm ref}$ = current $d_{\min}$, refreshed every 1000 steps", 16, INK),
        (0.76, "→ biggest term ≈ 1, so d^(−50) stays in float range", 16, TEAL),
    ]
    for k, (s, t, sz, c) in enumerate(lines):
        T(fig, 0.45, 0.77 - 0.072 * k, t, size=sz, color=c, alpha=ease(seg(p, s, s + 0.06)))
    caption(fig, [(0, "50,000 steps × 5 restarts: we can't afford to recompute φ_p from scratch."),
                  (0.38, "Instead compute the change ΔS from the two changed rows: O(N) per step, not O(N²)."),
                  (0.62, "Minimising S is the same as minimising φ_p.")], p)


def s_anneal(fig, p, f):
    header(fig, "4 · THE OPTIMISER", "Simulated annealing: when to accept a worse swap", p)
    it = np.linspace(0, 50_000, 400)
    Tc = 0.05 * (1e-4 / 0.05) ** (it / 50_000)
    cur = 50_000 * ease(seg(p, 0.15, 0.9))
    Tcur = 0.05 * (1e-4 / 0.05) ** (cur / 50_000)
    ax = fig.add_axes([0.07, 0.17, 0.38, 0.50])
    ax.semilogy(it, Tc, color=BLUE, lw=2.5)
    ax.scatter([cur], [Tcur], s=80, color=RED, zorder=3)
    ax.set_xlabel("iteration")
    ax.set_ylabel("temperature T")
    ax.spines[["top", "right"]].set_visible(False)
    ax2 = fig.add_axes([0.56, 0.17, 0.38, 0.50])
    for rel, c in [(0.001, TEAL), (0.01, GOLD), (0.05, RED)]:
        ax2.plot(it, np.exp(-rel / Tc), color=c, lw=2.5, label=f"swap makes S {100 * rel:g}% worse")
        ax2.scatter([cur], [np.exp(-rel / Tcur)], s=60, color=c, zorder=3)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("P(accept)")
    ax2.legend(frameon=False, fontsize=12, loc="upper right")
    ax2.spines[["top", "right"]].set_visible(False)
    T(fig, 0.07, 0.755, r"accept if $\Delta S<0$;  otherwise with probability  $\exp\!\left(-\Delta S\,/\,(S\,T)\right)$", size=20)
    T(fig, 0.56, 0.70, f"iteration {cur:,.0f}    T = {Tcur:.1e}", size=15, color=MUTED)
    caption(fig, [(0, "Greedy search gets stuck; annealing occasionally accepts a worse swap to escape."),
                  (0.3, "e.g. 1% worse: P = e^(−0.2) = 82% at T = 0.05,  e^(−2) = 14% at T = 0.005,  ~0 at T = 10⁻⁴."),
                  (0.65, "T cools geometrically 0.05 → 10⁻⁴: explore early, only improve at the end."),
                  (0.85, "Half the moves are aimed: run i is taken from the current closest pair.")], p)


def s_live(fig, p, f):
    k = min(f, len(LIVE_SNAPS) - 1)
    it, X, dmin, Temp = LIVE_SNAPS[k]
    header(fig, "4 · THE OPTIMISER", f"The real algorithm, live: N = {DEMO_N} points in 2-D", p)
    ax = unit_ax(fig, [0.05, 0.13, 0.42, 0.72], nbins=DEMO_N)
    i, j, _ = closest_pair(X)
    for x, y in X:
        ax.add_patch(Circle((x, y), dmin / 2, color=TEAL, alpha=0.22, lw=0))
    ax.plot(X[[i, j], 0], X[[i, j], 1], color=RED, lw=3, zorder=2)
    ax.scatter(X[:, 0], X[:, 1], s=60, color=BLUE, zorder=3)
    its = np.array([s[0] for s in LIVE_SNAPS[:k + 1]]) + 1
    dm = np.array([s[2] for s in LIVE_SNAPS[:k + 1]])
    a1 = fig.add_axes([0.56, 0.52, 0.38, 0.27])
    a1.plot(its, dm, color=RED, lw=2)
    a1.set_xscale("log")
    a1.set_xlim(1, DEMO_ITERS)
    a1.set_ylim(0, 1.1 * max(s[2] for s in LIVE_SNAPS))
    a1.set_ylabel(r"$d_{\min}$")
    a1.set_xticklabels([])
    a1.spines[["top", "right"]].set_visible(False)
    a2 = fig.add_axes([0.56, 0.17, 0.38, 0.27])
    a2.loglog(its, [s[3] for s in LIVE_SNAPS[:k + 1]], color=BLUE, lw=2)
    a2.set_xlim(1, DEMO_ITERS)
    a2.set_ylim(8e-5, 0.07)
    a2.set_ylabel("T")
    a2.set_xlabel("iteration (log scale)")
    a2.spines[["top", "right"]].set_visible(False)
    T(fig, 0.56, 0.81, f"iteration {it:,}    d_min = {dmin:.3f}", size=16, color=MUTED)
    caption(fig, [(0, f"Exactly the notebook's loop (scaled down: {DEMO_ITERS:,} steps instead of 50,000)."),
                  (0.25, "Red: current closest pair.  Disks: radius d_min / 2.  (Time runs on a log scale.)"),
                  (0.6, "In this toy 2-D case d_min stops improving after ~100 swaps; 300 runs in 8-D need the full 50,000.")], p)


def s_restarts(fig, p, f):
    header(fig, "4 · THE OPTIMISER", "Five restarts, keep the best", p)
    ax = fig.add_axes([0.12, 0.17, 0.5, 0.58])
    best = int(np.argmax(RESTART_DMIN))
    g = ease(seg(p, 0.05, 0.5))
    cols = [TEAL if (r == best and p > 0.55) else BLUE for r in range(5)]
    ax.bar(range(5), np.array(RESTART_DMIN) * g, color=cols, width=0.6)
    ax.set_xticks(range(5), [f"restart {r + 1}" for r in range(5)])
    ax.set_ylabel(r"final $d_{\min}$")
    ax.set_ylim(0, 1.15 * max(RESTART_DMIN))
    ax.spines[["top", "right"]].set_visible(False)
    T(fig, 0.67, 0.62, "n_restarts = 5", size=20, family="monospace")
    T(fig, 0.67, 0.54, "each starts from a fresh", size=18, color=MUTED)
    T(fig, 0.67, 0.49, "random Latin hypercube", size=18, color=MUTED)
    T(fig, 0.67, 0.38, f"winner: restart {best + 1}", size=20, color=TEAL, alpha=ease(seg(p, 0.55, 0.62)))
    caption(fig, [(0, "Annealing is random, so the whole search is repeated from 5 different starts."),
                  (0.55, "The design with the largest d_min is returned and becomes `unit`.")], p)


def _fmt(v, c):
    if c == 0:
        return f"{v:,.0f}"
    if c == 2:
        e = int(np.floor(np.log10(v)))
        return rf"${v / 10 ** e:.2f}\times10^{{{e}}}$"
    if c == 4:
        return f"{v:.2e}"
    return f"{v:.3f}" if c in (5, 6) else f"{v:.2f}"


def s_physical(fig, p, f):
    header(fig, "5 · BACK TO PHYSICS", "From the unit cube to the prior box", p)
    row = 0
    u = UNIT[row]
    x = LOWER + u * (UPPER - LOWER)
    T(fig, 0.06, 0.78, r"$x = \mathrm{lower} + u\,(\mathrm{upper}-\mathrm{lower})$     then  $10^{x}$ for the log parameters",
      size=20)
    cols = [0.08, 0.22, 0.48, 0.80]
    for c, h in zip(cols, ["parameter", "u (unit cube)", "lower + u(upper − lower)", "physical value"]):
        T(fig, c, 0.70, h, size=15, color=MUTED)
    phys_names = [r"$m_a$", r"$R_0$", r"$M_{200}$", r"$c_{200}$", r"$r_c$", r"$n$", r"$r_t$", r"$\delta$"]
    for c in range(8):
        a = ease(seg(p, 0.06 + 0.07 * c, 0.12 + 0.07 * c))
        y = 0.64 - 0.062 * c
        lg = c in LOGCOLS
        T(fig, cols[0], y, NAMES_TEX[c], size=18, alpha=a)
        T(fig, cols[1], y, f"{u[c]:.3f}", size=18, alpha=a)
        T(fig, cols[2], y, f"{LOWER[c]:.2f} + {u[c]:.3f}×{UPPER[c] - LOWER[c]:.2f} = {x[c]:.3f}", size=17, alpha=a)
        T(fig, cols[3], y, (r"$10^{x}$ = " if lg else "") + _fmt(design[row, c], c), size=18, alpha=a,
          color=BLUE if lg else INK)
    caption(fig, [(0, "qmc.scale stretches each unit-cube column onto its prior range…"),
                  (0.45, "…and log parameters are exponentiated: uniform in log₁₀ = equal coverage per decade."),
                  (0.8, "This is run 0 of latin_hyper_cube.txt.")], p)


def s_check(fig, p, f):
    header(fig, "5 · BACK TO PHYSICS", "Cell 6: checking it really is Latin", p)
    T(fig, 0.5, 0.75, "np.sort(np.floor(unit[:, c] * n)) == np.arange(n)", size=22, family="monospace",
      ha="center", color=BLUE)
    a = ease(seg(p, 0.1, 0.18))
    T(fig, 0.08, 0.60, "pass (N = 5):", size=19, alpha=a, color=TEAL, weight="bold")
    T(fig, 0.08, 0.53, "u = [0.684, 0.154, 0.830, 0.320, 0.466]", size=18, family="monospace", alpha=a)
    T(fig, 0.08, 0.47, "floor(5u) = [3, 0, 4, 1, 2]  → sorted [0, 1, 2, 3, 4]  ✓", size=18, family="monospace",
      alpha=ease(seg(p, 0.18, 0.26)), color=TEAL)
    b = ease(seg(p, 0.35, 0.43))
    T(fig, 0.08, 0.36, "fail:", size=19, alpha=b, color=RED, weight="bold")
    T(fig, 0.08, 0.29, "u = [0.684, 0.154, 0.830, 0.120, 0.466]", size=18, family="monospace", alpha=b)
    T(fig, 0.08, 0.23, "floor(5u) = [3, 0, 4, 0, 2]  → sorted [0, 0, 2, 3, 4]  ✗  (bin 1 empty)", size=18,
      family="monospace", alpha=ease(seg(p, 0.43, 0.5)), color=RED)
    T(fig, 0.08, 0.14, f"saved file ({N_FILE} rows): Latin hypercube = {FILE_IS_LHS}", size=17,
      alpha=ease(seg(p, 0.7, 0.78)), color=MUTED)
    caption(fig, [(0, "Every column must land in every bin exactly once."),
                  (0.6, "Swaps only reorder columns, so this always prints True.")], p)


def s_corner(fig, p, f):
    header(fig, "6 · THE RESULT", f"The saved design: {N_FILE} runs, all 8 parameters", p)
    nshow = max(1, int(N_FILE * ease(seg(p, 0.03, 0.45))))
    U = UNIT[:nshow]
    nb = 8 if N_FILE % 8 == 0 else 10
    x0, y0, w, h = 0.06, 0.13, 0.062, 0.088
    for r in range(8):
        for c in range(r + 1):
            ax = fig.add_axes([x0 + c * w, y0 + (7 - r) * h, w * 0.92, h * 0.92])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, 1)
            if r == c:
                ax.hist(U[:, c], bins=nb, range=(0, 1), color=TEAL)
                ax.set_ylim(0, 1.25 * N_FILE / nb)
            else:
                ax.set_ylim(0, 1)
                ax.scatter(U[:, c], U[:, r], s=1.2, color=BLUE, lw=0)
            if r == 7:
                ax.set_xlabel(NAMES_TEX[c], fontsize=11, labelpad=1)
            if c == 0:
                ax.set_ylabel(NAMES_TEX[r], fontsize=11, labelpad=1)
    T(fig, 0.60, 0.70, f"{nshow} / {N_FILE} runs", size=20)
    T(fig, 0.60, 0.60, f"diagonal: {nb} bins × {N_FILE // nb} runs", size=17, color=TEAL, alpha=ease(seg(p, 0.5, 0.58)))
    T(fig, 0.60, 0.555, "→ perfectly flat marginals", size=17, color=TEAL, alpha=ease(seg(p, 0.5, 0.58)))
    T(fig, 0.60, 0.45, f"min pair distance (unit cube): {pdist(UNIT).min():.3f}", size=17,
      alpha=ease(seg(p, 0.75, 0.82)))
    caption(fig, [(0, "Every run, transformed back to the unit cube."),
                  (0.5, "Each histogram is flat: the Latin property, seen directly."),
                  (0.75, "Every 2-D view is evenly filled, with no clumps or holes.")], p)


def s_summary(fig, p, f):
    header(fig, "RECAP", "The whole recipe", p)
    bullets = [
        "1.  Cut every parameter's prior range into N equal bins (log₁₀ for m_a, M₂₀₀, r_c, r_t).",
        "2.  Each parameter = an independent shuffle of the bins → one run per bin (Latin).",
        "3.  Improve spacing by swapping one parameter between two runs — still Latin.",
        "4.  Score with φ_p (p = 50) ≈ 1/d_min; anneal for 50,000 steps; 5 restarts; keep best.",
        "5.  Scale to the prior box, exponentiate the log parameters, save to latin_hyper_cube.txt.",
    ]
    for k, b in enumerate(bullets):
        T(fig, 0.06, 0.73 - 0.1 * k, b, size=19, alpha=ease(seg(p, 0.05 + 0.12 * k, 0.12 + 0.12 * k)))
    caption(fig, [(0, "Few runs, every parameter value covered, no near-duplicate simulations.")], p)


SCENES = [
    ("title", 5, s_title), ("params", 9, s_params), ("grid", 14, s_grid), ("random", 9, s_random),
    ("rooks", 20, s_rooks), ("eightd", 16, s_eightd), ("goodbad", 11, s_goodbad),
    ("objective", 11, s_objective), ("mm_why", 20, s_mm_why), ("mm_build", 24, s_mm_build),
    ("phip", 14, s_phip), ("mm_bounds", 16, s_mm_bounds), ("mm_ties", 18, s_mm_ties),
    ("mm_repulsion", 18, s_mm_repulsion), ("mm_code", 20, s_mm_code), ("swap", 16, s_swap), ("fast", 16, s_fast),
    ("anneal", 16, s_anneal), ("live", len(LIVE_SNAPS) / FPS + 2, s_live), ("restarts", 7, s_restarts),
    ("physical", 15, s_physical), ("check", 10, s_check), ("corner", 14, s_corner), ("summary", 12, s_summary),
]


def draw(fig, fn, p, f):
    fig.clf()
    fig.patch.set_facecolor(BG)
    fn(fig, p, f)


def main():
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    if "--preview" in sys.argv:
        out = os.path.join(HERE, "preview")
        os.makedirs(out, exist_ok=True)
        for k, (name, dur, fn) in enumerate(SCENES):
            nf = int(dur * FPS)
            draw(fig, fn, 0.93, int(0.93 * (nf - 1)))
            fig.savefig(os.path.join(out, f"{k:02d}_{name}.png"), facecolor=BG)
            print("[preview]", name, flush=True)
        return
    out = os.path.join(HERE, "latin_hypercube_explainer.mp4")
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, out, dpi=100):
        for name, dur, fn in SCENES:
            nf = int(dur * FPS)
            for f in range(nf):
                draw(fig, fn, f / (nf - 1), f)
                writer.grab_frame(facecolor=BG)
            print(f"[render] {name}: {nf} frames", flush=True)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
