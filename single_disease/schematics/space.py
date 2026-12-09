import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

# =========================================================
# 1. Parameters
# =========================================================
np.random.seed(42)

N = 11

# combined output, like the reference image: two rows + right legend/colorbar
out_combined_png = "spatial_heterogeneity_ab_figure.png"
out_combined_pdf = "spatial_heterogeneity_ab_figure.pdf"

# colors
sus_color = "#7398D1"      # susceptible
inf_color = "#FF5A4A"      # infected
seed_color = "#B00000"     # initial infected seed
grid_color = "#2A2A2A"
front_color = "#4A4A4A"    # dashed spreading front

# heatmap colormap: low -> high
cmap = LinearSegmentedColormap.from_list(
    "hetero_map",
    ["#F4F1E6", "#EFD38A", "#F1B366", "#F47E4D", "#D9005B"]
)

# =========================================================
# 2. Spatial fields
# =========================================================
x = np.linspace(-1, 1, N)
y = np.linspace(-1, 1, N)
X, Y = np.meshgrid(x, y)

# homogeneous field
R_homo = np.ones((N, N)) * 1.0

# =========================================================
# Heterogeneous field:
# two spreading clusters + scattered heterogeneous background
# =========================================================

# left high-transmission cluster
cluster_left = np.exp(
    -(((X + 0.48) / 0.30) ** 2 + ((Y - 0.00) / 0.33) ** 2)
)

# right high-transmission cluster
cluster_right = np.exp(
    -(((X - 0.50) / 0.30) ** 2 + ((Y + 0.08) / 0.33) ** 2)
)

# narrow channels between two clusters
channel_mid = (
    np.exp(-((Y + 0.04 * X + 0.02) ** 2) / 0.006)
    * np.exp(-(X / 0.70) ** 6)
)

channel_upper = (
    np.exp(-((Y - 0.32 * X - 0.14) ** 2) / 0.006)
    * np.exp(-(X / 0.58) ** 6)
)

channel_lower = (
    np.exp(-((Y + 0.38 * X + 0.17) ** 2) / 0.006)
    * np.exp(-(X / 0.58) ** 6)
)

channels = np.maximum.reduce([
    channel_mid,
    channel_upper,
    channel_lower
])

# middle low-transmission barrier
central_barrier = np.exp(
    -((X / 0.18) ** 2 + ((Y - 0.02) / 0.90) ** 2)
)

# ---------------------------------------------------------
# Original concentrated heterogeneous field
# This is used only as a reference distribution.
# Its sorted values are preserved so the light/dark ratio
# remains almost identical.
# ---------------------------------------------------------
R_hetero_ref = (
    0.70
    + 0.76 * cluster_left
    + 0.76 * cluster_right
    + 0.62 * channels
    - 0.50 * central_barrier * (1 - channels)
)

R_hetero_ref += 0.035 * np.random.randn(N, N)
R_hetero_ref = np.clip(R_hetero_ref, 0.6, 2.0)

# ---------------------------------------------------------
# Scattered heterogeneous field
# More random spatial patches are introduced here.
# ---------------------------------------------------------
rng = np.random.default_rng(2026)

hot_scatter = np.zeros((N, N))
cold_scatter = np.zeros((N, N))

# scattered high-Ri patches
for _ in range(14):
    cx = rng.uniform(-0.95, 0.95)
    cy = rng.uniform(-0.95, 0.95)
    sx = rng.uniform(0.12, 0.28)
    sy = rng.uniform(0.12, 0.28)
    amp = rng.uniform(0.25, 0.75)

    hot_scatter += amp * np.exp(
        -(((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2)
    )

# scattered low-Ri patches
for _ in range(11):
    cx = rng.uniform(-0.95, 0.95)
    cy = rng.uniform(-0.95, 0.95)
    sx = rng.uniform(0.15, 0.34)
    sy = rng.uniform(0.15, 0.34)
    amp = rng.uniform(0.18, 0.60)

    cold_scatter += amp * np.exp(
        -(((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2)
    )

# small cell-level fluctuation
local_noise = 0.18 * rng.normal(size=(N, N))

scatter_score = (
    0.80 * hot_scatter
    - 0.55 * cold_scatter
    + local_noise
)

scatter_score = (scatter_score - scatter_score.min()) / (
    scatter_score.max() - scatter_score.min()
)

ref_score = (R_hetero_ref - R_hetero_ref.min()) / (
    R_hetero_ref.max() - R_hetero_ref.min()
)

# ---------------------------------------------------------
# Mix structural tendency with scattered distribution.
# Larger SCATTER_WEIGHT gives more scattered background.
# Smaller SCATTER_WEIGHT gives more concentrated background.
# ---------------------------------------------------------
SCATTER_WEIGHT = 0.80

mixed_score = (
    (1 - SCATTER_WEIGHT) * ref_score
    + SCATTER_WEIGHT * scatter_score
    + 0.08 * channels
)

mixed_score = (mixed_score - mixed_score.min()) / (
    mixed_score.max() - mixed_score.min()
)

# ---------------------------------------------------------
# Distribution matching:
# keep the original light/dark value proportion,
# but rearrange their spatial positions according to mixed_score.
# ---------------------------------------------------------
def match_value_distribution(reference, target_score):
    ref_sorted = np.sort(reference.ravel())
    target_flat = target_score.ravel()

    order = np.argsort(target_flat)
    matched_flat = np.empty_like(target_flat, dtype=float)
    matched_flat[order] = ref_sorted

    return matched_flat.reshape(reference.shape)


R_hetero = match_value_distribution(R_hetero_ref, mixed_score)
R_hetero = np.clip(R_hetero, 0.6, 2.0)

vmin, vmax = 0.6, 2.0

# =========================================================
# 3. Same initial infected seed
# =========================================================
seed_site = (5, 3)   # row, col
seed_x = x[seed_site[1]]
seed_y = y[seed_site[0]]

# keep the background Ri of the initial seed moderate,
# avoiding the misleading impression that the seed must be
# located at the highest-transmission site.
R_hetero[seed_site] = 1.0

# =========================================================
# 4. Spreading score fields
# =========================================================

# homogeneous spreading front
spread_homo = np.exp(
    -(((X - seed_x) / 0.46) ** 2 + ((Y - seed_y) / 0.46) ** 2)
)

threshold_homo = 0.36
region_homo = spread_homo > threshold_homo

# heterogeneous spreading front
R_norm = (R_hetero - R_hetero.min()) / (R_hetero.max() - R_hetero.min())

seed_influence = np.exp(
    -(((X - seed_x) / 0.42) ** 2 + ((Y - seed_y) / 0.42) ** 2)
)

noise = 0.025 * np.random.randn(N, N)

spread_hetero = (
    np.maximum.reduce([
        1.00 * cluster_left,
        0.98 * cluster_right,
        0.68 * channel_mid,
        0.58 * channel_upper,
        0.58 * channel_lower
    ])
    + 0.12 * seed_influence
    + 0.10 * R_norm
    - 0.28 * central_barrier * (1 - channels)
    + noise
)

threshold_hetero = 0.70
region_hetero = spread_hetero > threshold_hetero

# =========================================================
# 5. Generate node states
# =========================================================
def generate_state(region_mask, seed_site, R=None, heterogeneous=False):
    state = np.zeros((N, N), dtype=int)

    if R is None:
        R_weight = np.ones((N, N))
    else:
        R_weight = (R - R.min()) / (R.max() - R.min())

    for i in range(N):
        for j in range(N):
            if (i, j) == seed_site:
                state[i, j] = 1
                continue

            if region_mask[i, j]:
                if heterogeneous:
                    p = 0.55 + 0.22 * R_weight[i, j]
                else:
                    p = 0.82
            else:
                if heterogeneous:
                    p = 0.02 + 0.05 * R_weight[i, j]
                else:
                    p = 0.02

            if np.random.rand() < p:
                state[i, j] = 1

    return state


state_homo = generate_state(
    region_homo,
    seed_site,
    heterogeneous=False
)

# heterogeneous infection pattern with two clusters + sparse connecting channels
state_hetero = np.zeros((N, N), dtype=int)

cluster_mask = (cluster_left > 0.25) | (cluster_right > 0.25)
channel_mask = channels > 0.35

for i in range(N):
    for j in range(N):
        if (i, j) == seed_site:
            state_hetero[i, j] = 1
            continue

        if cluster_mask[i, j]:
            p = 0.48 + 0.27 * R_norm[i, j]

        elif channel_mask[i, j]:
            p = 0.34 + 0.22 * R_norm[i, j]

        elif region_hetero[i, j]:
            p = 0.20 + 0.15 * R_norm[i, j]

        else:
            p = 0.015 + 0.045 * R_norm[i, j]

        if np.random.rand() < p:
            state_hetero[i, j] = 1

# strengthen only a few sites in the connecting channels
for i in range(N):
    for j in range(N):
        if channels[i, j] > 0.55 and R_norm[i, j] > 0.45:
            if np.random.rand() < 0.45:
                state_hetero[i, j] = 1

# suppress infection in the middle barrier except along channels
for i in range(N):
    for j in range(N):
        if central_barrier[i, j] > 0.50 and channels[i, j] < 0.28:
            if (i, j) != seed_site and np.random.rand() < 0.88:
                state_hetero[i, j] = 0

# add a few slightly scattered infected points around the two clusters
extra_scattered_points = [
    (3, 2), (3, 7),
    (7, 3), (7, 8),
    (4, 9)
]

for i, j in extra_scattered_points:
    if (i, j) != seed_site:
        if np.random.rand() < 0.65:
            state_hetero[i, j] = 1

# keep only one initial infected seed
state_homo[seed_site] = 1
state_hetero[seed_site] = 1

# =========================================================
# 6. Draw one lattice panel
# =========================================================
def draw_panel(ax, R, state, spread_score, threshold, seed_site, subtitle=None):
    im = ax.imshow(
        R,
        origin="upper",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=(0, N, N, 0),
        interpolation="nearest"
    )

    # lattice-center coordinates
    xx = np.arange(N) + 0.5
    yy = np.arange(N) + 0.5
    XXc, YYc = np.meshgrid(xx, yy)

    # faint spreading region
    ax.contourf(
        XXc,
        YYc,
        spread_score,
        levels=[threshold, spread_score.max()],
        colors=["#FF9090"],
        alpha=0.08,
        zorder=2
    )

    # dashed spreading front
    ax.contour(
        XXc,
        YYc,
        spread_score,
        levels=[threshold],
        colors=[front_color],
        linewidths=1.8,
        linestyles="--",
        zorder=5
    )

    # grid lines
    for k in range(N + 1):
        ax.plot(
            [0, N], [k, k],
            color=grid_color, lw=0.7, alpha=0.45, zorder=3
        )
        ax.plot(
            [k, k], [0, N],
            color=grid_color, lw=0.7, alpha=0.45, zorder=3
        )

    # border
    ax.add_patch(
        Rectangle(
            (0, 0), N, N,
            fill=False,
            edgecolor=grid_color,
            lw=0.9,
            zorder=6
        )
    )

    infected_x, infected_y = [], []
    susceptible_x, susceptible_y = [], []
    seed_x_plot, seed_y_plot = [], []

    for i in range(N):
        for j in range(N):
            cx = j + 0.5
            cy = i + 0.5

            if (i, j) == seed_site:
                seed_x_plot.append(cx)
                seed_y_plot.append(cy)
            elif state[i, j] == 1:
                infected_x.append(cx)
                infected_y.append(cy)
            else:
                susceptible_x.append(cx)
                susceptible_y.append(cy)

    ax.scatter(
        susceptible_x, susceptible_y,
        s=105,
        c=sus_color,
        edgecolors="black",
        linewidths=0.6,
        zorder=7
    )

    ax.scatter(
        infected_x, infected_y,
        s=105,
        c=inf_color,
        edgecolors="black",
        linewidths=0.6,
        zorder=8
    )

    ax.scatter(
        seed_x_plot, seed_y_plot,
        s=145,
        c=seed_color,
        edgecolors="black",
        linewidths=0.8,
        zorder=9
    )

    ax.set_xlim(0, N)
    ax.set_ylim(N, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    if subtitle is not None:
        ax.text(
            0.5, 1.028,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="normal"
        )

    return im

# =========================================================
# 7. Right-side legend and colorbar, matching the reference style
# =========================================================
def add_right_legend(fig):
    legend_ax = fig.add_axes([0.705, 0.602, 0.265, 0.255])
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    legend_ax.axis("off")

    y_seed, y_inf, y_sus, y_front = 0.86, 0.60, 0.34, 0.08
    x_symbol, x_text = 0.18, 0.38

    legend_ax.scatter(
        [x_symbol], [y_seed],
        s=330,
        c=[seed_color],
        edgecolors="black",
        linewidths=1.0,
        zorder=3
    )
    legend_ax.text(x_text, y_seed, "initial seed", fontsize=15, va="center")

    legend_ax.scatter(
        [x_symbol], [y_inf],
        s=330,
        c=[inf_color],
        edgecolors="black",
        linewidths=1.0,
        zorder=3
    )
    legend_ax.text(x_text, y_inf, "infected", fontsize=15, va="center")

    legend_ax.scatter(
        [x_symbol], [y_sus],
        s=330,
        c=[sus_color],
        edgecolors="black",
        linewidths=1.0,
        zorder=3
    )
    legend_ax.text(x_text, y_sus, "susceptible", fontsize=15, va="center")

    legend_ax.plot(
        [x_symbol - 0.10, x_symbol + 0.10],
        [y_front, y_front],
        color=front_color,
        lw=2.6,
        linestyle="--"
    )
    legend_ax.text(x_text, y_front, "spreading front", fontsize=15, va="center")


def add_right_colorbar(fig, im):
    # vertical colorbar: low at the top and high at the bottom, like the reference image
    cax = fig.add_axes([0.805, 0.158, 0.055, 0.275])
    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.set_ticks([])
    cbar.outline.set_linewidth(0.9)
    cbar.ax.invert_yaxis()

    fig.text(
        0.832, 0.458,
        "local transmission\npotential $R_i$",
        ha="center",
        va="bottom",
        fontsize=14.5,
        linespacing=1.15
    )
    fig.text(0.878, 0.403, "low", ha="left", va="center", fontsize=14.5)
    fig.text(0.878, 0.178, "high", ha="left", va="center", fontsize=14.5)

# =========================================================
# 8. Save combined two-row figure
# =========================================================
# A4 portrait ratio; layout follows the reference image:
# (a) above (b), legend on right of (a), vertical colorbar on right of (b)
fig = plt.figure(figsize=(8.27, 11.69), dpi=300)
fig.patch.set_facecolor("white")

# panel axes: square panels; same width/height in physical units
ax_a = fig.add_axes([0.080, 0.525, 0.610, 0.431])
ax_b = fig.add_axes([0.080, 0.055, 0.610, 0.431])

im_a = draw_panel(
    ax_a,
    R_homo,
    state_homo,
    spread_homo,
    threshold_homo,
    seed_site,
    subtitle=r"Same initial seed, $R_i=\mu,\ \sigma=0$"
)

im_b = draw_panel(
    ax_b,
    R_hetero,
    state_hetero,
    spread_hetero,
    threshold_hetero,
    seed_site,
    subtitle=r"Same initial seed, $R_i\sim \mathrm{truncated\ normal}(\mu,\sigma^2),\ \sigma>0$"
)

# panel labels
fig.text(0.012, 0.952, "(a)", ha="left", va="top", fontsize=20, fontweight="bold")
fig.text(0.012, 0.482, "(b)", ha="left", va="top", fontsize=20, fontweight="bold")

add_right_legend(fig)
add_right_colorbar(fig, im_b)

fig.savefig(out_combined_png, dpi=600, bbox_inches="tight", facecolor="white")
fig.savefig(out_combined_pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Saved: {out_combined_png}")
print(f"Saved: {out_combined_pdf}")
