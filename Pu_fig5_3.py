import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

# ==========================================================
# PUBLICATION-QUALITY STYLE
# ==========================================================

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',

    # Font sizes
    'font.size': 16,
    'axes.labelsize': 18,
    'axes.titlesize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 15,

    # Axes and ticks
    'axes.linewidth': 1.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,

    # Major ticks
    'xtick.major.size': 7,
    'ytick.major.size': 7,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,

    # Minor ticks
    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'xtick.minor.width': 1.2,
    'ytick.minor.width': 1.2,

    'legend.frameon': False
})


# ==========================================================
# ISCO RADIUS
# ==========================================================

def calculate_isco_radius(a):

    Z1 = 1 + (1 - a**2)**(1/3) * (
        (1 + a)**(1/3) + (1 - a)**(1/3)
    )

    Z2 = np.sqrt(3*a**2 + Z1**2)

    if a >= 0:

        r_isco = 3 + Z2 - np.sqrt(
            (3 - Z1)*(3 + Z1 + 2*Z2)
        )

    else:

        r_isco = 3 + Z2 + np.sqrt(
            (3 - Z1)*(3 + Z1 + 2*Z2)
        )

    return r_isco


# ==========================================================
# FLOW DYNAMICS
# ==========================================================

def calculate_flow_dynamics(a, r_min, r_max, num_points=500):

    r = np.linspace(r_min, r_max, num_points)

    if abs(a) < 1e-10:

        # --------------------------------------------------
        # SCHWARZSCHILD CASE
        # --------------------------------------------------

        r0 = 6.0
        alpha = 0.5
        beta = 0.5

        E = (1 - 2/r0) / np.sqrt(1 - 3/r0)
        l = np.sqrt(r0**2 / (r0 - 3))

        ur_K = np.zeros_like(r)
        Omega_K = np.zeros_like(r)

        mask_out = r >= r0
        mask_in = r < r0

        # Outside ISCO
        ur_K[mask_out] = 0.0

        Omega_K[mask_out] = (
            1 / np.sqrt(r[mask_out]**3)
        )

        # Inside ISCO
        if np.any(mask_in):

            V_eff = (
                (1 - 2/r[mask_in])
                * (1 + l**2 / r[mask_in]**2)
            )

            ur_K[mask_in] = -np.sqrt(
                E**2 - V_eff
            )

            Omega_K[mask_in] = (
                l * (1 - 2/r[mask_in])
                / (E * r[mask_in]**2)
            )

        # Free-fall
        ur_ff = -np.sqrt(2/r)
        Omega_ff = np.zeros_like(r)

        # Sub-Keplerian
        ur_subK = (
            ur_K + (1 - alpha)*(ur_ff - ur_K)
        )

        Omega_subK = (
            Omega_K + (1 - beta)*(Omega_ff - Omega_K)
        )

    else:

        # --------------------------------------------------
        # KERR CASE
        # --------------------------------------------------

        r0 = calculate_isco_radius(a)

        alpha = 0.5
        beta = 0.5

        theta = np.pi/2

        def sigma(r):
            return r**2 + a**2*np.cos(theta)**2

        def delta(r):
            return r**2 - 2*r + a**2

        def A_func(r):
            return (
                (r**2 + a**2)**2
                - a**2*delta(r)*np.sin(theta)**2
            )

        ur_K = np.zeros_like(r)
        Omega_K = np.zeros_like(r)

        mask_out = r >= r0
        mask_in = r < r0

        # Outside ISCO
        ur_K[mask_out] = 0.0

        Omega_K[mask_out] = (
            1 / (r[mask_out]**(3/2) + a)
        )

        # Inside ISCO
        if np.any(mask_in):

            sqrt_r0 = np.sqrt(r0)

            lambda_val = (
                r0**2 - 2*a*sqrt_r0 + a**2
            ) / (
                sqrt_r0*(r0 - 3*sqrt_r0 + 2*a)
            )

            H_vals = (
                2*r[mask_in] - a*lambda_val
            ) / delta(r[mask_in])

            A_vals = A_func(r[mask_in])

            Omega_K[mask_in] = (
                lambda_val + a*H_vals
            ) / (
                A_vals + 2*r[mask_in]*(1 + H_vals)
            )

            ur_K[mask_in] = (
                -np.sqrt(2/(3*r0))
                * np.sqrt(r0/r[mask_in] - 1)
            )

        # Free-fall
        sigma_vals = sigma(r)
        A_vals = A_func(r)

        ur_ff = (
            -np.sqrt(2*r*(r**2 + a**2))
            / sigma_vals
        )

        Omega_ff = (
            2*a*r / A_vals
        )

        # Sub-Keplerian
        ur_subK = (
            ur_K + (1 - alpha)*(ur_ff - ur_K)
        )

        Omega_subK = (
            Omega_K + (1 - beta)*(Omega_ff - Omega_K)
        )

    return (
        r,
        ur_K,
        Omega_K,
        ur_subK,
        Omega_subK,
        ur_ff,
        Omega_ff,
        r0
    )


# ==========================================================
# TICK CONFIGURATION
# ==========================================================

def configure_ticks(ax):

    ax.minorticks_on()

    # Hide minor tick labels on the x-axis
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax.tick_params(
        axis='both',
        which='major',
        direction='in',
        length=7,
        width=1.5,
        top=True,
        right=True
    )

    ax.tick_params(
        axis='both',
        which='minor',
        direction='in',
        length=4,
        width=1.2,
        top=True,
        right=True
    )


# ==========================================================
# LATEX TABLE: SCHWARZSCHILD CASE
# ==========================================================

sample_r = np.array([3.0, 6.0, 10.0])

r_tab, ur_K, Om_K, ur_sub, Om_sub, ur_ff, Om_ff, _ = (
    calculate_flow_dynamics(
        0.0, 2.1, 10.0, num_points=5000
    )
)

print("\n================== LaTeX Table ==================\n")

print(r"\begin{tabular}{lccc}")
print(r"\toprule")

print(
    r"\textbf{Flow Model} & "
    r"\textbf{$r/M=3$} & "
    r"\textbf{$r/M=6$} & "
    r"\textbf{$r/M=10$} \\"
)

print(r"\midrule")

models = [
    ("Keplerian", ur_K, Om_K),
    ("Sub-Keplerian", ur_sub, Om_sub),
    ("Free-fall", ur_ff, Om_ff)
]

for m, ur, Om in models:

    row = m + " & "
    cells = []

    for rr in sample_r:

        i = np.argmin(np.abs(r_tab - rr))

        cells.append(
            r"\begin{tabular}{@{}c@{}}"
            + "\n"
            + rf"$u_r={abs(ur[i]):.3f}$\\"
            + "\n"
            + rf"$\Omega={Om[i]:.3f}$"
            + "\n"
            + r"\end{tabular}"
        )

    row += " & ".join(cells) + r" \\"

    print(row)

    if m != "Free-fall":
        print(r"\midrule")

print(r"\bottomrule")
print(r"\end{tabular}")


# ==========================================================
# FIGURE
# ==========================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 9)
)

colors = {
    'Keplerian': 'blue',
    'Sub-Keplerian': 'green',
    'Free-Fall': 'red'
}


# ==========================================================
# SCHWARZSCHILD: a = 0
# ==========================================================

r1, ur_K1, Omega_K1, ur_subK1, Omega_subK1, ur_ff1, Omega_ff1, r0_1 = (
    calculate_flow_dynamics(0.0, 2.1, 10.0)
)


# ----------------------------------------------------------
# RADIAL VELOCITY
# ----------------------------------------------------------

ax1 = axes[0, 0]

ax1.plot(
    r1, -ur_K1,
    color=colors['Keplerian'],
    lw=2,
    label='Keplerian'
)

ax1.plot(
    r1, -ur_subK1,
    color=colors['Sub-Keplerian'],
    lw=2,
    label='Sub-Keplerian'
)

ax1.plot(
    r1, -ur_ff1,
    color=colors['Free-Fall'],
    lw=2,
    label='Free-Fall'
)

ax1.axvline(
    r0_1,
    color='gray',
    linestyle='--',
    linewidth=1.5,
    label=r'$r_{\rm ISCO}$'
)

ax1.set_xscale('log')
ax1.set_yscale('log')

ax1.set_xlabel(r'$r/M$')
ax1.set_ylabel(r'$-u^r$')

ax1.set_title(r'$a = 0$')

ax1.legend(
    frameon=False,
    fontsize=15,
    loc='best'
)

configure_ticks(ax1)


# ----------------------------------------------------------
# ANGULAR VELOCITY
# ----------------------------------------------------------

ax2 = axes[0, 1]

ax2.plot(
    r1, Omega_K1,
    color=colors['Keplerian'],
    lw=2
)

ax2.plot(
    r1, Omega_subK1,
    color=colors['Sub-Keplerian'],
    lw=2
)

ax2.plot(
    r1, Omega_ff1,
    color=colors['Free-Fall'],
    lw=2
)

ax2.axvline(
    r0_1,
    color='gray',
    linestyle='--',
    linewidth=1.5
)

ax2.set_xscale('log')
ax2.set_yscale('log')

ax2.set_xlabel(r'$r/M$')
ax2.set_ylabel(r'$\Omega$')

ax2.set_title(r'$a = 0$')

configure_ticks(ax2)


# ==========================================================
# KERR: a = 0.9
# ==========================================================

r2, ur_K2, Omega_K2, ur_subK2, Omega_subK2, ur_ff2, Omega_ff2, r0_2 = (
    calculate_flow_dynamics(0.9, 2.1, 10.0)
)


# ----------------------------------------------------------
# RADIAL VELOCITY
# ----------------------------------------------------------

ax3 = axes[1, 0]

ax3.plot(
    r2, -ur_K2,
    color=colors['Keplerian'],
    lw=2
)

ax3.plot(
    r2, -ur_subK2,
    color=colors['Sub-Keplerian'],
    lw=2
)

ax3.plot(
    r2, -ur_ff2,
    color=colors['Free-Fall'],
    lw=2
)

ax3.axvline(
    r0_2,
    color='gray',
    linestyle='--',
    linewidth=1.5
)

ax3.set_xscale('log')
ax3.set_yscale('log')

ax3.set_xlabel(r'$r/M$')
ax3.set_ylabel(r'$-u^r$')

ax3.set_title(r'$a = 0.9$')

configure_ticks(ax3)


# ----------------------------------------------------------
# ANGULAR VELOCITY
# ----------------------------------------------------------

ax4 = axes[1, 1]

ax4.plot(
    r2, Omega_K2,
    color=colors['Keplerian'],
    lw=2
)

ax4.plot(
    r2, Omega_subK2,
    color=colors['Sub-Keplerian'],
    lw=2
)

ax4.plot(
    r2, Omega_ff2,
    color=colors['Free-Fall'],
    lw=2
)

ax4.axvline(
    r0_2,
    color='gray',
    linestyle='--',
    linewidth=1.5
)

ax4.set_xscale('log')
ax4.set_yscale('log')

ax4.set_xlabel(r'$r/M$')
ax4.set_ylabel(r'$\Omega$')

ax4.set_title(r'$a = 0.9$')

configure_ticks(ax4)


# ==========================================================
# LAYOUT AND SAVE
# ==========================================================

plt.tight_layout(pad=2.0)

plt.savefig(
    'JHEP_log_flow.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()
