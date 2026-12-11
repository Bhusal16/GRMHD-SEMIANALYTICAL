
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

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

    # Tick length and width
    'xtick.major.size': 7,
    'ytick.major.size': 7,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,

    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'xtick.minor.width': 1.2,
    'ytick.minor.width': 1.2,

    'legend.frameon': False
})


# ============================================================
# ISCO for Kerr black hole
# ============================================================
def calculate_isco_radius(a):

    Z1 = 1 + (1 - a**2)**(1/3) * (
        (1 + a)**(1/3) + (1 - a)**(1/3)
    )

    Z2 = np.sqrt(3*a**2 + Z1**2)

    return 3 + Z2 - np.sqrt(
        (3 - Z1)*(3 + Z1 + 2*Z2)
    )


# ============================================================
# Smooth transition function
# ============================================================
def T_of_r(r, r0, width):

    return 1.0 / (
        1.0 + np.exp(-(r - r0) / (width * r0))
    )


# ============================================================
# Flow dynamics model
# ============================================================
def calculate_flow_dynamics(a, r_min, r_max,
                            alpha, beta, width,
                            n=800):

    r = np.logspace(
        np.log10(r_min),
        np.log10(r_max),
        n
    )

    ur_K = np.zeros_like(r)
    Om_K = np.zeros_like(r)

    # Newtonian-like free-fall
    ur_ff = -np.sqrt(2/r)

    # Free-fall angular velocity
    Om_ff = np.zeros_like(r)


    # ========================================================
    # SCHWARZSCHILD BLACK HOLE
    # ========================================================
    if abs(a) < 1e-12:

        r0 = 6.0

        E = (1 - 2/r0) / np.sqrt(1 - 3/r0)
        l = np.sqrt(r0**2 / (r0 - 3))

        out = r >= r0
        inn = r < r0

        # Outside ISCO: Keplerian angular velocity
        Om_K[out] = 1 / np.sqrt(r[out]**3)

        if np.any(inn):

            r_inn = r[inn]

            # Radial velocity inside ISCO
            Veff = (
                (1 - 2/r_inn)
                * (1 + l**2 / r_inn**2)
            )

            ur_K[inn] = -np.sqrt(E**2 - Veff)

            # Angular velocity inside ISCO
            Om_K[inn] = (
                l * (1 - 2/r_inn)
                / (E * r_inn**2)
            )


    # ========================================================
    # KERR BLACK HOLE
    # ========================================================
    else:

        r0 = calculate_isco_radius(a)

        def delta(r):
            return r**2 - 2*r + a**2

        def A(r):
            return (
                (r**2 + a**2)**2
                - a**2 * delta(r)
            )

        out = r >= r0
        inn = r < r0

        # Outside ISCO: Keplerian angular velocity
        Om_K[out] = 1 / (
            r[out]**1.5 + a
        )

        if np.any(inn):

            r_inn = r[inn]

            # Radial velocity inside ISCO
            ur_K[inn] = (
                -np.sqrt(2/(3*r0))
                * (r0/r_inn - 1)**1.5
            )

            # Conserved angular momentum at ISCO
            l_isco = r0**2 / (
                r0**(3/2) + a
            )

            # Angular velocity inside ISCO
            Om_K[inn] = l_isco / r_inn**2

        # Kerr free-fall radial velocity
        ur_ff = (
            -np.sqrt(2*r*(r**2 + a**2))
            / r**2
        )

        # Kerr free-fall angular velocity
        Om_ff = 2*a*r / A(r)


    # ========================================================
    # SMOOTH SUB-KEPLERIAN TRANSITION
    # ========================================================
    T = T_of_r(r, r0, width)

    # Radial velocity
    ur = ur_K + (1 - alpha*T) * (ur_ff - ur_K)

    # Angular velocity
    Om = Om_K + (1 - beta*T) * (Om_ff - Om_K)

    return r, ur, Om, r0


# ============================================================
# PARAMETERS
# ============================================================
alpha_beta_cases = [0.95, 0.5, 0.0]

widths = [0.1, 0.5, 1.0]

colors = ['black', 'blue', 'red']

spins = [0.0, 0.9]


# ============================================================
# MAIN LOOP
# ============================================================
for a in spins:

    rmin = 2.1 if a == 0.0 else 1.1

    fig, axes = plt.subplots(
        3, 2,
        figsize=(10, 11),
        sharex=True
    )

    for i, ab in enumerate(alpha_beta_cases):

        # ====================================================
        # RADIAL VELOCITY
        # ====================================================
        ax = axes[i, 0]

        for j, w in enumerate(widths):

            r, ur, Om, r0 = calculate_flow_dynamics(
                a, rmin, 100,
                alpha=ab,
                beta=ab,
                width=w
            )

            ax.plot(
                r, -ur,
                lw=2,
                color=colors[j],
                label=fr'$w={w}$'
            )

        # ISCO line
        ax.axvline(
            r0,
            color='gray',
            linestyle='--',
            linewidth=1.5,
            label=r'$r_{\rm ISCO}$' if i == 0 else None
        )

        ax.set_xscale('log')
        ax.set_yscale('log')

        ax.set_ylabel(r'$-u^r$')

        ax.set_title(
            fr'$\alpha=\beta={ab}$'
        )

        ax.set_xlim(rmin, 1e2)
        ax.set_ylim(1e-3, 1e1)

        ax.minorticks_on()


        # ====================================================
        # ANGULAR VELOCITY
        # ====================================================
        ax = axes[i, 1]

        for j, w in enumerate(widths):

            r, ur, Om, r0 = calculate_flow_dynamics(
                a, rmin, 100,
                alpha=ab,
                beta=ab,
                width=w
            )

            ax.plot(
                r, Om,
                lw=2,
                color=colors[j]
            )

        # ISCO line
        ax.axvline(
            r0,
            color='gray',
            linestyle='--',
            linewidth=1.5
        )

        ax.set_xscale('log')
        ax.set_yscale('log')

        ax.set_ylabel(r'$\Omega$')

        ax.set_xlim(rmin, 1e1)
        ax.set_ylim(1e-3, 1e1)

        ax.xaxis.set_minor_formatter(
            NullFormatter()
        )

        # Legend only once
        if i == 0:

            axes[0, 0].legend(
                frameon=False,
                fontsize=10
            )


    # ========================================================
    # BOTTOM LABELS
    # ========================================================
    axes[-1, 0].set_xlabel(r'$r/M$')
    axes[-1, 1].set_xlabel(r'$r/M$')


    # ========================================================
    # SAVE FIGURE
    # ========================================================
    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(
        f"JHEP_subKeplerian_spin_{a}.png",
        dpi=250,
        bbox_inches='tight'
    )

    plt.show()

