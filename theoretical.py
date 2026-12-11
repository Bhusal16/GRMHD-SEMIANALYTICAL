import numpy as np
import matplotlib.pyplot as plt

# Set publication-quality style
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# =========================
# ISCO for Kerr black hole
# =========================
def calculate_isco_radius(a):
    Z1 = 1 + (1 - a**2)**(1/3) * ((1 + a)**(1/3) + (1 - a)**(1/3))
    Z2 = np.sqrt(3*a**2 + Z1**2)
    return 3 + Z2 - np.sqrt((3 - Z1)*(3 + Z1 + 2*Z2))

# =========================
# Smooth transition
# =========================
def T_of_r(r, r0, width):
    return 1.0 / (1.0 + np.exp(-(r - r0) / (width * r0)))

# =========================
# Flow dynamics
# =========================
def calculate_flow_dynamics(a, r_min, r_max, alpha, beta, width, n=800):
    r = np.linspace(r_min, r_max, n)

    if abs(a) < 1e-12:
        r0 = 6.0
        E = (1 - 2/r0) / np.sqrt(1 - 3/r0)
        l = np.sqrt(r0**2 / (r0 - 3))

        ur_K = np.zeros_like(r)
        Om_K = np.zeros_like(r)

        out = r >= r0
        inn = r < r0

        Om_K[out] = 1 / np.sqrt(r[out]**3)
        ur_ff = -np.sqrt(2/r)
        Om_ff = np.zeros_like(r)

        if np.any(inn):
            Veff = (1 - 2/r[inn]) * (1 + l**2 / r[inn]**2)
            ur_K[inn] = -np.sqrt(E**2 - Veff)
            Om_K[inn] = l * (1 - 2/r[inn]) / (E * r[inn]**2)

    else:
        r0 = calculate_isco_radius(a)

        def delta(r): return r**2 - 2*r + a**2
        def A(r): return (r**2 + a**2)**2 - a**2 * delta(r)

        ur_K = np.zeros_like(r)
        Om_K = np.zeros_like(r)

        out = r >= r0
        inn = r < r0

        Om_K[out] = 1 / (r[out]**1.5 + a)

        if np.any(inn):
            ur_K[inn] = -np.sqrt(2/(3*r0)) * np.sqrt(r0/r[inn] - 1)

        ur_ff = -np.sqrt(2*r*(r**2 + a**2)) / r**2
        Om_ff = 2*a*r / A(r)

    T = T_of_r(r, r0, width)

    ur = ur_K + (1 - alpha*T) * (ur_ff - ur_K)
    Om = Om_K + (1 - beta*T) * (Om_ff - Om_K)

    return r, ur, Om

# =========================
# PARAMETERS for theoretical curves
# =========================
alpha = beta = 0.99
w = 1

spins = [0.0, 0.5, 0.9]
spin_labels = ['Spin 0', 'Spin 0.5', 'Spin 0.9']
colors = ['red', 'green', 'blue']
line_styles = ['-', '--', ':']

# =========================
# Create single plot with three theoretical lines
# =========================
fig, ax = plt.subplots(figsize=(8, 6))

for spin, label, color, ls in zip(spins, spin_labels, colors, line_styles):
    # Calculate theoretical curve
    if spin == 0.0:
        rmin = 2.1
    else:
        rmin = 1.1
    
    r, ur, Om = calculate_flow_dynamics(
        spin, rmin, 100,
        alpha=alpha, beta=beta, width=w
    )
    
    # Plot theoretical curve
    ax.loglog(r, -ur, linestyle=ls, linewidth=2, color=color, 
              label=f'{label}')

# Axis limits
ax.set_xlim(1, 100)
ax.set_ylim(1e-3, 1e0)

# Labels and title
ax.set_xlabel(r'$r/M$', fontsize=14)
ax.set_ylabel(r'$-u^r$', fontsize=14)
ax.set_title('Radial Velocity Profile Comparison', fontsize=14, fontweight='bold')

# Add legend with frame
ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')

# Remove grid
ax.grid(False)

# Add minor ticks for better readability
ax.xaxis.set_tick_params(which='both', direction='in')
ax.yaxis.set_tick_params(which='both', direction='in')

# Adjust layout
plt.tight_layout()

# Save as high-resolution images
plt.savefig('radial_velocity_theoretical_only.png', format='png', dpi=300, transparent=False)
plt.savefig('radial_velocity_theoretical_only.pdf', format='pdf', dpi=300)

plt.show()
