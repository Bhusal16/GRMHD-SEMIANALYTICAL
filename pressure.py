import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# JHEP-style plotting
# ============================================================
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 12,
    'axes.linewidth': 1.2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'legend.frameon': False
})

# ============================================================
# Given Data
# ============================================================
x = np.array([3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600])
y = np.array([0.018, 0.015, 0.0125, 0.010, 0.0075, 0.0055, 0.0035, 0.0024, 0.0015, 0.00105,
              0.00075, 0.00048, 0.00025, 0.00011, 5.5e-05, 3.0e-05, 1.6e-05, 7.5e-06,
              3.5e-06, 1.8e-06])

# ============================================================
# ISCO for Kerr black hole
# ============================================================
def calculate_isco_radius(a):
    a = np.clip(a, -0.999, 0.999)
    
    if abs(a) < 1e-12:
        return 6.0
    
    Z1 = 1 + (1 - a**2)**(1/3) * ((1 + a)**(1/3) + (1 - a)**(1/3))
    Z2 = np.sqrt(3*a**2 + Z1**2)
    
    return 3 + Z2 - np.sqrt((3 - Z1)*(3 + Z1 + 2*Z2))

# ============================================================
# Transition Function
# ============================================================
def T_of_r(r, r0, width=1):
    return 1.0 / (1.0 + np.exp(-(r - r0) / (width * r0)))

# ============================================================
# Relativistic correction
# ============================================================
def relativistic_factor(r, a):
    delta = r**2 - 2*r + a**2
    return delta / (r**2 + a**2)

# ============================================================
# Flow dynamics
# ============================================================
def calculate_flow_dynamics(a, r_min, r_max, alpha, beta, width, n=800):
    r = np.linspace(r_min, r_max, n)
    
    if abs(a) < 1e-12:
        r0 = 6.0
        ur_ff = -np.sqrt(2/r)
    else:
        r0 = calculate_isco_radius(a)
        ur_ff = -np.sqrt(2*(r**2 + a**2)/(r**3))
    
    T = T_of_r(r, r0, width)
    
    ur_K = np.zeros_like(r)
    mask = r > r0
    ur_K[mask] = -0.01
    
    ur = ur_K + (1 - alpha*T) * (ur_ff - ur_K)
    
    rel_factor = relativistic_factor(r, a)
    ur = ur * np.sqrt(rel_factor.clip(0.01, 1.0))
    
    return r, ur, r0

# ============================================================
# ADAF Pressure
# ============================================================
def pressure_ADAF(r, ur, mdot=1):
    ur_safe = np.abs(ur) + 1e-8
    P = mdot / (4 * np.pi * r**3 * ur_safe)
    return np.maximum(P, 1e-12)

# ============================================================
# Parameters
# ============================================================
alpha = 0.9
beta = 0.9
w = 1.0
mdot = 11

spin = 0.0

# ============================================================
# Plot
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))

rmin = 3.0
rmax = 600.0

# Model
r, ur, r0 = calculate_flow_dynamics(spin, rmin, rmax, alpha, beta, w)
P = pressure_ADAF(r, ur, mdot)

ax.loglog(r, P,
          color='black', lw=2,
          linestyle='-',
          label='Model')

# Data (dotted)
ax.loglog(x, y,
          color='black', lw=2,
          linestyle=':',
          label='Data')

# ============================================================
# Labels & formatting
# ============================================================
ax.set_xlabel(r'$r/M$')
ax.set_ylabel(r'$P$')

ax.set_xlim(3, 100)

ax.set_title(r'$a = 0$')

ax.legend()
ax.minorticks_on()

plt.tight_layout()
plt.savefig('JHEP_pressure_spin_0.png', dpi=250, bbox_inches='tight')
plt.show()

# ============================================================
# ISCO print
# ============================================================
print(f"ISCO radius for a = {spin}: {r0:.3f} r_g")
