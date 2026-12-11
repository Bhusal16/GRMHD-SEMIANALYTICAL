import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# ============================================================
# JHEP-style plotting
# ============================================================
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',

    # Font sizes
    'font.size': 16,          # Base font size
    'axes.labelsize': 18,     # x- and y-axis labels
    'axes.titlesize': 18,     # Title size
    'xtick.labelsize': 16,    # x-axis tick labels
    'ytick.labelsize': 16,    # y-axis tick labels
    'legend.fontsize': 15,    # Legend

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
# Your Data
# ============================================================
x = [1.3496, 1.3984, 1.4546, 1.5372, 1.6054, 1.6766, 1.7509, 1.8071, 1.8872, 1.9709,
     2.0502, 2.1411, 2.2449, 2.3445, 2.4388, 2.5369, 2.6494, 2.7888, 2.8896, 3.0297,
     3.1516, 3.2914, 3.4509, 3.5756, 3.7489, 3.8844, 4.0407, 4.2199, 4.3897, 4.6025,
     4.7877, 4.9607, 5.1603, 5.3891, 5.6060, 5.8315, 6.1627, 6.4869, 6.8283, 7.1876,
     7.5063, 7.8392, 8.2192, 8.6176, 9.1429, 9.4360, 9.8157, 10.0905, 10.4140, 10.6634,
     10.8758, 11.2689, 11.6762, 11.9558, 12.3879, 12.9884, 13.4578, 13.9442, 14.3912,
     14.7941, 15.4502, 15.9456, 16.5871, 17.1189, 17.7376, 18.1624, 18.6709, 19.4222,
     20.1241, 20.7693, 21.6049, 22.4742, 23.1948, 23.8442, 24.4152, 24.9016]

y = [0.8763, 0.9059, 0.9262, 0.9645, 0.9897, 1.0044, 1.0231, 1.0383, 1.0576, 1.0772,
     1.0932, 1.1135, 1.1384, 1.1596, 1.1812, 1.1987, 1.2210, 1.2437, 1.2621, 1.2856,
     1.3047, 1.3240, 1.3536, 1.3788, 1.4044, 1.4253, 1.4464, 1.4788, 1.5007, 1.5342,
     1.5570, 1.5860, 1.6155, 1.6394, 1.6761, 1.7136, 1.7584, 1.8043, 1.8446, 1.8998,
     1.9495, 1.9931, 2.0680, 2.1299, 2.2017, 2.2677, 2.3356, 2.3791, 2.4233, 2.4776,
     2.5237, 2.5897, 2.6476, 2.7069, 2.7471, 2.8085, 2.8502, 2.8925, 2.9354, 2.9680,
     3.0232, 3.0681, 3.1367, 3.1833, 3.2306, 3.2786, 3.3519, 3.4269, 3.4906, 3.5294,
     3.6217, 3.6754, 3.7716, 3.8276, 3.8988, 3.9422]

# ============================================================
# Smooth interpolation for original data
# ============================================================
x_smooth = np.logspace(np.log10(min(x)), np.log10(max(x)), 300)
y_smooth = np.interp(x_smooth, x, y)

# ============================================================
# Theoretical Angular Momentum for spin a=0.9
# ============================================================
def calculate_isco_radius(a):
    a = np.clip(a, -0.999, 0.999)
    
    Z1 = 1 + (1 - a**2)**(1/3) * ((1 + a)**(1/3) + (1 - a)**(1/3))
    Z2 = np.sqrt(3*a**2 + Z1**2)
    
    if a >= 0:
        return 3 + Z2 - np.sqrt((3 - Z1)*(3 + Z1 + 2*Z2))
    else:
        return 3 + Z2 + np.sqrt((3 - Z1)*(3 + Z1 + 2*Z2))

def T_of_r(r, r0, width=1):
    return 1.0 / (1.0 + np.exp(-(r - r0)/(width*r0)))

def calculate_flow(a, r_min, r_max, alpha=0.95, beta=0.95, N=300):
    r = np.linspace(r_min, r_max, N)
    r0 = calculate_isco_radius(a)
    ur_ff = -np.sqrt(2.0/r)
    Omega_ff = np.zeros_like(r)
    Omega_K = 1.0 / np.sqrt(r**3)
    ur_K = np.zeros_like(r)
    T = T_of_r(r, r0)
    Omega = Omega_K + (1 - beta*T) * (Omega_ff - Omega_K)
    return r, r0, Omega

# ============================================================
# Theoretical calculation for spin a = 0.9
# ============================================================
a = 0.937
r_th, r0_th, Omega_th = calculate_flow(a, 2.1, 25)
l_th = r_th**2 * Omega_th  # Specific angular momentum

# ============================================================
# Plot
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5))

# Theoretical angular momentum
ax.loglog(r_th, l_th, 
          color='black', lw=2, 
          linestyle='-', 
          label='Model')
          
# Data (smooth line)
ax.loglog(x_smooth, y_smooth, 
          color='black', lw=2, 
          linestyle=':', 
          label='Simulation')

# ISCO vertical line
ax.axvline(x=r0_th, color='gray', linestyle='--', linewidth=1.2, alpha=0.7, label='ISCO')

# ============================================================
# Labels & formatting
# ============================================================
ax.set_xlabel(r'$r/M$')
ax.set_ylabel(r'$l$')

ax.set_xlim(1, 25)
ax.set_ylim(0.5, 10)


ax.legend()
ax.minorticks_on()

plt.tight_layout()
plt.savefig('JHEP_angular_momentum_spin_09.png', dpi=250, bbox_inches='tight')
plt.show()

# ============================================================
# ISCO print
# ============================================================
print(f"ISCO radius for a = {a}: {r0_th:.4f} r_g")

# ============================================================
# STATISTICS CALCULATION
# ============================================================
# Convert simulation data to numpy arrays
x_sim = np.array(x)
y_sim = np.array(y)

# Interpolate model angular momentum onto simulation radial points
interp = interp1d(r_th, l_th, kind='linear', fill_value='extrapolate')
l_model_at_sim = interp(x_sim)

# Mask points within model range
mask = (x_sim >= r_th[0]) & (x_sim <= r_th[-1])
x_trim = x_sim[mask]
y_trim = y_sim[mask]
l_trim = l_model_at_sim[mask]

# Residuals
residual = y_trim - l_trim

# MAE and RMSE
mae = np.mean(np.abs(residual))
rmse = np.sqrt(np.mean(residual**2))

# Factor by which model and simulation differ (symmetrised)
factor_each = np.maximum(np.abs(l_trim) / (np.abs(y_trim) + 1e-10), 
                        np.abs(y_trim) / (np.abs(l_trim) + 1e-10))
avg_factor = np.mean(factor_each)

# R-squared
tss = np.sum((y_trim - np.mean(y_trim))**2)
r2 = 1 - np.sum(residual**2) / tss if tss != 0 else np.nan

# Log‑scale statistics
log_res = np.log10(y_trim) - np.log10(l_trim)
rmse_log = np.sqrt(np.mean(log_res**2))
mae_log = np.mean(np.abs(log_res))

# Mean relative error
rel_error = np.abs(residual / y_trim)
mean_rel_error = np.mean(rel_error)

# ============================================================
# Print Statistics
# ============================================================
print("\n" + "=" * 60)
print(f"STATISTICS: Spin a = {a:+.1f} (Angular Momentum)")
print("=" * 60)
print(f"Points used (masked): {len(x_trim)} / {len(x_sim)}")
print(f"MAE              = {mae:.5f}")
print(f"RMSE             = {rmse:.5f}")
print(f"R²               = {r2:.5f}")
print(f"Average Factor   = {avg_factor:.3f}")
print(f"Mean Rel. Error  = {mean_rel_error:.5f}")
print(f"MAE (log10)      = {mae_log:.5f}")
print(f"RMSE (log10)     = {rmse_log:.5f}")

if avg_factor <= 1.5:
    print("\nAgreement: within a factor of ~1.5")
else:
    print(f"\nAgreement: within a factor of ~{avg_factor:.2f}")
print("=" * 60)
