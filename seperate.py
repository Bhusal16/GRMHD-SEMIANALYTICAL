import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size': 16,
    'axes.labelsize': 18,
    'axes.titlesize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 15,
    'axes.linewidth': 1.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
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
# ISCO for Kerr black hole (prograde vs retrograde)
# ============================================================
def calculate_isco_radius(a):
    a_abs = abs(a)
    Z1 = 1 + (1 - a_abs**2)**(1/3) * ((1 + a_abs)**(1/3) + (1 - a_abs)**(1/3))
    Z2 = np.sqrt(3 * a_abs**2 + Z1**2)
    sqrt_term = np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))
    if a >= 0:
        return 3 + Z2 - sqrt_term   # prograde
    else:
        return 3 + Z2 + sqrt_term   # retrograde

# ============================================================
# Smooth transition function
# ============================================================
def T_of_r(r, r0, width):
    return 1.0 / (1.0 + np.exp(-(r - r0) / (width * r0)))

# ============================================================
# PROGRADE MODEL (from angular_stat_positive.py)
# - used for a >= 0 (including a = 0)
# ============================================================
def calculate_omega_prograde(a, r_min, r_max, alpha, beta, width, n=800):
    r = np.linspace(r_min, r_max, n)

    # Schwarzschild case (a = 0)
    if abs(a) < 1e-12:
        r0 = 6.0
        E = (1 - 2/r0) / np.sqrt(1 - 3/r0)
        l = np.sqrt(r0**2 / (r0 - 3))

        Om_K = np.zeros_like(r)
        out = r >= r0
        inn = r < r0

        Om_K[out] = 1 / np.sqrt(r[out]**3)
        if np.any(inn):
            Om_K[inn] = l * (1 - 2/r[inn]) / (E * r[inn]**2)

        Om_ff = np.zeros_like(r)   # no frame dragging

    else:
        # Kerr prograde
        r0 = calculate_isco_radius(a)
        delta = lambda r: r**2 - 2*r + a**2
        A = lambda r: (r**2 + a**2)**2 - a**2 * delta(r)

        # Keplerian angular velocity outside ISCO
        Om_K_out = 1.0 / (r**1.5 + a)
        l_isco = r0**2 / (r0**1.5 + a)          # specific angular momentum at ISCO

        # Inside ISCO: conserved angular momentum
        Om_K_in = l_isco / r**2

        # Build Om_K
        Om_K = np.where(r >= r0, Om_K_out, Om_K_in)

        # Free‑fall angular frequency
        Om_ff = 2 * a * r / A(r)

    # Smooth transition
    T = T_of_r(r, r0, width)
    Om = Om_K + (1 - T * beta ) * (Om_ff - Om_K)

    return r, Om

# ============================================================
# RETROGRADE MODEL (EXACT from angular_m_with_stat.py)
# - used for a < 0; we pass a_abs = -a (positive) into the formula
# ============================================================
def calculate_flow_dynamics(a, r_min, r_max, alpha, beta, width, n=800):
    """
    This is the exact function from angular_m_with_stat.py.
    It expects a > 0 and returns (r, ur, Om).
    We will call it with a_abs = abs(spin) for retrograde cases.
    """
    r = np.linspace(r_min, r_max, n)

    r0 = calculate_isco_radius(a)   # note: a is positive here

    def delta(r): return r**2 - 2*r + a**2
    def A(r): return (r**2 + a**2)**2 - a**2 * delta(r)

    ur_K = np.zeros_like(r)
    Om_K = np.zeros_like(r)

    out = r >= r0
    inn = r < r0

    # Keplerian region
    Om_K[out] = 1 / (r[out]**1.5 + a)

    # plunging region
    if np.any(inn):
        ur_K[inn] = -np.sqrt(2/(3*r0)) * np.sqrt(r0/r[inn] - 1)

    # free-fall
    ur_ff = -np.sqrt(2*r*(r**2 + a**2)) / r**2
    Om_ff = 2*a*r / A(r)

    # transition
    T = T_of_r(r, r0, width)

    ur = ur_K + (1 - T * alpha) * (ur_ff - ur_K)
    Om = Om_K + (1 - T * beta) * (Om_ff - Om_K)

    return r, ur, Om

# ============================================================
# SIMULATION DATA (from angular_stat_positive.py, corrected)
# ============================================================
data_pro_09 = [
    (1.4418, 0.3134),(1.6048, 0.2776),(1.8347, 0.2298),(2.1353, 0.1852),
    (2.4851, 0.1492),(2.9182, 0.1186),(3.5513, 0.0882),(4.2833, 0.0664),
    (5.0749, 0.0514),(6.5740, 0.0348),(8.7470, 0.0229),(11.8480, 0.0149),
    (15.6242, 0.0103),(21.9324, 0.0065),(31.3418, 0.0041),(48.5340, 0.0023),
    (73.1714, 0.0014),(92.2818, 0.0010)
]

data_pro_05 = [
    (1.8845, 0.1358),(2.0975, 0.1219),(2.3139, 0.1124),(2.7171, 0.0969),
    (3.0787, 0.0858),(3.6153, 0.0720),(4.2453, 0.0596),(5.1204, 0.0474),
    (6.5156, 0.0348),(7.8587, 0.0269),(10.0896, 0.0192),(14.5476, 0.0118),
    (19.7049, 0.0079),(27.9085, 0.0048),(40.9641, 0.0029),(61.7586, 0.0018),
    (90.6493, 0.0011)
]

data_ret_05 = [
    (1.8677, 0.1340),(1.8845, 0.1023),(1.8845, 0.1155),(1.9014, 0.0931),
    (1.9014, 0.0847),(1.9184, 0.0770),(1.9184, 0.0701),(1.9184, 0.0629),
    (1.9184, 0.0565),(1.9356, 0.0507),(1.9356, 0.0455),(1.9530, 0.0409),
    (1.9530, 0.0367),(1.9530, 0.0329),(1.9530, 0.0292),(1.9705, 0.0262),
    (1.9705, 0.0220),(1.9705, 0.0182),(1.9705, 0.0161),(1.9705, 0.0133),
    (1.9882, 0.0115),(2.0060, 0.0102),(2.0421, 0.0120),(2.0421, 0.0139),
    (2.0604, 0.0168),(2.0604, 0.0189),(2.0604, 0.0217),(2.0604, 0.0251),
    (2.0975, 0.0284),(2.0975, 0.0312),(2.0975, 0.0348),(2.1353, 0.0382),
    (2.1353, 0.0426),(2.1932, 0.0474),(2.2729, 0.0500),(2.3767, 0.0480),
    (2.4412, 0.0443),(2.5299, 0.0403),(2.5985, 0.0372),(2.6453, 0.0334),
    (2.7171, 0.0300),(2.7415, 0.0276),(2.8159, 0.0248),(2.8666, 0.0229),
    (2.9182, 0.0208),(2.9182, 0.0184),(2.9708, 0.0161),(2.9974, 0.0145),
    (3.0243, 0.0132),(3.0514, 0.0118),(3.1063, 0.0109),(3.1906, 0.0102),
    (3.3066, 0.0110),(3.3963, 0.0118),(3.4575, 0.0130),(3.5513, 0.0143),
    (3.6153, 0.0153),(3.6804, 0.0165),(3.7802, 0.0177),(3.9176, 0.0189),
    (4.0239, 0.0205),(4.1702, 0.0220),(4.3217, 0.0232),(4.5595, 0.0245),
    (4.6832, 0.0251),(4.8534, 0.0255),(5.1204, 0.0265),(5.4993, 0.0265),
    (5.9593, 0.0255),(6.6329, 0.0248),(7.1238, 0.0238),(7.6510, 0.0229),
    (8.1443, 0.0217),(8.5923, 0.0205),(9.0649, 0.0197),(9.5636, 0.0187),
    (10.1801, 0.0177),(10.8364, 0.0165),(11.4325, 0.0155),(12.0613, 0.0147),
    (12.7248, 0.0135),(13.3055, 0.0128),(13.9127, 0.0123),(14.5476, 0.0115),
    (15.4854, 0.0106),(16.6315, 0.0098),(17.8623, 0.0087),(19.1843, 0.0078),
    (20.2396, 0.0073),(21.1632, 0.0069),(22.5275, 0.0063),(23.5555, 0.0059),
    (24.6305, 0.0057),(25.7545, 0.0054),(27.4148, 0.0050),(28.9228, 0.0047),
    (30.2427, 0.0045),(32.1923, 0.0041),(33.6614, 0.0039),(35.5130, 0.0036),
    (37.1336, 0.0033),(38.4832, 0.0031),(40.9641, 0.0030),(43.2174, 0.0028),
    (46.0035, 0.0026),(48.5340, 0.0025),(51.6628, 0.0023),(54.0204, 0.0022),
    (56.9920, 0.0020),(59.5928, 0.0020),(62.3123, 0.0019),(64.5769, 0.0018),
    (68.1292, 0.0017),(71.8769, 0.0015),(74.4892, 0.0014),(77.8884, 0.0013),
    (82.1729, 0.0013),(85.9228, 0.0012),(89.0456, 0.0011),(93.1091, 0.0010)
]

data_ret_09 = [
    (1.4418, 0.3092),(1.4942, 0.2630),(1.5348, 0.2237),(1.5624, 0.2035),
    (1.6048, 0.1754),(1.6337, 0.1554),(1.6631, 0.1395),(1.6931, 0.1219),
    (1.7083, 0.1094),(1.7236, 0.0956),(1.7546, 0.0847),(1.7862, 0.0730),
    (1.8022, 0.0655),(1.8184, 0.0580),(1.8347, 0.0528),(1.8512, 0.0455),
    (1.8677, 0.0403),(1.8845, 0.0343),(1.9014, 0.0308),(1.9356, 0.0262),
    (1.9356, 0.0229),(2.0240, 0.0251),(2.0421, 0.0280),(2.0604, 0.0312),
    (2.0789, 0.0352),(2.0975, 0.0382),(2.1163, 0.0437),(2.1737, 0.0500),
    (2.2528, 0.0557),(2.3346, 0.0604),(2.4630, 0.0613),(2.5754, 0.0588),
    (2.7171, 0.0542),(2.8159, 0.0487),(2.9182, 0.0431),(2.9708, 0.0387),
    (3.0787, 0.0343),(3.1623, 0.0300),(3.2481, 0.0255),(3.2772, 0.0232),
    (3.3661, 0.0200),(3.4268, 0.0182),(3.4885, 0.0168),(3.6804, 0.0170),
    (3.8483, 0.0179),(4.0600, 0.0197),(4.2833, 0.0214),(4.5595, 0.0232),
    (4.8534, 0.0248),(5.2126, 0.0251),(5.5984, 0.0262),(6.1759, 0.0262),
    (6.7524, 0.0255),(7.3171, 0.0241),(7.8587, 0.0229),(8.7470, 0.0211),
    (9.3944, 0.0200),(10.4563, 0.0182),(11.3309, 0.0165),(12.0613, 0.0153),
    (12.8389, 0.0143),(13.5451, 0.0133),(14.5476, 0.0121),(15.3478, 0.0112),
    (16.4837, 0.0102),(17.3904, 0.0096),(18.1840, 0.0090),(19.1843, 0.0084),
    (20.2396, 0.0078),(21.5443, 0.0072),(22.7295, 0.0067),(23.9798, 0.0061),
    (25.7545, 0.0056),(27.1712, 0.0052),(28.6658, 0.0048),(30.5138, 0.0044),
    (31.9063, 0.0041),(33.3623, 0.0039),(35.8314, 0.0035),(38.1413, 0.0033),
    (41.3313, 0.0030),(43.2174, 0.0028),(47.6754, 0.0026),(53.0648, 0.0023),
    (56.4856, 0.0021),(60.6661, 0.0019),(64.0032, 0.0018),(68.7400, 0.0016),
    (73.1714, 0.0015),(78.5867, 0.0013),(82.9096, 0.0012),(87.4703, 0.0011),
    (92.2818, 0.0011),(94.7860, 0.0010)
]

data_0 = [
    (2.0240, 0.0010),(2.0421, 0.0011),(2.0604, 0.0023),(2.0789, 0.0034),
    (2.1353, 0.0063),(2.2129, 0.0098),(2.2933, 0.0139),(2.3767, 0.0175),
    (2.4630, 0.0200),(2.5754, 0.0229),(2.7415, 0.0273),(2.9182, 0.0292),
    (3.2772, 0.0329),(3.8483, 0.0348),(5.1204, 0.0325),(7.2521, 0.0241),
    (10.1801, 0.0170),(15.0763, 0.0103),(25.0741, 0.0053),(40.9641, 0.0028),
    (62.8709, 0.0018),(92.2818, 0.0010)
]

simulation_data = {
    0.9: data_pro_09,
    0.5: data_pro_05,
    0.0: data_0,
    -0.5: data_ret_05,
    -0.9: data_ret_09
}

# ============================================================
# MAIN LOOP: PLOT AND STATISTICS FOR EACH SPIN
# ============================================================
spins = [-0.9, -0.5, 0.0, 0.5, 0.9]

all_mae = []
all_rmse = []
all_avg_factor = []

for spin in spins:
    fig, ax = plt.subplots(figsize=(6, 5))

    # ----- Select model and parameters -----
    if spin >= 0:
        # Prograde / Schwarzschild: use angular_stat_positive.py model
        alpha = 0.97
        beta = 0.97
        w = 1.0
        r_min = 1.0
        r, Om = calculate_omega_prograde(spin, r_min, 100, alpha, beta, w)
    else:
        # Retrograde: use exact angular_m_with_stat.py model
        # The function expects positive a, so pass abs(spin)
        alpha_ret = 0.95
        beta_ret = 0.95
        w_ret = 1.0
        r_min = 1.0
        r, _, Om = calculate_flow_dynamics(abs(spin), r_min, 100, alpha_ret, beta_ret, w_ret)

    # ----- Theory curve (solid black) -----
    ax.loglog(r, Om, color='black', lw=2, label='Model')

    # ----- Simulation data (dashed black) -----
    data = simulation_data[spin]
    data = sorted(data, key=lambda x: x[0])
    x_sim = [p[0] for p in data]
    y_sim = [p[1] for p in data]
    ax.loglog(x_sim, y_sim, linestyle='--', color='black', lw=2, label='Simulation')

    # ----- ISCO vertical line -----
    r_isco = calculate_isco_radius(spin)   # spin is negative for retrograde, gives correct retrograde ISCO
    ax.axvline(x=r_isco, color='gray', linestyle=':', lw=1.5, label='ISCO')

    # ----- Labels and limits -----
    ax.set_xlabel(r'$r/M$')
    ax.set_ylabel(r'$\Omega$')
    ax.set_xlim(1, 100)
    ax.set_ylim(1e-3, 1e0)

    if spin < 0:
        ax.set_title(rf'$a = {spin}$')
    else:
        ax.set_title(rf'$a = {spin}$')

    ax.legend()
    ax.minorticks_on()

    plt.tight_layout()
    plt.savefig(f'omega_spin_{spin}.png', dpi=250)
    plt.show()

    # ----- Statistics -----
    r_sim = np.array(x_sim)
    om_sim = np.array(y_sim)
    om_model = np.interp(r_sim, r, Om)

    residual = om_model - om_sim

    mae = np.mean(np.abs(residual))
    rmse = np.sqrt(np.mean(residual**2))

    # Factor by which model and simulation differ (symmetrised)
    factor_each = np.maximum(np.abs(om_model) / (np.abs(om_sim) + 1e-10),
                             np.abs(om_sim) / (np.abs(om_model) + 1e-10))
    avg_factor_spin = np.mean(factor_each)

    all_mae.append(mae)
    all_rmse.append(rmse)
    all_avg_factor.append(avg_factor_spin)

    print("=" * 60)
    print(f"Spin a = {spin:+.1f}")
    print(f"MAE              = {mae:.5f}")
    print(f"RMSE             = {rmse:.5f}")
    print(f"Average Factor   = {avg_factor_spin:.3f}")
    if avg_factor_spin <= 1.5:
        print("Agreement: within a factor of ~1.5")
    else:
        print(f"Agreement: within a factor of ~{avg_factor_spin:.2f}")
    print("=" * 60)

# ============================================================
# SUMMARY OVER ALL SPINS
# ============================================================
print("\n")
print("=" * 70)
print("AVERAGE OVER ALL SPINS (Omega)")
print("=" * 70)

avg_mae = np.mean(all_mae)
avg_rmse = np.mean(all_rmse)
avg_avg_factor = np.mean(all_avg_factor)

print(f"Average MAE                         = {avg_mae:.5f}")
print(f"Average RMSE                        = {avg_rmse:.5f}")
print(f"Average of Per-Spin Average Factors = {avg_avg_factor:.3f}")

if avg_avg_factor <= 1.5:
    print("\nOverall agreement: within a factor of ~1.5.")
else:
    print(f"\nOverall agreement: within a factor of ~{avg_avg_factor:.2f}.")
