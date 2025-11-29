import numpy as np
import itertools

# For |Φ+⟩, find optimal angles
# E(a,b) = cos(2(θ_a - θ_b))

# Try standard optimal CHSH angles
configs = [
    ('Standard 1', 0, np.pi/4, np.pi/8, -np.pi/8),
    ('Standard 2', 0, np.pi/2, np.pi/4, -np.pi/4),
    ('Shifted', 0, np.pi/4, 0, np.pi/2),
]

for name, theta_a0, theta_a1, theta_b0, theta_b1 in configs:
    E_00 = np.cos(2*(theta_a0 - theta_b0))
    E_01 = np.cos(2*(theta_a0 - theta_b1))
    E_10 = np.cos(2*(theta_a1 - theta_b0))
    E_11 = np.cos(2*(theta_a1 - theta_b1))

    # Try all valid CHSH sign combinations
    best_S = 0
    for signs in itertools.product([-1, 1], repeat=4):
        if signs[0] * signs[1] * signs[2] * signs[3] != -1:
            continue
        S = abs(signs[0]*E_00 + signs[1]*E_01 + signs[2]*E_10 + signs[3]*E_11)
        if S > best_S:
            best_S = S
            best_signs = signs

    print(f'{name}: θ_A=[{theta_a0:.4f}, {theta_a1:.4f}], θ_B=[{theta_b0:.4f}, {theta_b1:.4f}]')
    print(f'  → S = {best_S:.4f}')
