import itertools
import numpy as np

print("Testing CHSH bounds with the code's logic:")
print("=" * 60)

# The code constraint: product of signs must be -1
# This gives us valid CHSH forms

# Example 1: Perfect quantum correlations
print("\nCase 1: Ideal quantum correlations (should give 2√2 ≈ 2.828)")
E1 = {(0,0): 1/np.sqrt(2), (0,1): 1/np.sqrt(2), (1,0): 1/np.sqrt(2), (1,1): -1/np.sqrt(2)}
keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
Es1 = [E1[k] for k in keys]

best_S = 0.0
for signs in itertools.product([-1, 1], repeat=4):
    prod = signs[0] * signs[1] * signs[2] * signs[3]
    if prod != -1:
        continue
    S_val = abs(sum(s * e for s, e in zip(signs, Es1)))
    if S_val > best_S:
        best_S = S_val
        best_signs = signs
        
print(f"E(0,0)={E1[(0,0)]:.4f}, E(0,1)={E1[(0,1)]:.4f}, E(1,0)={E1[(1,0)]:.4f}, E(1,1)={E1[(1,1)]:.4f}")
print(f"Best S = {best_S:.4f} (Tsirelson bound = {2*np.sqrt(2):.4f})")
print(f"Best signs: {best_signs}")

# Example 2: All correlations = 0.85 (impossible quantum mechanically)
print("\nCase 2: Hypothetical E(x,y) = 0.85 for all")
E2 = {(0,0): 0.85, (0,1): 0.85, (1,0): 0.85, (1,1): 0.85}
Es2 = [E2[k] for k in keys]

best_S = 0.0
for signs in itertools.product([-1, 1], repeat=4):
    prod = signs[0] * signs[1] * signs[2] * signs[3]
    if prod != -1:
        continue
    S_val = abs(sum(s * e for s, e in zip(signs, Es2)))
    if S_val > best_S:
        best_S = S_val
        best_signs = signs
        
print(f"E(0,0)={E2[(0,0)]:.4f}, E(0,1)={E2[(0,1)]:.4f}, E(1,0)={E2[(1,0)]:.4f}, E(1,1)={E2[(1,1)]:.4f}")
print(f"Best S = {best_S:.4f}")
print(f"Best signs: {best_signs}")

# Example 3: What correlations would give S = 3.3?
print("\nCase 3: Reverse engineer S = 3.3")
print("For S = 3.3 with signs (+1,+1,+1,-1):")
print("Need: E(0,0) + E(0,1) + E(1,0) - E(1,1) = ±3.3")
print("If E(1,1) = -0.825 and others = 0.825:")
target_E = 0.825
E3 = {(0,0): target_E, (0,1): target_E, (1,0): target_E, (1,1): -target_E}
Es3 = [E3[k] for k in keys]

S_direct = abs(E3[(0,0)] + E3[(0,1)] + E3[(1,0)] - E3[(1,1)])
print(f"Direct S = |{E3[(0,0)]:.3f} + {E3[(0,1)]:.3f} + {E3[(1,0)]:.3f} - ({E3[(1,1)]:.3f})| = {S_direct:.4f}")

print("\n" + "=" * 60)
print("CONCLUSION:")
print("The code CAN produce S > 2.828 if correlation values are not")
print("properly constrained by quantum mechanics (e.g., with noise, finite")
print("samples, or measurement implementation issues).")
