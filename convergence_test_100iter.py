import sys
sys.path.insert(0, '/Users/muhammed/Desktop/Programming/Quant/E_91')
import network_module_E91
from scipy.optimize import minimize
import numpy as np
import time
import json

print("=" * 80)
print("🔬 CONVERGENCE TEST: 100 iterations, 10-minute target")
print("=" * 80)

fidelity = 0.9
precision = 200  # rounds per evaluation
num_tests = 3    # Multiple tests to see consistency
max_time_per_optimizer = 300  # 5 minutes max per optimizer (10 min total per test)

def wrap_angles(x):
    y = (x + np.pi) % (2*np.pi) - np.pi
    return np.where(np.isclose(y, -np.pi), np.pi, y)

# Same random seeds for fair comparison
np.random.seed(42)
test_deltas = []
for _ in range(num_tests):
    deltaA = np.random.uniform(-np.pi, np.pi, size=3).tolist()
    deltaB = np.random.uniform(-np.pi, np.pi, size=3).tolist()
    test_deltas.append([deltaA, deltaB])

nm_results = []
cobyqa_results = []

for test_idx, deltas in enumerate(test_deltas):
    print(f"\n{'='*80}")
    print(f"TEST {test_idx + 1}/{num_tests}")
    print(f"{'='*80}")

    # ========================================================================
    # Nelder-Mead: 100 iterations with 5-min timeout
    # ========================================================================
    print("  Running Nelder-Mead (100 iter, 5min timeout)...", end='', flush=True)

    class NMTracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()
            self.timeout = max_time_per_optimizer

    nm = NMTracker()

    def obj_nm(x):
        # Check timeout
        if time.time() - nm.start > nm.timeout:
            print(f"\n  ⏰ Nelder-Mead timed out at {nm.timeout}s", flush=True)
            return nm.S_best  # Return best so far

        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        nm.num_evals += 1
        if S > nm.S_best:
            nm.S_best, nm.best_angles = S, x_w.copy()
        return -S

    nm_start = time.time()
    res_nm = minimize(obj_nm, [np.pi/2]*3, method='Nelder-Mead',
                      options={'maxiter': 100, 'adaptive': True, 'disp': False,
                               'xatol': 1e-4, 'fatol': 1e-4})
    nm_time = time.time() - nm_start

    # Final validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_nm_final, _ = game.run_e91(num_rounds=precision,
                                        alphas_alice=nm.best_angles[0:3],
                                        alphas_bob=[0,0,0], verbose=False)

    nm_results.append({
        'S': S_nm_final,
        'evals': nm.num_evals,
        'time': nm_time,
        'converged': res_nm.success
    })

    print(f" S={S_nm_final:.4f}, evals={nm.num_evals}, time={nm_time:.1f}s, converged={res_nm.success}")

    # ========================================================================
    # COBYQA: 100 iterations with 5-min timeout
    # ========================================================================
    print("  Running COBYQA (100 iter, 5min timeout)...", end='', flush=True)

    class COBTracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()
            self.timeout = max_time_per_optimizer

    cob = COBTracker()

    def obj_cob(x):
        # Check timeout
        if time.time() - cob.start > cob.timeout:
            print(f"\n  ⏰ COBYQA timed out at {cob.timeout}s", flush=True)
            return cob.S_best  # Return best so far

        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        cob.num_evals += 1
        if S > cob.S_best:
            cob.S_best, cob.best_angles = S, x_w.copy()
        return -S

    cob_start = time.time()
    res_cob = minimize(obj_cob, [np.pi/2]*3, method='COBYQA',
                       options={'maxiter': 100})
    cob_time = time.time() - cob_start

    # Final validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_cob_final, _ = game.run_e91(num_rounds=precision,
                                         alphas_alice=cob.best_angles[0:3],
                                         alphas_bob=[0,0,0], verbose=False)

    cobyqa_results.append({
        'S': S_cob_final,
        'evals': cob.num_evals,
        'time': cob_time,
        'converged': res_cob.success
    })

    print(f" S={S_cob_final:.4f}, evals={cob.num_evals}, time={cob_time:.1f}s, converged={res_cob.success}")

# ============================================================================
# FINAL COMPARISON
# ============================================================================
print(f"\n{'='*80}")
print("📊 CONVERGENCE COMPARISON (100 iterations, 10-min target)")
print(f"{'='*80}\n")

nm_S_vals = [r['S'] for r in nm_results]
nm_evals = [r['evals'] for r in nm_results]
nm_times = [r['time'] for r in nm_results]

cob_S_vals = [r['S'] for r in cobyqa_results]
cob_evals = [r['evals'] for r in cobyqa_results]
cob_times = [r['time'] for r in cobyqa_results]

print(f"{'Optimizer':<15} {'Mean S':>10} {'Std S':>10} {'Mean Evals':>12} {'Mean Time':>12} {'Bell?':>8}")
print("-" * 80)

nm_mean, nm_std = np.mean(nm_S_vals), np.std(nm_S_vals)
cob_mean, cob_std = np.mean(cob_S_vals), np.std(cob_S_vals)

print(f"{'Nelder-Mead':<15} {nm_mean:>10.4f} {nm_std:>10.4f} {np.mean(nm_evals):>12.1f} {np.mean(nm_times):>12.1f}s {'✓ YES' if nm_mean > 2 else '✗ NO':>8}")
print(f"{'COBYQA':<15} {cob_mean:>10.4f} {cob_std:>10.4f} {np.mean(cob_evals):>12.1f} {np.mean(cob_times):>12.1f}s {'✓ YES' if cob_mean > 2 else '✗ NO':>8}")

print(f"\n{'='*80}")
print("CONCLUSION:")
if nm_mean > 2 and cob_mean > 2:
    if abs(nm_mean - cob_mean) < 0.05:
        print("✓ Both optimizers converge to similar S-values")
        print("  → Performance difference was due to iteration limit, not fundamental issues")
    else:
        better = "COBYQA" if cob_mean > nm_mean else "Nelder-Mead"
        print(f"✓ Both achieve Bell violation, but {better} finds better optima")
        print(f"  → {better} is fundamentally better at this optimization landscape")
elif nm_mean > 2:
    print("✓ Nelder-Mead DOES achieve Bell violation with 100 iterations")
    print("  → Previous failures may have been due to insufficient iterations")
elif cob_mean > 2:
    print("✗ Nelder-Mead FAILS even with 100 iterations")
    print("  → Nelder-Mead is unsuitable for quantum CHSH optimization")
else:
    print("✗ Both optimizers fail - there may be a problem with the setup")

print(f"{'='*80}\n")

# Save results to JSON
results = {
    'config': {
        'fidelity': fidelity,
        'precision': precision,
        'num_tests': num_tests,
        'max_iterations': 100,
        'max_time_per_optimizer': max_time_per_optimizer
    },
    'nelder_mead': {
        'mean_S': float(nm_mean),
        'std_S': float(nm_std),
        'mean_evals': float(np.mean(nm_evals)),
        'mean_time': float(np.mean(nm_times)),
        'individual_results': nm_results
    },
    'cobyqa': {
        'mean_S': float(cob_mean),
        'std_S': float(cob_std),
        'mean_evals': float(np.mean(cob_evals)),
        'mean_time': float(np.mean(cob_times)),
        'individual_results': cobyqa_results
    }
}

with open('convergence_test_100iter_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✅ Results saved to: convergence_test_100iter_results.json")
