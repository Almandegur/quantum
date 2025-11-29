import sys
sys.path.insert(0, '/Users/muhammed/Desktop/Programming/Quant/E_91')
import network_module_E91
from scipy.optimize import minimize
import numpy as np
import time
import json

print("=" * 80)
print("🔬 COMPREHENSIVE OPTIMIZER TEST: NM, COBYQA, and Hybrid Methods")
print("=" * 80)

fidelity = 0.9
precision = 200  # rounds per evaluation
num_tests = 3    # Multiple tests for consistency
max_iter = 100   # Total iterations per optimizer
max_time_per_method = 200  # 200 seconds (3.3 min) max per method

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

# Results storage
all_results = {
    'pure_nm': [],
    'pure_cobyqa': [],
    'hybrid_60_40': [],  # COBYQA 60 iters -> NM 40 iters
    'hybrid_adaptive': []  # Adaptive switching based on progress
}

for test_idx, deltas in enumerate(test_deltas):
    print(f"\n{'='*80}")
    print(f"TEST {test_idx + 1}/{num_tests}")
    print(f"{'='*80}")

    # ========================================================================
    # 1. PURE NELDER-MEAD
    # ========================================================================
    print("  [1/4] Running Pure Nelder-Mead...", end='', flush=True)

    class NMTracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()

    nm = NMTracker()

    def obj_nm(x):
        if time.time() - nm.start > max_time_per_method:
            return -nm.S_best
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
                      options={'maxiter': max_iter, 'adaptive': True, 'disp': False})
    nm_time = time.time() - nm_start

    # Validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_nm_final, _ = game.run_e91(num_rounds=precision,
                                        alphas_alice=nm.best_angles[0:3],
                                        alphas_bob=[0,0,0], verbose=False)

    all_results['pure_nm'].append({
        'S': S_nm_final,
        'evals': nm.num_evals,
        'time': nm_time,
        'converged': res_nm.success
    })

    print(f" S={S_nm_final:.4f}, evals={nm.num_evals}, time={nm_time:.1f}s")

    # ========================================================================
    # 2. PURE COBYQA
    # ========================================================================
    print("  [2/4] Running Pure COBYQA...", end='', flush=True)

    class COBTracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()

    cob = COBTracker()

    def obj_cob(x):
        if time.time() - cob.start > max_time_per_method:
            return -cob.S_best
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
                       options={'maxiter': max_iter})
    cob_time = time.time() - cob_start

    # Validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_cob_final, _ = game.run_e91(num_rounds=precision,
                                         alphas_alice=cob.best_angles[0:3],
                                         alphas_bob=[0,0,0], verbose=False)

    all_results['pure_cobyqa'].append({
        'S': S_cob_final,
        'evals': cob.num_evals,
        'time': cob_time,
        'converged': res_cob.success
    })

    print(f" S={S_cob_final:.4f}, evals={cob.num_evals}, time={cob_time:.1f}s")

    # ========================================================================
    # 3. HYBRID 60/40: COBYQA (60 iters) -> Nelder-Mead (40 iters)
    # ========================================================================
    print("  [3/4] Running Hybrid 60/40 (COBYQA->NM)...", end='', flush=True)

    class Hybrid6040Tracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()

    h60 = Hybrid6040Tracker()

    # Phase 1: COBYQA for 60 iterations
    def obj_h60_phase1(x):
        if time.time() - h60.start > max_time_per_method:
            return -h60.S_best
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        h60.num_evals += 1
        if S > h60.S_best:
            h60.S_best, h60.best_angles = S, x_w.copy()
        return -S

    h60_start = time.time()
    res_h60_p1 = minimize(obj_h60_phase1, [np.pi/2]*3, method='COBYQA',
                          options={'maxiter': 60})

    # Phase 2: Nelder-Mead for 40 iterations, starting from COBYQA result
    def obj_h60_phase2(x):
        if time.time() - h60.start > max_time_per_method:
            return -h60.S_best
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        h60.num_evals += 1
        if S > h60.S_best:
            h60.S_best, h60.best_angles = S, x_w.copy()
        return -S

    res_h60_p2 = minimize(obj_h60_phase2, h60.best_angles, method='Nelder-Mead',
                          options={'maxiter': 40, 'adaptive': True})
    h60_time = time.time() - h60_start

    # Validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_h60_final, _ = game.run_e91(num_rounds=precision,
                                         alphas_alice=h60.best_angles[0:3],
                                         alphas_bob=[0,0,0], verbose=False)

    all_results['hybrid_60_40'].append({
        'S': S_h60_final,
        'evals': h60.num_evals,
        'time': h60_time,
        'converged': res_h60_p2.success
    })

    print(f" S={S_h60_final:.4f}, evals={h60.num_evals}, time={h60_time:.1f}s")

    # ========================================================================
    # 4. HYBRID ADAPTIVE: Switch based on convergence rate
    # ========================================================================
    print("  [4/4] Running Hybrid Adaptive...", end='', flush=True)

    class HybridAdaptiveTracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()
            self.S_history = []

    had = HybridAdaptiveTracker()

    # Start with COBYQA
    def obj_had_phase1(x):
        if time.time() - had.start > max_time_per_method:
            return -had.S_best
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        had.num_evals += 1
        had.S_history.append(S)
        if S > had.S_best:
            had.S_best, had.best_angles = S, x_w.copy()
        return -S

    had_start = time.time()
    res_had_p1 = minimize(obj_had_phase1, [np.pi/2]*3, method='COBYQA',
                          options={'maxiter': 50})

    # Check if we're still improving significantly
    if len(had.S_history) >= 10:
        recent_improvement = had.S_history[-1] - had.S_history[-10]
        # If improvement is small, switch to Nelder-Mead for refinement
        if recent_improvement < 0.1:
            def obj_had_phase2(x):
                if time.time() - had.start > max_time_per_method:
                    return -had.S_best
                x_w = wrap_angles(np.asarray(x, dtype=float))
                game = network_module_E91.Game(deltas=deltas, fid=fidelity)
                _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                           alphas_bob=[0,0,0], verbose=False)
                had.num_evals += 1
                if S > had.S_best:
                    had.S_best, had.best_angles = S, x_w.copy()
                return -S

            res_had_p2 = minimize(obj_had_phase2, had.best_angles, method='Nelder-Mead',
                                  options={'maxiter': 50, 'adaptive': True})

    had_time = time.time() - had_start

    # Validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_had_final, _ = game.run_e91(num_rounds=precision,
                                         alphas_alice=had.best_angles[0:3],
                                         alphas_bob=[0,0,0], verbose=False)

    all_results['hybrid_adaptive'].append({
        'S': S_had_final,
        'evals': had.num_evals,
        'time': had_time,
        'converged': True
    })

    print(f" S={S_had_final:.4f}, evals={had.num_evals}, time={had_time:.1f}s")

# ============================================================================
# FINAL COMPARISON
# ============================================================================
print(f"\n{'='*80}")
print("📊 COMPREHENSIVE COMPARISON (100 iterations)")
print(f"{'='*80}\n")

print(f"{'Method':<20} {'Mean S':>10} {'Std S':>10} {'Mean Evals':>12} {'Mean Time':>12} {'Bell?':>8}")
print("-" * 80)

for method_name, method_key in [
    ('Pure NM', 'pure_nm'),
    ('Pure COBYQA', 'pure_cobyqa'),
    ('Hybrid 60/40', 'hybrid_60_40'),
    ('Hybrid Adaptive', 'hybrid_adaptive')
]:
    S_vals = [r['S'] for r in all_results[method_key]]
    evals = [r['evals'] for r in all_results[method_key]]
    times = [r['time'] for r in all_results[method_key]]

    mean_S = np.mean(S_vals)
    std_S = np.std(S_vals)
    mean_evals = np.mean(evals)
    mean_time = np.mean(times)
    bell = '✓ YES' if mean_S > 2 else '✗ NO'

    print(f"{method_name:<20} {mean_S:>10.4f} {std_S:>10.4f} {mean_evals:>12.1f} {mean_time:>12.1f}s {bell:>8}")

print(f"\n{'='*80}")
print("RANKING (by Mean S-parameter):")
print(f"{'='*80}")

# Sort methods by mean S
method_means = []
for method_name, method_key in [
    ('Pure NM', 'pure_nm'),
    ('Pure COBYQA', 'pure_cobyqa'),
    ('Hybrid 60/40', 'hybrid_60_40'),
    ('Hybrid Adaptive', 'hybrid_adaptive')
]:
    S_vals = [r['S'] for r in all_results[method_key]]
    method_means.append((method_name, np.mean(S_vals), method_key))

method_means.sort(key=lambda x: x[1], reverse=True)

for rank, (name, mean_S, key) in enumerate(method_means, 1):
    evals = np.mean([r['evals'] for r in all_results[key]])
    times = np.mean([r['time'] for r in all_results[key]])
    print(f"{rank}. {name:<20} S={mean_S:.4f}, evals={evals:.0f}, time={times:.1f}s")

print(f"\n{'='*80}\n")

# Save results to JSON
results_json = {
    'config': {
        'fidelity': fidelity,
        'precision': precision,
        'num_tests': num_tests,
        'max_iterations': max_iter,
        'max_time_per_method': max_time_per_method
    },
    'results': all_results,
    'summary': {}
}

for method_key in all_results.keys():
    S_vals = [r['S'] for r in all_results[method_key]]
    evals = [r['evals'] for r in all_results[method_key]]
    times = [r['time'] for r in all_results[method_key]]

    results_json['summary'][method_key] = {
        'mean_S': float(np.mean(S_vals)),
        'std_S': float(np.std(S_vals)),
        'mean_evals': float(np.mean(evals)),
        'mean_time': float(np.mean(times))
    }

with open('comprehensive_optimizer_test_100iter_results.json', 'w') as f:
    json.dump(results_json, f, indent=2)

print("✅ Results saved to: comprehensive_optimizer_test_100iter_results.json")
