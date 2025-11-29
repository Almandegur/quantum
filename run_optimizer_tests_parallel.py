import sys
import os

# Enable multi-threading for NumPy/SciPy before importing them
os.environ['OMP_NUM_THREADS'] = '4'  # OpenMP threads
os.environ['OPENBLAS_NUM_THREADS'] = '4'  # OpenBLAS threads
os.environ['MKL_NUM_THREADS'] = '4'  # MKL threads
os.environ['NUMEXPR_NUM_THREADS'] = '4'  # NumExpr threads

# Fix UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Fix path for Windows
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'E_91'))
import network_module_E91
from scipy.optimize import minimize
import numpy as np
import time
import json
import argparse
from multiprocessing import Pool, cpu_count

# Parse command line arguments
parser = argparse.ArgumentParser(description='Run optimizer comparison tests with parallel processing')
parser.add_argument('--fidelity', type=float, default=0.9, help='Network fidelity (default: 0.9)')
parser.add_argument('--precision', type=int, default=200, help='Rounds per evaluation (default: 200)')
parser.add_argument('--num-tests', type=int, default=3, help='Number of tests (default: 3)')
parser.add_argument('--max-iter', type=int, default=100, help='Max iterations (default: 100)')
parser.add_argument('--max-time', type=int, default=200, help='Max time per method in seconds (default: 200)')
parser.add_argument('--parallel', type=int, default=4, help='Number of parallel processes (default: 4)')
args = parser.parse_args()

print("=" * 80)
print("🔬 PARALLEL OPTIMIZER TEST: NM, COBYQA, and Hybrid Methods")
print("=" * 80)
print(f"Configuration:")
print(f"  CPUs available: {cpu_count()}")
print(f"  Parallel processes: {args.parallel}")
print(f"  Threads per process: 4")
print(f"  Fidelity: {args.fidelity}")
print(f"  Precision: {args.precision} rounds per evaluation")
print(f"  Number of tests: {args.num_tests}")
print(f"  Max iterations: {args.max_iter}")
print(f"  Max time per method: {args.max_time}s")
print("=" * 80)

fidelity = args.fidelity
precision = args.precision
num_tests = args.num_tests
max_iter = args.max_iter
max_time_per_method = args.max_time

def wrap_angles(x):
    y = (x + np.pi) % (2*np.pi) - np.pi
    return np.where(np.isclose(y, -np.pi), np.pi, y)

# Generate test cases
np.random.seed(42)
test_deltas = []
for _ in range(num_tests):
    deltaA = np.random.uniform(-np.pi, np.pi, size=3).tolist()
    deltaB = np.random.uniform(-np.pi, np.pi, size=3).tolist()
    test_deltas.append([deltaA, deltaB])

def run_single_test(args_tuple):
    """Run a single test for one method - designed for parallel execution"""
    test_idx, deltas, method_name, method_config = args_tuple

    class Tracker:
        def __init__(self):
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()
            self.S_history = []

    tracker = Tracker()

    def objective(x):
        if time.time() - tracker.start > max_time_per_method:
            return -tracker.S_best
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        tracker.num_evals += 1
        tracker.S_history.append(S)
        if S > tracker.S_best:
            tracker.S_best, tracker.best_angles = S, x_w.copy()
        return -S

    start_time = time.time()

    if method_name == 'Pure NM':
        res = minimize(objective, [np.pi/2]*3, method='Nelder-Mead',
                      options={'maxiter': max_iter, 'adaptive': True, 'disp': False})
    elif method_name == 'Pure COBYQA':
        res = minimize(objective, [np.pi/2]*3, method='COBYQA',
                      options={'maxiter': max_iter})
    elif method_name == 'Hybrid 60/40':
        # Phase 1: COBYQA
        res1 = minimize(objective, [np.pi/2]*3, method='COBYQA',
                       options={'maxiter': int(0.6*max_iter)})
        # Phase 2: Nelder-Mead
        res = minimize(objective, tracker.best_angles, method='Nelder-Mead',
                      options={'maxiter': int(0.4*max_iter), 'adaptive': True})
    elif method_name == 'Hybrid Adaptive':
        # Phase 1: COBYQA
        res1 = minimize(objective, [np.pi/2]*3, method='COBYQA',
                       options={'maxiter': int(0.5*max_iter)})
        # Phase 2: Switch to NM if needed
        if len(tracker.S_history) >= 10:
            recent_improvement = tracker.S_history[-1] - tracker.S_history[-10]
            if recent_improvement < 0.1:
                res = minimize(objective, tracker.best_angles, method='Nelder-Mead',
                              options={'maxiter': int(0.5*max_iter), 'adaptive': True})

    elapsed_time = time.time() - start_time

    # Validation
    game = network_module_E91.Game(deltas=deltas, fid=fidelity)
    _, _, S_final, _ = game.run_e91(num_rounds=precision,
                                     alphas_alice=tracker.best_angles[0:3],
                                     alphas_bob=[0,0,0], verbose=False)

    return {
        'method': method_name,
        'test_idx': test_idx,
        'S': S_final,
        'evals': tracker.num_evals,
        'time': elapsed_time,
        'converged': True
    }

# Prepare all test combinations (method × test_idx)
methods = ['Pure NM', 'Pure COBYQA', 'Hybrid 60/40', 'Hybrid Adaptive']
all_tasks = []
for method in methods:
    for test_idx, deltas in enumerate(test_deltas):
        all_tasks.append((test_idx, deltas, method, {}))

print(f"\nRunning {len(all_tasks)} tasks across {args.parallel} parallel processes...")
print("This will utilize multiple CPU cores efficiently.\n")

# Run in parallel
start_all = time.time()
with Pool(processes=args.parallel) as pool:
    results = pool.map(run_single_test, all_tasks)
total_time = time.time() - start_all

# Organize results by method
all_results = {
    'pure_nm': [],
    'pure_cobyqa': [],
    'hybrid_60_40': [],
    'hybrid_adaptive': []
}

method_key_map = {
    'Pure NM': 'pure_nm',
    'Pure COBYQA': 'pure_cobyqa',
    'Hybrid 60/40': 'hybrid_60_40',
    'Hybrid Adaptive': 'hybrid_adaptive'
}

for result in results:
    key = method_key_map[result['method']]
    all_results[key].append({
        'S': result['S'],
        'evals': result['evals'],
        'time': result['time'],
        'converged': result['converged']
    })
    print(f"✓ {result['method']} Test {result['test_idx']+1}: S={result['S']:.4f}, "
          f"evals={result['evals']}, time={result['time']:.1f}s")

# FINAL COMPARISON
print(f"\n{'='*80}")
print(f"📊 PARALLEL TEST RESULTS ({max_iter} iterations max)")
print(f"Total execution time: {total_time:.1f}s")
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

# Save results
results_json = {
    'config': {
        'fidelity': fidelity,
        'precision': precision,
        'num_tests': num_tests,
        'max_iterations': max_iter,
        'max_time_per_method': max_time_per_method,
        'parallel_processes': args.parallel,
        'total_execution_time': total_time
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

filename = f'optimizer_results_parallel_iter{max_iter}_fid{fidelity}.json'
with open(filename, 'w') as f:
    json.dump(results_json, f, indent=2)

print(f"✅ Results saved to: {filename}")
print(f"\n💡 Performance improvement: Using {args.parallel} parallel processes on {cpu_count()} available CPUs")
