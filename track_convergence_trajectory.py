import sys
sys.path.insert(0, '/Users/muhammed/Desktop/Programming/Quant/E_91')
import network_module_E91
from scipy.optimize import minimize
import numpy as np
import time
import matplotlib.pyplot as plt
import json

print("=" * 80)
print("🔬 CONVERGENCE TRAJECTORY TRACKING")
print("=" * 80)

fidelity = 0.9
precision = 200  # rounds per evaluation
num_tests = 2    # 2 tests per method (for visualization clarity)
max_iter = 100

def wrap_angles(x):
    y = (x + np.pi) % (2*np.pi) - np.pi
    return np.where(np.isclose(y, -np.pi), np.pi, y)

# Random seed for reproducibility
np.random.seed(42)
test_deltas = []
for _ in range(num_tests):
    deltaA = np.random.uniform(-np.pi, np.pi, size=3).tolist()
    deltaB = np.random.uniform(-np.pi, np.pi, size=3).tolist()
    test_deltas.append([deltaA, deltaB])

# Storage for convergence trajectories
trajectories = {
    'Pure NM': [],
    'Pure COBYQA': [],
    'Hybrid 60/40': [],
    'Hybrid Adaptive': []
}

for test_idx, deltas in enumerate(test_deltas):
    print(f"\n{'='*80}")
    print(f"TEST {test_idx + 1}/{num_tests}")
    print(f"{'='*80}")

    # ========================================================================
    # 1. PURE NELDER-MEAD
    # ========================================================================
    print("  [1/4] Tracking Pure Nelder-Mead...", end='', flush=True)

    class NMTracker:
        def __init__(self):
            self.S_history = []
            self.eval_history = []
            self.time_history = []
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()

    nm = NMTracker()

    def obj_nm(x):
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        nm.num_evals += 1
        nm.S_history.append(S)
        nm.eval_history.append(nm.num_evals)
        nm.time_history.append(time.time() - nm.start)

        if S > nm.S_best:
            nm.S_best, nm.best_angles = S, x_w.copy()
        return -S

    nm_start = time.time()
    res_nm = minimize(obj_nm, [np.pi/2]*3, method='Nelder-Mead',
                      options={'maxiter': max_iter, 'adaptive': True, 'disp': False})
    nm_time = time.time() - nm_start

    trajectories['Pure NM'].append({
        'S_history': nm.S_history.copy(),
        'eval_history': nm.eval_history.copy(),
        'time_history': nm.time_history.copy(),
        'final_S': nm.S_best,
        'total_time': nm_time
    })

    print(f" Final S={nm.S_best:.4f}, {nm.num_evals} evals, {nm_time:.1f}s")

    # ========================================================================
    # 2. PURE COBYQA
    # ========================================================================
    print("  [2/4] Tracking Pure COBYQA...", end='', flush=True)

    class COBTracker:
        def __init__(self):
            self.S_history = []
            self.eval_history = []
            self.time_history = []
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()

    cob = COBTracker()

    def obj_cob(x):
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        cob.num_evals += 1
        cob.S_history.append(S)
        cob.eval_history.append(cob.num_evals)
        cob.time_history.append(time.time() - cob.start)

        if S > cob.S_best:
            cob.S_best, cob.best_angles = S, x_w.copy()
        return -S

    cob_start = time.time()
    res_cob = minimize(obj_cob, [np.pi/2]*3, method='COBYQA',
                       options={'maxiter': max_iter})
    cob_time = time.time() - cob_start

    trajectories['Pure COBYQA'].append({
        'S_history': cob.S_history.copy(),
        'eval_history': cob.eval_history.copy(),
        'time_history': cob.time_history.copy(),
        'final_S': cob.S_best,
        'total_time': cob_time
    })

    print(f" Final S={cob.S_best:.4f}, {cob.num_evals} evals, {cob_time:.1f}s")

    # ========================================================================
    # 3. HYBRID 60/40
    # ========================================================================
    print("  [3/4] Tracking Hybrid 60/40...", end='', flush=True)

    class Hybrid6040Tracker:
        def __init__(self):
            self.S_history = []
            self.eval_history = []
            self.time_history = []
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()
            self.phase = 'COBYQA'

    h60 = Hybrid6040Tracker()

    # Phase 1: COBYQA
    def obj_h60_phase1(x):
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        h60.num_evals += 1
        h60.S_history.append(S)
        h60.eval_history.append(h60.num_evals)
        h60.time_history.append(time.time() - h60.start)

        if S > h60.S_best:
            h60.S_best, h60.best_angles = S, x_w.copy()
        return -S

    h60_start = time.time()
    res_h60_p1 = minimize(obj_h60_phase1, [np.pi/2]*3, method='COBYQA',
                          options={'maxiter': 60})

    # Phase 2: Nelder-Mead
    h60.phase = 'NM'

    def obj_h60_phase2(x):
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        h60.num_evals += 1
        h60.S_history.append(S)
        h60.eval_history.append(h60.num_evals)
        h60.time_history.append(time.time() - h60.start)

        if S > h60.S_best:
            h60.S_best, h60.best_angles = S, x_w.copy()
        return -S

    res_h60_p2 = minimize(obj_h60_phase2, h60.best_angles, method='Nelder-Mead',
                          options={'maxiter': 40, 'adaptive': True})
    h60_time = time.time() - h60_start

    trajectories['Hybrid 60/40'].append({
        'S_history': h60.S_history.copy(),
        'eval_history': h60.eval_history.copy(),
        'time_history': h60.time_history.copy(),
        'final_S': h60.S_best,
        'total_time': h60_time
    })

    print(f" Final S={h60.S_best:.4f}, {h60.num_evals} evals, {h60_time:.1f}s")

    # ========================================================================
    # 4. HYBRID ADAPTIVE
    # ========================================================================
    print("  [4/4] Tracking Hybrid Adaptive...", end='', flush=True)

    class HybridAdaptiveTracker:
        def __init__(self):
            self.S_history = []
            self.eval_history = []
            self.time_history = []
            self.S_best = -np.inf
            self.best_angles = None
            self.num_evals = 0
            self.start = time.time()

    had = HybridAdaptiveTracker()

    # Phase 1: COBYQA
    def obj_had_phase1(x):
        x_w = wrap_angles(np.asarray(x, dtype=float))
        game = network_module_E91.Game(deltas=deltas, fid=fidelity)
        _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                   alphas_bob=[0,0,0], verbose=False)
        had.num_evals += 1
        had.S_history.append(S)
        had.eval_history.append(had.num_evals)
        had.time_history.append(time.time() - had.start)

        if S > had.S_best:
            had.S_best, had.best_angles = S, x_w.copy()
        return -S

    had_start = time.time()
    res_had_p1 = minimize(obj_had_phase1, [np.pi/2]*3, method='COBYQA',
                          options={'maxiter': 50})

    # Phase 2: Switch to NM if convergence slows
    if len(had.S_history) >= 10:
        recent_improvement = had.S_history[-1] - had.S_history[-10]
        if recent_improvement < 0.1:
            def obj_had_phase2(x):
                x_w = wrap_angles(np.asarray(x, dtype=float))
                game = network_module_E91.Game(deltas=deltas, fid=fidelity)
                _, _, S, _ = game.run_e91(num_rounds=precision, alphas_alice=x_w[0:3],
                                           alphas_bob=[0,0,0], verbose=False)
                had.num_evals += 1
                had.S_history.append(S)
                had.eval_history.append(had.num_evals)
                had.time_history.append(time.time() - had.start)

                if S > had.S_best:
                    had.S_best, had.best_angles = S, x_w.copy()
                return -S

            res_had_p2 = minimize(obj_had_phase2, had.best_angles, method='Nelder-Mead',
                                  options={'maxiter': 50, 'adaptive': True})

    had_time = time.time() - had_start

    trajectories['Hybrid Adaptive'].append({
        'S_history': had.S_history.copy(),
        'eval_history': had.eval_history.copy(),
        'time_history': had.time_history.copy(),
        'final_S': had.S_best,
        'total_time': had_time
    })

    print(f" Final S={had.S_best:.4f}, {had.num_evals} evals, {had_time:.1f}s")

# Save trajectories
with open('convergence_trajectories.json', 'w') as f:
    json.dump(trajectories, f, indent=2)

print(f"\n{'='*80}")
print("✅ Trajectory data saved to: convergence_trajectories.json")
print(f"{'='*80}\n")

# ============================================================================
# VISUALIZATION
# ============================================================================
print("Generating convergence plots...")

# Color scheme
colors = {
    'Pure NM': '#3498db',
    'Pure COBYQA': '#e74c3c',
    'Hybrid 60/40': '#2ecc71',
    'Hybrid Adaptive': '#f39c12'
}

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Optimizer Convergence Trajectories\n(Fidelity=0.9, 100 iterations max)',
             fontsize=16, fontweight='bold')

methods = ['Pure NM', 'Pure COBYQA', 'Hybrid 60/40', 'Hybrid Adaptive']

for idx, method in enumerate(methods):
    ax = axes[idx // 2, idx % 2]

    # Plot convergence trajectory for each test
    for test_idx, traj in enumerate(trajectories[method]):
        # Create best-so-far trajectory
        S_best_so_far = []
        current_best = -np.inf
        for s in traj['S_history']:
            if s > current_best:
                current_best = s
            S_best_so_far.append(current_best)

        ax.plot(traj['eval_history'], S_best_so_far,
                color=colors[method], alpha=0.7, linewidth=2.5,
                label=f'Test {test_idx+1}')

    # Bell violation line
    ax.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation')

    ax.set_xlabel('Number of Evaluations', fontsize=11, fontweight='bold')
    ax.set_ylabel('Best S-Parameter', fontsize=11, fontweight='bold')
    ax.set_title(f'{method}', fontsize=12, fontweight='bold', color=colors[method])
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig('convergence_trajectories_vs_evaluations.png', dpi=300, bbox_inches='tight')
print("✅ Saved: convergence_trajectories_vs_evaluations.png")

# ============================================================================
# Convergence vs TIME
# ============================================================================
fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
fig2.suptitle('Optimizer Convergence Trajectories vs Time\n(Fidelity=0.9, 100 iterations max)',
              fontsize=16, fontweight='bold')

for idx, method in enumerate(methods):
    ax = axes2[idx // 2, idx % 2]

    # Plot convergence trajectory for each test
    for test_idx, traj in enumerate(trajectories[method]):
        # Create best-so-far trajectory
        S_best_so_far = []
        current_best = -np.inf
        for s in traj['S_history']:
            if s > current_best:
                current_best = s
            S_best_so_far.append(current_best)

        ax.plot(traj['time_history'], S_best_so_far,
                color=colors[method], alpha=0.7, linewidth=2.5,
                label=f'Test {test_idx+1}')

    # Bell violation line
    ax.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation')

    ax.set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Best S-Parameter', fontsize=11, fontweight='bold')
    ax.set_title(f'{method}', fontsize=12, fontweight='bold', color=colors[method])
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig('convergence_trajectories_vs_time.png', dpi=300, bbox_inches='tight')
print("✅ Saved: convergence_trajectories_vs_time.png")

# ============================================================================
# Combined comparison
# ============================================================================
fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig3.suptitle('All Optimizers Comparison - Convergence Trajectories',
              fontsize=16, fontweight='bold')

# Plot 1: vs Evaluations
for method in methods:
    # Average across tests
    max_evals = max([len(traj['eval_history']) for traj in trajectories[method]])

    for test_idx, traj in enumerate(trajectories[method]):
        S_best_so_far = []
        current_best = -np.inf
        for s in traj['S_history']:
            if s > current_best:
                current_best = s
            S_best_so_far.append(current_best)

        alpha = 0.3 if test_idx > 0 else 0.8
        linewidth = 1.5 if test_idx > 0 else 3
        label = method if test_idx == 0 else None

        ax1.plot(traj['eval_history'], S_best_so_far,
                color=colors[method], alpha=alpha, linewidth=linewidth,
                label=label)

ax1.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation')
ax1.set_xlabel('Number of Evaluations', fontsize=12, fontweight='bold')
ax1.set_ylabel('Best S-Parameter', fontsize=12, fontweight='bold')
ax1.set_title('Convergence vs Evaluations', fontsize=13, fontweight='bold')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.set_ylim(bottom=0)

# Plot 2: vs Time
for method in methods:
    for test_idx, traj in enumerate(trajectories[method]):
        S_best_so_far = []
        current_best = -np.inf
        for s in traj['S_history']:
            if s > current_best:
                current_best = s
            S_best_so_far.append(current_best)

        alpha = 0.3 if test_idx > 0 else 0.8
        linewidth = 1.5 if test_idx > 0 else 3
        label = method if test_idx == 0 else None

        ax2.plot(traj['time_history'], S_best_so_far,
                color=colors[method], alpha=alpha, linewidth=linewidth,
                label=label)

ax2.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation')
ax2.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Best S-Parameter', fontsize=12, fontweight='bold')
ax2.set_title('Convergence vs Time', fontsize=13, fontweight='bold')
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3)
ax2.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig('convergence_all_optimizers_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: convergence_all_optimizers_comparison.png")

print("\n" + "="*80)
print("📊 CONVERGENCE TRACKING COMPLETE")
print("="*80)
print("\nGenerated 3 visualizations:")
print("  1. convergence_trajectories_vs_evaluations.png - Individual method convergence (by iterations)")
print("  2. convergence_trajectories_vs_time.png - Individual method convergence (by time)")
print("  3. convergence_all_optimizers_comparison.png - All methods compared side-by-side")
print("\n" + "="*80)