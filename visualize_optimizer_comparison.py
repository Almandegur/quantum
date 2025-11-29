import matplotlib.pyplot as plt
import numpy as np
import json

# Data from the simulation results
results = {
    'Pure NM': {
        'test1': {'S': 2.0611, 'evals': 159, 'time': 200.5},
        'test2': {'S': 1.2010, 'evals': 246, 'time': 200.5},
        'test3': {'S': 2.1492, 'evals': 265, 'time': 200.4},
    },
    'Pure COBYQA': {
        'test1': {'S': 2.0705, 'evals': 63, 'time': 79.9},
        'test2': {'S': 2.1651, 'evals': 62, 'time': 58.6},
        'test3': {'S': 2.1651, 'evals': 60, 'time': 42.6},
    },
    'Hybrid 60/40': {
        'test1': {'S': 2.2561, 'evals': 178, 'time': 164.0},
        'test2': {'S': 2.9048, 'evals': 164, 'time': 131.3},
        'test3': {'S': 2.4945, 'evals': 151, 'time': 798.8},
    },
    'Hybrid Adaptive': {
        'test1': {'S': 1.7631, 'evals': 174, 'time': 142.3},
        'test2': {'S': 2.6970, 'evals': 63, 'time': 47.9},
        'test3': {'S': 1.9809, 'evals': 62, 'time': 1073.5},
    }
}

# Calculate summary statistics
summary = {}
for method, tests in results.items():
    S_vals = [tests[t]['S'] for t in tests]
    evals = [tests[t]['evals'] for t in tests]
    times = [tests[t]['time'] for t in tests]

    summary[method] = {
        'mean_S': np.mean(S_vals),
        'std_S': np.std(S_vals),
        'S_vals': S_vals,
        'mean_evals': np.mean(evals),
        'std_evals': np.std(evals),
        'evals': evals,
        'mean_time': np.mean(times),
        'std_time': np.std(times),
        'times': times
    }

# Create comprehensive visualization
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Color scheme
colors = {
    'Pure NM': '#3498db',
    'Pure COBYQA': '#e74c3c',
    'Hybrid 60/40': '#2ecc71',
    'Hybrid Adaptive': '#f39c12'
}

# ============================================================================
# 1. S-Parameter Comparison (Mean ± SD)
# ============================================================================
ax1 = fig.add_subplot(gs[0, 0])
methods = list(summary.keys())
mean_S = [summary[m]['mean_S'] for m in methods]
std_S = [summary[m]['std_S'] for m in methods]

bars = ax1.bar(range(len(methods)), mean_S, yerr=std_S,
               color=[colors[m] for m in methods], alpha=0.7, capsize=5)
ax1.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation (S=2)')
ax1.set_xticks(range(len(methods)))
ax1.set_xticklabels(methods, rotation=15, ha='right')
ax1.set_ylabel('S-Parameter', fontsize=11, fontweight='bold')
ax1.set_title('Final S-Parameter (Mean ± SD)', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Add value labels on bars
for i, (m, s) in enumerate(zip(mean_S, std_S)):
    ax1.text(i, m + s + 0.05, f'{m:.3f}', ha='center', va='bottom', fontweight='bold')

# ============================================================================
# 2. Efficiency: Evaluations Required
# ============================================================================
ax2 = fig.add_subplot(gs[0, 1])
mean_evals = [summary[m]['mean_evals'] for m in methods]
std_evals = [summary[m]['std_evals'] for m in methods]

bars = ax2.bar(range(len(methods)), mean_evals, yerr=std_evals,
               color=[colors[m] for m in methods], alpha=0.7, capsize=5)
ax2.set_xticks(range(len(methods)))
ax2.set_xticklabels(methods, rotation=15, ha='right')
ax2.set_ylabel('Number of Evaluations', fontsize=11, fontweight='bold')
ax2.set_title('Efficiency (Fewer is Better)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

# Add value labels
for i, (m, s) in enumerate(zip(mean_evals, std_evals)):
    ax2.text(i, m + s + 5, f'{m:.0f}', ha='center', va='bottom', fontweight='bold')

# ============================================================================
# 3. Time Comparison
# ============================================================================
ax3 = fig.add_subplot(gs[0, 2])
mean_time = [summary[m]['mean_time'] for m in methods]
std_time = [summary[m]['std_time'] for m in methods]

bars = ax3.bar(range(len(methods)), mean_time, yerr=std_time,
               color=[colors[m] for m in methods], alpha=0.7, capsize=5)
ax3.set_xticks(range(len(methods)))
ax3.set_xticklabels(methods, rotation=15, ha='right')
ax3.set_ylabel('Time (seconds)', fontsize=11, fontweight='bold')
ax3.set_title('Runtime (Faster is Better)', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)

# Add value labels
for i, (m, s) in enumerate(zip(mean_time, std_time)):
    ax3.text(i, m + s + 10, f'{m:.0f}s', ha='center', va='bottom', fontweight='bold')

# ============================================================================
# 4. Individual Test Results - S Parameter
# ============================================================================
ax4 = fig.add_subplot(gs[1, :])
x = np.arange(3)  # 3 tests
width = 0.2

for i, method in enumerate(methods):
    S_vals = summary[method]['S_vals']
    offset = (i - 1.5) * width
    ax4.bar(x + offset, S_vals, width, label=method, color=colors[method], alpha=0.7)

ax4.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation')
ax4.set_xlabel('Test Number', fontsize=11, fontweight='bold')
ax4.set_ylabel('S-Parameter', fontsize=11, fontweight='bold')
ax4.set_title('Individual Test Results - S Parameter', fontsize=12, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(['Test 1', 'Test 2', 'Test 3'])
ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.3, axis='y')

# ============================================================================
# 5. Performance vs Efficiency Scatter
# ============================================================================
ax5 = fig.add_subplot(gs[2, 0])
for method in methods:
    ax5.scatter(summary[method]['mean_evals'], summary[method]['mean_S'],
                s=300, color=colors[method], alpha=0.6, edgecolors='black', linewidths=2,
                label=method)
    ax5.text(summary[method]['mean_evals'], summary[method]['mean_S'] + 0.05,
             method, ha='center', fontsize=9, fontweight='bold')

ax5.axhline(y=2, color='red', linestyle='--', linewidth=2, alpha=0.5)
ax5.set_xlabel('Mean Evaluations (Fewer is Better)', fontsize=11, fontweight='bold')
ax5.set_ylabel('Mean S-Parameter (Higher is Better)', fontsize=11, fontweight='bold')
ax5.set_title('Performance vs Efficiency', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3)

# Add quadrant labels
ax5.text(0.95, 0.95, 'Best:\nHigh S, Low Evals', transform=ax5.transAxes,
         ha='right', va='top', fontsize=9, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

# ============================================================================
# 6. Consistency Analysis (Coefficient of Variation)
# ============================================================================
ax6 = fig.add_subplot(gs[2, 1])
cv = [(summary[m]['std_S'] / summary[m]['mean_S']) * 100 for m in methods]

bars = ax6.bar(range(len(methods)), cv, color=[colors[m] for m in methods], alpha=0.7)
ax6.set_xticks(range(len(methods)))
ax6.set_xticklabels(methods, rotation=15, ha='right')
ax6.set_ylabel('Coefficient of Variation (%)', fontsize=11, fontweight='bold')
ax6.set_title('Consistency (Lower is Better)', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3)

# Add value labels
for i, c in enumerate(cv):
    ax6.text(i, c + 1, f'{c:.1f}%', ha='center', va='bottom', fontweight='bold')

# ============================================================================
# 7. Summary Rankings
# ============================================================================
ax7 = fig.add_subplot(gs[2, 2])
ax7.axis('off')

# Sort methods by mean S
method_rankings = sorted(methods, key=lambda m: summary[m]['mean_S'], reverse=True)

ranking_text = "🏆 OVERALL RANKINGS\n" + "="*30 + "\n\n"
medals = ['🥇', '🥈', '🥉', '4️⃣']

for i, method in enumerate(method_rankings):
    s = summary[method]
    bell = '✓' if s['mean_S'] > 2 else '✗'
    ranking_text += f"{medals[i]} {method}\n"
    ranking_text += f"   S: {s['mean_S']:.3f} ± {s['std_S']:.3f}\n"
    ranking_text += f"   Evals: {s['mean_evals']:.0f}\n"
    ranking_text += f"   Time: {s['mean_time']:.0f}s\n"
    ranking_text += f"   Bell: {bell}\n\n"

ax7.text(0.1, 0.9, ranking_text, transform=ax7.transAxes, fontsize=10,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Overall title
fig.suptitle('Comprehensive Optimizer Comparison\n(Fidelity=0.9, 100 iterations, 3 tests)',
             fontsize=16, fontweight='bold', y=0.995)

# Save figure
plt.savefig('optimizer_comparison_comprehensive.png', dpi=300, bbox_inches='tight')
print("✅ Visualization saved to: optimizer_comparison_comprehensive.png")
plt.close()

# ============================================================================
# Create a second figure focused on convergence patterns
# ============================================================================
fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
fig2.suptitle('Optimizer Convergence Patterns\n(Fidelity=0.9, 3 tests per method)',
              fontsize=14, fontweight='bold')

for idx, method in enumerate(methods):
    ax = axes[idx // 2, idx % 2]

    # Plot individual test results
    tests = ['Test 1', 'Test 2', 'Test 3']
    S_vals = summary[method]['S_vals']
    evals = summary[method]['evals']
    times = summary[method]['times']

    # Create bars with different colors for each test
    test_colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars = ax.bar(tests, S_vals, color=test_colors, alpha=0.7, edgecolor='black', linewidth=2)

    # Add Bell violation line
    ax.axhline(y=2, color='red', linestyle='--', linewidth=2, label='Bell Violation')

    # Annotate with evals and time
    for i, (s, e, t) in enumerate(zip(S_vals, evals, times)):
        ax.text(i, s + 0.05, f'S={s:.3f}\n{e} evals\n{t:.0f}s',
                ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_ylabel('S-Parameter', fontsize=11, fontweight='bold')
    ax.set_title(f'{method}\nMean: {summary[method]["mean_S"]:.3f} ± {summary[method]["std_S"]:.3f}',
                 fontsize=11, fontweight='bold', color=colors[method])
    ax.set_ylim(0, max(3.5, max(S_vals) + 0.5))
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()

plt.tight_layout()
plt.savefig('optimizer_convergence_patterns.png', dpi=300, bbox_inches='tight')
print("✅ Visualization saved to: optimizer_convergence_patterns.png")
plt.close()

print("\n" + "="*80)
print("📊 VISUALIZATION COMPLETE")
print("="*80)
print("\nGenerated 2 comprehensive visualizations:")
print("  1. optimizer_comparison_comprehensive.png - Overall comparison")
print("  2. optimizer_convergence_patterns.png - Individual test patterns")
