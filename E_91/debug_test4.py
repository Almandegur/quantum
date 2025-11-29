"""Debug script with detailed expectation values."""
from network_parser import parse_network_topology
from multi_pair_chsh_runner import MultiPairCHSHRunner
import numpy as np

# Parse network with perfect parameters
network = parse_network_topology("network_topologies/test_perfect.json")
runner = MultiPairCHSHRunner(network, efficiency=1.0, debug=False)

# Run 1000 rounds for better statistics
results = runner.run_chsh_games(rounds=1000)

# Print detailed results
print("\n=== DEBUG OUTPUT ===")
for pair_id, data in results.items():
    print(f"\nPair: {pair_id}")
    print(f"  S-value: {data['S_value']:.4f}")
    print(f"  Games: {data['games']}")
    print(f"  Wins: {data['wins']}")
    print(f"  Winrate: {data['winrate']:.4f}")
    print(f"\n  Expectation values:")

    for setting, counts in data['measurements'].items():
        total = sum(counts.values())
        if total > 0:
            matches = counts['00'] + counts['11']
            mismatches = counts['01'] + counts['10']
            E = (matches - mismatches) / total
            print(f"    E{setting} = {E:.4f} (from {total} samples)")

    # Manually compute S
    def expectation(counts):
        total = sum(counts.values())
        if total == 0:
            return 0
        matches = counts['00'] + counts['11']
        mismatches = counts['01'] + counts['10']
        return (matches - mismatches) / total

    E = {k: expectation(v) for k, v in data['measurements'].items()}
    S_manual = abs(E[(0,0)] + E[(0,1)] + E[(1,0)] - E[(1,1)])
    print(f"\n  Manual S calculation: |{E[(0,0)]:.4f} + {E[(0,1)]:.4f} + {E[(1,0)]:.4f} - {E[(1,1)]:.4f}| = {S_manual:.4f}")
    print(f"  Quantum maximum: 2√2 = {2*np.sqrt(2):.4f}")