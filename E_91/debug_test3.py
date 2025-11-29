"""Debug script with perfect parameters."""
from network_parser import parse_network_topology
from multi_pair_chsh_runner import MultiPairCHSHRunner

# Parse network with perfect parameters
network = parse_network_topology("network_topologies/test_perfect.json")
runner = MultiPairCHSHRunner(network, efficiency=1.0, debug=False)

# Run 100 rounds for better statistics
results = runner.run_chsh_games(rounds=100)

# Print detailed results
print("\n=== DEBUG OUTPUT (Perfect Parameters) ===")
for pair_id, data in results.items():
    print(f"\nPair: {pair_id}")
    print(f"  S-value: {data['S_value']:.4f} (should be ~2.828 for perfect)")
    print(f"  Games: {data['games']}")
    print(f"  Wins: {data['wins']}")
    print(f"  Winrate: {data['winrate']:.4f}")
