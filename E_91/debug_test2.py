"""Debug script with more rounds."""
from network_parser import parse_network_topology
from multi_pair_chsh_runner import MultiPairCHSHRunner

# Parse network
network = parse_network_topology("network_topologies/test_single_pair.json")
runner = MultiPairCHSHRunner(network, efficiency=1.0, debug=False)

# Run 100 rounds for better statistics
results = runner.run_chsh_games(rounds=100)

# Print detailed results
print("\n=== DEBUG OUTPUT ===")
for pair_id, data in results.items():
    print(f"\nPair: {pair_id}")
    print(f"  S-value: {data['S_value']:.4f}")
    print(f"  Games: {data['games']}")
    print(f"  Wins: {data['wins']}")
    print(f"  Winrate: {data['winrate']:.4f}")
    print(f"  Measurements:")
    for setting, counts in data['measurements'].items():
        total = sum(counts.values())
        print(f"    Setting {setting}: {counts} (total: {total})")