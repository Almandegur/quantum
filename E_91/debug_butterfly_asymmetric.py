"""Quick debug: Butterfly network with asymmetric quality (5 rounds)."""
from network_parser import parse_network_topology
from multi_pair_chsh_runner import MultiPairCHSHRunner
import numpy as np

# Parse butterfly network with asymmetric pairs (good + degraded)
network = parse_network_topology("network_topologies/test_butterfly_asymmetric.json")
runner = MultiPairCHSHRunner(network, efficiency=1.0, debug=False, guarantee_entanglement=False)

# Run 20 rounds to ensure all measurement settings are sampled
results = runner.run_chsh_games(rounds=20)

# Print results
print("\n" + "="*60)
print("BUTTERFLY ASYMMETRIC QUALITY - DEBUG (20 rounds)")
print("="*60)

for pair_id, data in results.items():
    print(f"\nPair: {pair_id}")
    print(f"  Players: {data['players'][0]} <-> {data['players'][1]}")
    print(f"  S-value: {data['S_value']:.4f}")
    print(f"  Win rate: {data['winrate']:.4f}")

    # Show detailed expectation values
    print(f"\n  Measurements:")
    for setting, counts in data['measurements'].items():
        total = sum(counts.values())
        if total > 0:
            matches = counts['00'] + counts['11']
            mismatches = counts['01'] + counts['10']
            E = (matches - mismatches) / total
            print(f"    Setting {setting}: E = {E:+.3f} ({total} samples)")
            print(f"      00:{counts['00']:2d}  01:{counts['01']:2d}  10:{counts['10']:2d}  11:{counts['11']:2d}")

    # Status based on pair
    if pair_id == "alice_bob":
        # Good pair
        if data['S_value'] > 2.5:
            print(f"  ✓ PASS: Good pair maintains high S-value")
        elif data['S_value'] > 2.0:
            print(f"  ⚠ MARGINAL: Good pair has low S-value")
        else:
            print(f"  ✗ FAIL: Good pair should violate Bell inequality")
    else:
        # Degraded pair
        if data['S_value'] > 2.0:
            print(f"  ✓ Degraded pair surprisingly good!")
        else:
            print(f"  ⚠ Degraded pair no violation (expected due to noise)")

print("\n" + "="*60)