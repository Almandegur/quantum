"""
Multi-Pair CHSH Game Runner
============================
Orchestrates simultaneous CHSH games using a parsed network dictionary.

Works with:
- network_parser.py (provides network dict)
- network_module_E91.py (provides protocols, E91 implementation)

Usage:
    from network_parser import parse_network_topology
    from multi_pair_chsh_runner import MultiPairCHSHRunner

    # Step 1: Parse network
    network = parse_network_topology("topology.json")

    # Step 2: Create runner
    runner = MultiPairCHSHRunner(network, efficiency=1.0, debug=False)

    # Step 3: Run CHSH games
    results = runner.run_chsh_games(rounds=1000)

    # Step 4: Run E91 protocol
    key_a, key_b, S = runner.run_e91_for_pair("alice_bob", rounds=10000)
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Any, Optional
import itertools

from network_module_E91 import (
    RefereeProtocol, generate_entanglement,
    E91_ALICE_BASES, E91_BOB_BASES, E91_CHSH_MAP, E91_KEY_PAIR
)


class MultiPairCHSHRunner:
    """
    Runs simultaneous CHSH games on a parsed network.

    Takes a network dictionary from network_parser and orchestrates
    CHSH games and E91 protocol execution.
    """

    def __init__(self, network: Dict[str, Any],
                 efficiency: float = 1.0,
                 guarantee_entanglement: bool = True,
                 debug: bool = False):
        """
        Initialize runner with parsed network.

        Args:
            network: Network dictionary from parse_network_topology()
            efficiency: Detector efficiency (0-1)
            guarantee_entanglement: Retry until entanglement succeeds
            debug: Enable debug output
        """
        self.network = network
        self.timeline = network['timeline']
        self.nodes = network['nodes']
        self.pairs = network['chsh_pairs']
        self.efficiency = efficiency
        self.guar_ent = guarantee_entanglement
        self.debug = debug

        # Find referee node
        self.referee = self._find_referee()

        # Initialize result storage for each pair
        self._init_pair_results()

    def _find_referee(self):
        """Find referee node in network."""
        for name, node_info in self.nodes.items():
            if 'referee' in name.lower() or node_info['type'] == 'service_node':
                return node_info['node']
        raise ValueError("No referee node found in network")

    def _init_pair_results(self):
        """Initialize result dictionaries for each pair."""
        for pair in self.pairs:
            pair['results'] = {(x, y): {"00": 0, "01": 0, "10": 0, "11": 0}
                              for x in [0, 1] for y in [0, 1]}
            pair['wins'] = 0
            pair['games_played'] = 0
            pair['referee_protocol'] = None

    def run_chsh_games(self, rounds: int = 100,
                      custom_angles: Optional[Dict[str, Tuple]] = None,
                      pairs_to_run: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run simultaneous CHSH games for multiple pairs.

        Args:
            rounds: Number of rounds per pair
            custom_angles: Dict {pair_id: (theta1, theta2, theta3, theta4)}
                          If None, uses angles from JSON or defaults to optimal
            pairs_to_run: List of pair IDs to run (None = all pairs)

        Returns:
            Dictionary with results per pair:
            {
                'pair_id': {
                    'wins': int,
                    'games': int,
                    'winrate': float,
                    'S_value': float,
                    'measurements': dict
                }
            }
        """
        # Reset results at the start of each run
        self._init_pair_results()

        # Determine which pairs to run
        if pairs_to_run is None:
            pairs_to_run = [p['pair_id'] for p in self.pairs]

        # Get pairs to process
        pairs_to_process = [p for p in self.pairs if p['pair_id'] in pairs_to_run]

        # Run rounds
        for round_num in range(rounds):
            for pair in pairs_to_process:
                # Generate entanglement for this pair
                ent_result = self._generate_entanglement(pair)

                # Skip this round if entanglement failed
                if ent_result is None and self.guar_ent:
                    continue

                # Get angles for this pair
                if custom_angles and pair['pair_id'] in custom_angles:
                    thetas = custom_angles[pair['pair_id']]
                else:
                    thetas = tuple(pair.get('chsh_angles', [0, np.pi/4, np.pi/8, 3*np.pi/8]))

                # Play CHSH round
                win = self._play_chsh_round(pair, *thetas)

                # Update statistics
                if win:
                    pair['wins'] += 1
                pair['games_played'] += 1

        # Compile and return results
        return self._compile_results(pairs_to_run)

    def _generate_entanglement(self, pair: Dict):
        """Generate entanglement for a pair. Returns None if entanglement fails after max retries."""
        player1 = pair['player1']
        player2 = pair['player2']
        bsm_node = pair['bsm_node']

        # Generate entanglement
        generate_entanglement(player1, player2, bsm_node)
        player1.protocols[0].start()
        player2.protocols[0].start()
        self.timeline.run()

        # Ensure entanglement if required
        if self.guar_ent:
            mem = player1.get_components_by_type('Memory')[0]
            max_retries = 10000  # Increased from 1000 to 10000
            retries = 0
            while mem.entangled_memory['node_id'] is None and retries < max_retries:
                generate_entanglement(player1, player2, bsm_node)
                player1.protocols[0].start()
                player2.protocols[0].start()
                self.timeline.run()
                retries += 1

            if mem.entangled_memory['node_id'] is None:
                # Skip this round instead of crashing
                if self.debug:
                    print(f"[WARNING] Failed to generate entanglement for pair {pair['pair_id']} after {max_retries} retries, skipping round")
                return None  # Signal that this round should be skipped

        return True  # Success

    def _play_chsh_round(self, pair: Dict, theta1, theta2, theta3, theta4) -> bool:
        """Play single CHSH round for a pair."""
        player1 = pair['player1']
        player2 = pair['player2']

        # Reset protocols and circuit
        player1.protocols = []
        player2.protocols = []
        self.referee.protocols = []  # Reset referee protocols too
        pair['circuit'].gates = []
        pair['circuit'].measured_qubits = []

        # Add protocols
        player1.resource_manager.add_player_protocol('prot_ref', 'referee')
        player2.resource_manager.add_player_protocol('prot_ref', 'referee')
        player1.resource_manager.add_alice_protocol(theta1, theta2)
        player2.resource_manager.add_bob_protocol(theta3, theta4)

        # Create referee protocol
        # Note: RefereeProtocol automatically adds itself to self.referee.protocols
        ref_prot = RefereeProtocol(
            self.referee,
            'prot_ref',  # Use same name as in original code
            self.timeline,
            [player1, player2],
            eff=self.efficiency,
            debug=self.debug,
            ge=self.guar_ent,
            results=pair['results']
        )
        pair['referee_protocol'] = ref_prot

        # Send input bits using referee node's protocol (same as original code)
        self.referee.protocols[0].sendBit(f'{player1.name}.pp', player1.name)
        self.referee.protocols[0].sendBit(f'{player2.name}.pp', player2.name)

        # Run timeline
        self.timeline.run()

        # Return result
        return self.referee.protocols[0].get_result()

    def _compile_results(self, pair_ids: List[str]) -> Dict[str, Any]:
        """Compile results from completed games."""
        results = {}

        for pair in self.pairs:
            if pair['pair_id'] not in pair_ids:
                continue

            # Compute CHSH S-value
            ref_prot = pair.get('referee_protocol')
            S = ref_prot.compute_chsh_s() if ref_prot else 0.0

            results[pair['pair_id']] = {
                'wins': pair['wins'],
                'games': pair['games_played'],
                'winrate': pair['wins'] / pair['games_played'] if pair['games_played'] > 0 else 0,
                'S_value': S,
                'measurements': pair['results'],
                'players': (pair['player1'].name, pair['player2'].name)
            }

        return results

    def run_e91_for_pair(self, pair_id: str, rounds: int = 10000,
                        verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
        """
        Run E91 QKD protocol for a specific pair.

        Args:
            pair_id: ID of the pair to run E91 on
            rounds: Number of E91 rounds
            verbose: Print results

        Returns:
            (key_alice, key_bob, S_value, chsh_data)
        """
        # Find the pair
        pair = None
        for p in self.pairs:
            if p['pair_id'] == pair_id:
                pair = p
                break

        if pair is None:
            raise ValueError(f"Pair {pair_id} not found in network")

        # Run E91 rounds
        all_a_basis = []
        all_b_basis = []
        all_a_bits = []
        all_b_bits = []

        for _ in range(rounds):
            # Random basis selection
            a_basis = np.random.randint(0, len(E91_ALICE_BASES))
            b_basis = np.random.randint(0, len(E91_BOB_BASES))

            # Run single E91 round
            _, _, a_bit, b_bit = self._e91_single_round(pair, a_basis, b_basis)

            all_a_basis.append(a_basis)
            all_b_basis.append(b_basis)
            all_a_bits.append(a_bit)
            all_b_bits.append(b_bit)

        # Convert to numpy arrays
        all_a_basis = np.array(all_a_basis)
        all_b_basis = np.array(all_b_basis)
        all_a_bits = np.array(all_a_bits)
        all_b_bits = np.array(all_b_bits)

        # Sift for key
        key_mask = (all_a_basis == E91_KEY_PAIR[0]) & (all_b_basis == E91_KEY_PAIR[1])
        key_alice = all_a_bits[key_mask]
        key_bob = all_b_bits[key_mask]

        # Sift for CHSH samples
        chsh_data = {(0, 0): [], (0, 1): [], (1, 0): [], (1, 1): []}
        for a_b, b_b, a_bit, b_bit in zip(all_a_basis, all_b_basis, all_a_bits, all_b_bits):
            if (a_b, b_b) in E91_CHSH_MAP:
                x, y = E91_CHSH_MAP[(a_b, b_b)]
                chsh_data[(x, y)].append((a_bit, b_bit))

        # Compute CHSH S-value
        S = self._compute_e91_s_value(chsh_data)

        if verbose:
            self._print_e91_results(pair_id, rounds, key_alice, key_bob, S, chsh_data)

        return key_alice, key_bob, S, chsh_data

    def _e91_single_round(self, pair: Dict, a_basis_idx: int, b_basis_idx: int):
        """Execute single E91 round."""
        player1 = pair['player1']
        player2 = pair['player2']

        # Generate entanglement
        self._generate_entanglement(pair)

        # Reset protocols and circuit
        player1.protocols = []
        player2.protocols = []
        pair['circuit'].gates = []
        pair['circuit'].measured_qubits = []

        # Add base protocols (no CHSH angles)
        player1.resource_manager.add_player_protocol('prot_ref', 'referee')
        player2.resource_manager.add_player_protocol('prot_ref', 'referee')
        player1.resource_manager.add_alice_protocol(0, 0)
        player2.resource_manager.add_bob_protocol(0, 0)

        # Apply protocols without message (no rotation)
        player1.protocols[1].applyGate(None)
        player2.protocols[1].applyGate(None)

        # Apply E91 measurement basis rotations
        phi_a = E91_ALICE_BASES[a_basis_idx]
        phi_b = E91_BOB_BASES[b_basis_idx]
        pair['circuit'].gates.append(['ry', [0], 2 * phi_a])
        pair['circuit'].gates.append(['ry', [1], 2 * phi_b])

        # Measure
        pair['circuit'].measure(0)
        pair['circuit'].measure(1)

        # Get quantum state keys
        key_a = player1.get_components_by_type('Memory')[0].qstate_key
        key_b = player2.get_components_by_type('Memory')[0].qstate_key

        # Run circuit
        res = self.timeline.quantum_manager.run_circuit(
            pair['circuit'], [key_a, key_b], random.random()
        )

        return a_basis_idx, b_basis_idx, int(res[0]), int(res[1])

    def _compute_e91_s_value(self, chsh_data: Dict) -> float:
        """Compute CHSH S-value from E91 data."""
        def expectation(pairs):
            if len(pairs) == 0:
                return 0.0
            e = sum(1 if a == b else -1 for a, b in pairs) / len(pairs)
            return max(min(e, 1.0), -1.0)

        E = {k: expectation(v) for k, v in chsh_data.items()}

        # Find optimal CHSH combination
        keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
        Es = [E[k] for k in keys]
        best_S = 0.0

        for signs in itertools.product([-1, 1], repeat=4):
            if signs[0] * signs[1] * signs[2] * signs[3] != -1:
                continue
            S_val = abs(sum(s * e for s, e in zip(signs, Es)))
            if S_val > best_S:
                best_S = S_val

        return best_S

    def _print_e91_results(self, pair_id, rounds, key_a, key_b, S, chsh_data):
        """Print E91 protocol results."""
        print("\n" + "="*80)
        print(f"E91 QKD PROTOCOL RESULTS - Pair: {pair_id}")
        print("="*80)
        print(f"Total rounds executed    : {rounds}")
        print(f"Key bits generated       : {len(key_a)}")
        print(f"Key generation rate      : {len(key_a)/rounds*100:.2f}%")
        print(f"\nCHSH Bell Test Results:")
        for k in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            print(f"  Setting {k}: {len(chsh_data[k]):5d} samples")
        print(f"\nCHSH S-value             : {S:.4f}")

        if S > 2.0:
            violation_pct = ((S - 2.0) / (2*np.sqrt(2) - 2.0)) * 100
            print(f"✓ Bell inequality violated ({violation_pct:.1f}% of quantum maximum)")
            print(f"✓ QKD key is secure")
        else:
            print(f"✗ No Bell violation (S ≤ 2)")
            print(f"✗ Key should be discarded - potential eavesdropper")

        print("="*80 + "\n")

    def print_chsh_results(self, results: Dict[str, Any]):
        """Pretty print CHSH game results."""
        print("\n" + "="*80)
        print("SIMULTANEOUS CHSH GAMES RESULTS")
        print("="*80)

        for pair_id, data in results.items():
            print(f"\n[Pair: {pair_id}]")
            print(f"  Players      : {data['players'][0]} ↔ {data['players'][1]}")
            print(f"  Games played : {data['games']}")
            print(f"  Wins         : {data['wins']}")
            print(f"  Win rate     : {data['winrate']:.4f}")
            print(f"  CHSH S-value : {data['S_value']:.4f}")

            if data['S_value'] > 2.0:
                violation_pct = ((data['S_value'] - 2.0) / (2*np.sqrt(2) - 2.0)) * 100
                print(f"  ✓ Bell violation ({violation_pct:.1f}% of max)")
            else:
                print(f"  ✗ No Bell violation")

        print("\n" + "="*80 + "\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    from network_parser import parse_network_topology

    print("Multi-Pair CHSH Runner Example\n")

    # Parse network
    network = parse_network_topology("network_topologies/multi_pair_sequence_compliant.json")

    print(f"Loaded network with {len(network['chsh_pairs'])} CHSH pairs\n")

    # Create runner
    runner = MultiPairCHSHRunner(network, efficiency=1.0, debug=False)

    # Run CHSH games
    print("Running CHSH games (1000 rounds)...")
    chsh_results = runner.run_chsh_games(rounds=1000)
    runner.print_chsh_results(chsh_results)

    # Run E91 for first pair
    if network['chsh_pairs']:
        pair_id = network['chsh_pairs'][0]['pair_id']
        print(f"\nRunning E91 QKD for pair: {pair_id}")
        key_a, key_b, S, chsh_data = runner.run_e91_for_pair(pair_id, rounds=5000)