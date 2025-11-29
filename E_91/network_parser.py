"""
Network Topology Parser for SeQUeNCe
=====================================
Parses JSON topology files and creates SeQUeNCe network components.

Returns a dictionary containing all network resources that can be used
by other modules (CHSH games, E91 protocol, etc.)

Usage:
    from network_parser import parse_network_topology

    network = parse_network_topology("topology.json")

    # Access components:
    timeline = network['timeline']
    nodes = network['nodes']
    alice = network['nodes']['alice']
    pairs = network['chsh_pairs']
"""

import json
import numpy as np
from typing import Dict, List, Any, Optional
from sequence.kernel.timeline import Timeline
from sequence.topology.node import Node, BSMNode
from sequence.components.optical_channel import QuantumChannel, ClassicalChannel

from network_module_E91 import CustomCircuit, PlayerNode


class NetworkTopologyParser:
    """
    Parses JSON topology files into SeQUeNCe network components.
    """

    def __init__(self, json_path: str):
        """
        Initialize parser with JSON file.

        Args:
            json_path: Path to JSON topology configuration file
        """
        self.json_path = json_path
        self.config = None
        self.timeline = None
        self.nodes = {}
        self.quantum_channels = {}
        self.classical_channels = {}
        self.chsh_pairs = []

    def parse(self) -> Dict[str, Any]:
        """
        Parse JSON and build network.

        Returns:
            Dictionary containing:
            {
                'timeline': Timeline,
                'nodes': {name: node_obj},
                'quantum_channels': {name: channel_obj},
                'classical_channels': {name: channel_obj},
                'chsh_pairs': [pair_configs],
                'config': original_json_dict
            }
        """
        # Load JSON
        with open(self.json_path, 'r') as f:
            self.config = json.load(f)

        # Create timeline
        stop_time = self.config.get('stop_time', 10e12)
        self.timeline = Timeline(stop_time=stop_time)

        # Parse nodes (but don't create PlayerNodes yet - need circuits)
        self._parse_nodes()

        # Parse CHSH pairs (creates PlayerNodes with circuits AND quantum channels)
        self._parse_chsh_pairs()

        # Create classical channels (after all nodes exist)
        self._parse_classical_channels()

        # Initialize timeline to set up all channels
        self.timeline.init()

        # Return network dictionary
        return {
            'timeline': self.timeline,
            'nodes': self.nodes,
            'quantum_channels': self.quantum_channels,
            'classical_channels': self.classical_channels,
            'chsh_pairs': self.chsh_pairs,
            'config': self.config
        }

    def _parse_nodes(self):
        """Parse node definitions from JSON."""
        for node_def in self.config.get('all_node', []):
            name = node_def['name']
            node_type = node_def['type']

            if node_type == 'end_node':
                # Store config for later (PlayerNode creation happens in _parse_chsh_pairs)
                self.nodes[name] = {
                    'type': 'end_node',
                    'config': node_def,
                    'node': None  # Will be created later
                }

            elif node_type == 'bsm_node':
                # Store config, create BSM later when we know which players to connect
                self.nodes[name] = {
                    'type': 'bsm_node',
                    'config': node_def,
                    'node': None
                }

            elif node_type == 'service_node':
                # Create service node immediately (like referee)
                node = Node(name, self.timeline)
                self.nodes[name] = {
                    'type': 'service_node',
                    'config': node_def,
                    'node': node
                }

    def _parse_chsh_pairs(self):
        """
        Parse CHSH pair definitions and create PlayerNodes with circuits.
        This is where end_nodes become PlayerNodes.
        """
        for pair_def in self.config.get('chsh_pairs', []):
            pair_id = pair_def['pair_id']
            p1_name = pair_def['player1']
            p2_name = pair_def['player2']
            bsm_name = pair_def['bsm_node']

            # Create shared circuit for this pair
            circuit = CustomCircuit(size=2)

            # Get node configs
            p1_config = self.nodes[p1_name]['config']
            p2_config = self.nodes[p2_name]['config']
            bsm_config = self.nodes[bsm_name]['config']

            # Create PlayerNodes
            player1 = PlayerNode(
                name=p1_name,
                tl=self.timeline,
                circ=circuit,
                reg=0,  # qubit index 0
                fid=p1_config.get('memo_fidelity', 1.0),
                eff=p1_config.get('memo_efficiency', 1.0),
                coh=p1_config.get('memo_coherence_time', -1)
            )

            player2 = PlayerNode(
                name=p2_name,
                tl=self.timeline,
                circ=circuit,
                reg=1,  # qubit index 1
                fid=p2_config.get('memo_fidelity', 1.0),
                eff=p2_config.get('memo_efficiency', 1.0),
                coh=p2_config.get('memo_coherence_time', -1)
            )

            # Create BSM node
            bsm_node = BSMNode(bsm_name, self.timeline, [p1_name, p2_name])

            # Configure BSM efficiency
            bsm = bsm_node.get_components_by_type('SingleAtomBSM')[0]
            bsm.update_detectors_params('efficiency',
                                       bsm_config.get('bsm_efficiency', 1.0))

            # Update nodes dictionary
            self.nodes[p1_name]['node'] = player1
            self.nodes[p2_name]['node'] = player2
            self.nodes[bsm_name]['node'] = bsm_node

            # Create quantum channels for this pair NOW (nodes exist)
            for qconn in self.config.get('all_q_connect', []):
                if (qconn['node_1'] == p1_name and qconn['node_2'] == bsm_name) or \
                   (qconn['node_1'] == p2_name and qconn['node_2'] == bsm_name):

                    src_node = self.nodes[qconn['node_1']]['node']
                    dst_node = self.nodes[qconn['node_2']]['node']
                    channel_name = f"qc_{qconn['node_1']}_{qconn['node_2']}"

                    qc = QuantumChannel(
                        name=channel_name,
                        timeline=self.timeline,
                        attenuation=qconn.get('attenuation', 0.0),
                        distance=qconn.get('distance', 1000)
                    )
                    qc.set_ends(src_node, dst_node.name)
                    self.quantum_channels[channel_name] = qc

            # Store pair information
            pair_info = {
                'pair_id': pair_id,
                'player1': player1,
                'player2': player2,
                'bsm_node': bsm_node,
                'circuit': circuit,
                'chsh_angles': pair_def.get('chsh_angles',
                                           [0, np.pi/4, np.pi/8, 3*np.pi/8])
            }
            self.chsh_pairs.append(pair_info)

    def _parse_quantum_channels(self):
        """Create quantum channels from configuration."""
        for qconn in self.config.get('all_q_connect', []):
            node1_name = qconn['node_1']
            node2_name = qconn['node_2']

            node1 = self.nodes[node1_name]['node']
            node2 = self.nodes[node2_name]['node']

            if node1 is None or node2 is None:
                print(f"Warning: Skipping quantum channel {node1_name}->{node2_name} (node not created)")
                continue

            channel_name = f"qc_{node1_name}_{node2_name}"

            qc = QuantumChannel(
                name=channel_name,
                timeline=self.timeline,
                attenuation=qconn.get('attenuation', 0.0),
                distance=qconn.get('distance', 1000)
            )
            qc.set_ends(node1, node2.name)

            self.quantum_channels[channel_name] = qc

    def _parse_classical_channels(self):
        """
        Create all-to-all classical channels between nodes.
        Required for referee communication.
        """
        # Get all actual node objects
        node_objects = [v['node'] for v in self.nodes.values() if v['node'] is not None]

        for i, node_i in enumerate(node_objects):
            for j, node_j in enumerate(node_objects):
                if i >= j:  # Skip self and duplicates
                    continue

                # Bidirectional channels
                # i -> j
                cc_name_ij = f"cc_{node_i.name}_{node_j.name}"
                cc_ij = ClassicalChannel(cc_name_ij, self.timeline, 1000, 1e8)
                cc_ij.set_ends(node_i, node_j.name)
                self.classical_channels[cc_name_ij] = cc_ij

                # j -> i
                cc_name_ji = f"cc_{node_j.name}_{node_i.name}"
                cc_ji = ClassicalChannel(cc_name_ji, self.timeline, 1000, 1e8)
                cc_ji.set_ends(node_j, node_i.name)
                self.classical_channels[cc_name_ji] = cc_ji


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================

def parse_network_topology(json_path: str) -> Dict[str, Any]:
    """
    Parse network topology from JSON file.

    Args:
        json_path: Path to JSON topology file

    Returns:
        Dictionary containing all network components
    """
    parser = NetworkTopologyParser(json_path)
    return parser.parse()


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_node_by_name(network: Dict, name: str):
    """Get node object by name from network dictionary."""
    return network['nodes'].get(name, {}).get('node')


def get_pair_by_id(network: Dict, pair_id: str) -> Optional[Dict]:
    """Get CHSH pair configuration by ID."""
    for pair in network['chsh_pairs']:
        if pair['pair_id'] == pair_id:
            return pair
    return None


def print_network_summary(network: Dict):
    """Print summary of parsed network."""
    print("="*80)
    print("NETWORK TOPOLOGY SUMMARY")
    print("="*80)

    print(f"\nTimeline: {network['timeline']}")
    print(f"Stop time: {network['timeline'].stop_time}")

    print(f"\nNodes ({len(network['nodes'])}):")
    for name, node_info in network['nodes'].items():
        node_type = node_info['type']
        node_obj = node_info['node']
        status = "✓" if node_obj else "✗"
        print(f"  {status} {name} ({node_type})")

    print(f"\nQuantum Channels ({len(network['quantum_channels'])}):")
    for ch_name in network['quantum_channels'].keys():
        print(f"  • {ch_name}")

    print(f"\nCHSH Pairs ({len(network['chsh_pairs'])}):")
    for pair in network['chsh_pairs']:
        p1 = pair['player1'].name
        p2 = pair['player2'].name
        print(f"  • {pair['pair_id']}: {p1} ↔ {p2}")

    print("="*80)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        json_file = sys.argv[1]
    else:
        json_file = "network_topologies/multi_pair_sequence_compliant.json"

    print(f"Parsing: {json_file}\n")

    # Parse network
    network = parse_network_topology(json_file)

    # Print summary
    print_network_summary(network)

    # Access examples
    print("\n" + "="*80)
    print("USAGE EXAMPLES")
    print("="*80)

    print("\n# Get timeline:")
    print(f"timeline = network['timeline']")

    print("\n# Get a specific node:")
    print(f"alice = get_node_by_name(network, 'alice')")

    print("\n# Get all CHSH pairs:")
    print(f"pairs = network['chsh_pairs']")

    print("\n# Get specific pair:")
    print(f"pair = get_pair_by_id(network, 'alice_bob')")

    print("\n# Access pair components:")
    print("if network['chsh_pairs']:")
    print("    pair = network['chsh_pairs'][0]")
    print("    player1 = pair['player1']")
    print("    player2 = pair['player2']")
    print("    circuit = pair['circuit']")
    print("    bsm = pair['bsm_node']")

    print("\n" + "="*80)
