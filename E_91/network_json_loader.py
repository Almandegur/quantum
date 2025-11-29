"""
JSON Network Topology Loader for E91 Game
==========================================
Completely separate from Game class - zero modifications needed.
Just replaces the hardcoded setup with JSON-loaded configuration.
"""

import json
from typing import Dict, Any, Optional
from sequence.kernel.timeline import Timeline
from sequence.topology.node import Node, BSMNode
from sequence.components.optical_channel import QuantumChannel, ClassicalChannel


class NetworkTopologyLoader:
    """Loads network topology from JSON and builds SeQuence components."""

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.config = None
        self.timeline = None

    def load_config(self) -> Dict[str, Any]:
        """Load and parse JSON configuration."""
        with open(self.json_path, 'r') as f:
            self.config = json.load(f)
        return self.config

    def build_network(self) -> Dict[str, Any]:
        """
        Build complete network from JSON.

        Returns:
            dict with keys:
                - 'alice': PlayerNode
                - 'bob': PlayerNode
                - 'ent_node': BSMNode
                - 'ref': Node
                - 'timeline': Timeline
                - 'shared_circ': CustomCircuit
                - 'metadata': dict (from JSON)
        """
        if self.config is None:
            self.load_config()

        # Create timeline
        self.timeline = Timeline()

        # Import here to avoid circular dependency
        from network_module_E91 import CustomCircuit, PlayerNode

        # Get topology config
        topo = self.config.get('topology', {})
        nodes_config = topo.get('nodes', {})
        links_config = topo.get('links', [])
        params = self.config.get('parameters', {})

        # Create shared circuit
        shared_circ = CustomCircuit(size=2)

        # Build nodes
        alice_cfg = nodes_config.get('alice', {})
        bob_cfg = nodes_config.get('bob', {})
        ent_cfg = nodes_config.get('entanglement_node', {})
        ref_cfg = nodes_config.get('referee', {})

        # Create Alice
        alice = PlayerNode(
            name=alice_cfg.get('name', 'alice'),
            timeline=self.timeline,
            circuit=shared_circ,
            player_num=0,
            fid=params.get('fidelity', 1.0)
        )

        # Create Bob
        bob = PlayerNode(
            name=bob_cfg.get('name', 'bob'),
            timeline=self.timeline,
            circuit=shared_circ,
            player_num=1,
            fid=params.get('fidelity', 1.0)
        )

        # Create entanglement node
        ent_node = BSMNode(
            name=ent_cfg.get('name', 'ent_node'),
            timeline=self.timeline,
            other_nodes=[alice.name, bob.name]
        )

        # Configure BSM detector
        bsm = ent_node.get_components_by_type('SingleAtomBSM')[0]
        bsm.update_detectors_params('efficiency', params.get('detector_efficiency', 1.0))

        # Create referee
        referee = Node(name=ref_cfg.get('name', 'ref'), timeline=self.timeline)

        # Build quantum and classical channels from links
        nodes_dict = {
            'alice': alice,
            'bob': bob,
            'entanglement_node': ent_node,
            'referee': referee
        }

        for link in links_config:
            src_name = link['source']
            dst_name = link['destination']
            link_type = link['type']

            src_node = nodes_dict.get(src_name)
            dst_node = nodes_dict.get(dst_name)

            if src_node is None or dst_node is None:
                print(f"Warning: Unknown node in link {src_name} -> {dst_name}")
                continue

            if link_type == 'quantum':
                # Create quantum channel
                distance = link.get('distance', 1000)  # meters
                attenuation = link.get('attenuation', 0)  # dB/km

                qc = QuantumChannel(
                    name=f'qc_{src_name}_{dst_name}',
                    timeline=self.timeline,
                    attenuation=attenuation,
                    distance=distance
                )
                qc.set_ends(src_node, dst_node.name)

            elif link_type == 'classical':
                # Create classical channel
                delay = link.get('delay', 1000)  # ps
                distance = link.get('distance', 1e8)  # m

                cc = ClassicalChannel(
                    name=f'cc_{src_name}_{dst_name}',
                    timeline=self.timeline,
                    delay=delay,
                    distance=distance
                )
                cc.set_ends(src_node, dst_node.name)

        # Also create all-to-all classical channels for referee communication
        all_nodes = [alice, bob, ent_node, referee]
        for i in range(len(all_nodes)):
            for j in range(len(all_nodes)):
                if i != j:
                    # Check if already exists
                    cc_name = f'cc_{all_nodes[i].name}_{all_nodes[j].name}'
                    existing = [ch for ch in self.timeline.entities
                               if hasattr(ch, 'name') and ch.name == cc_name]
                    if not existing:
                        cc = ClassicalChannel(
                            name=cc_name,
                            timeline=self.timeline,
                            delay=1000,
                            distance=1e8
                        )
                        cc.set_ends(all_nodes[i], all_nodes[j].name)

        return {
            'alice': alice,
            'bob': bob,
            'ent_node': ent_node,
            'ref': referee,
            'timeline': self.timeline,
            'shared_circ': shared_circ,
            'nodes': [alice, bob, ent_node, referee],
            'metadata': self.config.get('metadata', {})
        }


# ============================================================================
# FACTORY FUNCTION - This is what you'll use in your main code
# ============================================================================

def create_game_from_json(json_path: str, **game_kwargs) -> 'Game':
    """
    Factory function to create a Game with JSON topology.

    Args:
        json_path: Path to JSON topology file
        **game_kwargs: Additional arguments for Game() constructor

    Returns:
        Game instance pre-configured with JSON network

    Example:
        game = create_game_from_json("topologies/linear.json", debug=True, fid=0.95)
        result = game.run_e91(num_rounds=1000)
    """
    from network_module_E91 import Game

    # Load network from JSON
    loader = NetworkTopologyLoader(json_path)
    network = loader.build_network()

    # Create Game instance (normal constructor, no changes)
    game = Game(**game_kwargs)

    # Inject the JSON-built network components
    # This is the ONLY modification - we're replacing what setup() would create
    game.tl = network['timeline']
    game.shared_circ = network['shared_circ']
    game.a = network['alice']
    game.b = network['bob']
    game.ent_node = network['ent_node']
    game.r = network['ref']
    game.nodes = network['nodes']
    game.bsm = game.ent_node.get_components_by_type('SingleAtomBSM')[0]

    # Store metadata for reference
    game._json_metadata = network['metadata']
    game._json_path = json_path

    return game


# ============================================================================
# CONVENIENCE WRAPPER CLASS (Optional - for cleaner API)
# ============================================================================

class JSONGame:
    """
    Wrapper around Game that automatically uses JSON topology.
    Provides exact same interface as Game but with JSON backend.
    """

    def __init__(self, json_path: str, **game_kwargs):
        """
        Args:
            json_path: Path to JSON topology file
            **game_kwargs: Same arguments as Game() constructor
        """
        self.json_path = json_path
        self.game_kwargs = game_kwargs
        self._game = None

    def __getattr__(self, name):
        """Delegate all method calls to underlying Game instance."""
        if self._game is None:
            self._game = create_game_from_json(self.json_path, **self.game_kwargs)
        return getattr(self._game, name)

    def setup(self):
        """Override setup to use JSON instead of hardcoded."""
        # Create fresh instance with JSON network
        self._game = create_game_from_json(self.json_path, **self.game_kwargs)
        return self._game

    @property
    def metadata(self):
        """Access JSON metadata."""
        if self._game is None:
            self.setup()
        return getattr(self._game, '_json_metadata', {})


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

if __name__ == "__main__":
    # Example 1: Using factory function (recommended)
    print("="*80)
    print("Example 1: Factory Function")
    print("="*80)

    game1 = create_game_from_json(
        "network_topologies/linear_3node.json",
        debug=True,
        fid=0.95
    )

    # Use exactly like normal Game
    key_a, key_b, S, chsh = game1.run_e91(num_rounds=100, verbose=True)
    print(f"S-parameter: {S:.4f}")
    print(f"Metadata: {game1._json_metadata}")


    # Example 2: Using JSONGame wrapper (alternative)
    print("\n" + "="*80)
    print("Example 2: JSONGame Wrapper")
    print("="*80)

    game2 = JSONGame("network_topologies/star_network.json", debug=False, fid=0.90)
    result = game2.run_e91(num_rounds=100, verbose=True)
    print(f"Network: {game2.metadata.get('name', 'Unknown')}")


    # Example 3: Testing multiple topologies
    print("\n" + "="*80)
    print("Example 3: Multiple Topologies")
    print("="*80)

    topologies = [
        "network_topologies/linear_3node.json",
        "network_topologies/star_network.json",
        "network_topologies/mesh_network.json"
    ]

    for topo_path in topologies:
        try:
            game = create_game_from_json(topo_path, fid=0.95)
            _, _, S, _ = game.run_e91(num_rounds=500, verbose=False)
            print(f"{topo_path}: S={S:.4f}")
        except FileNotFoundError:
            print(f"{topo_path}: File not found (skipping)")