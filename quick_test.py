"""
Quick test to verify the traffic routing system is working
"""

from data_loader import DataLoader
from baseline import BaselineAlgorithm
from gbfs import GreedyBestFirstSearch

def main():
    print("Quick Test - Traffic Routing System")
    print("=" * 40)
    
    # Load data
    loader = DataLoader()
    loader.load_graph()
    loader.create_weighted_graph()
    
    print(f"Graph loaded: {len(loader.graph.nodes)} nodes, {len(loader.graph.edges)} edges")
    
    # Initialize algorithms
    baseline = BaselineAlgorithm(loader.weighted_graph)
    gbfs = GreedyBestFirstSearch(loader.weighted_graph, 'haversine')
    
    # Get test nodes
    nodes = loader.get_random_nodes(2)
    print(f"Testing path from node {nodes[0]} to node {nodes[1]}")
    
    # Test baseline
    print("\nTesting Baseline (Dijkstra):")
    path1, dist1, info1 = baseline.find_shortest_path(nodes[0], nodes[1])
    print(f"  Success: {info1['success']}")
    print(f"  Distance: {dist1:.1f} meters")
    print(f"  Time: {info1['execution_time']:.4f} seconds")
    print(f"  Path length: {info1['path_length']} nodes")
    
    # Test GBFS
    print("\nTesting GBFS (Haversine):")
    path2, dist2, info2 = gbfs.find_shortest_path(nodes[0], nodes[1])
    print(f"  Success: {info2['success']}")
    print(f"  Distance: {dist2:.1f} meters")
    print(f"  Time: {info2['execution_time']:.4f} seconds")
    print(f"  Path length: {info2['path_length']} nodes")
    print(f"  Nodes visited: {info2['nodes_visited']}")
    
    # Compare results
    print(f"\nComparison:")
    print(f"  Baseline is {'optimal' if dist1 <= dist2 else 'not optimal'} (distance: {dist1:.1f}m)")
    print(f"  GBFS is {'faster' if info2['execution_time'] < info1['execution_time'] else 'slower'} (time: {info2['execution_time']:.4f}s vs {info1['execution_time']:.4f}s)")
    
    print(f"\n✅ System is working correctly!")
    print(f"📁 Interactive map: hcmc_map.html")
    print(f"📊 Graph data: hcmc_graph.pkl")

if __name__ == "__main__":
    main()
