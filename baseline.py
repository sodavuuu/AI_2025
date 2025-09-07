"""
Baseline algorithm implementation for traffic routing
Implements Dijkstra's algorithm as the baseline for comparison
"""

import networkx as nx
import time
from typing import List, Tuple, Optional, Dict
import numpy as np


class BaselineAlgorithm:
    """Baseline implementation using Dijkstra's algorithm"""
    
    def __init__(self, graph: nx.MultiDiGraph):
        """
        Initialize baseline algorithm with graph
        
        Args:
            graph: NetworkX MultiDiGraph with weighted edges
        """
        self.graph = graph
        self.name = "Dijkstra (Baseline)"
    
    def find_shortest_path(self, start: int, end: int) -> Tuple[List[int], float, Dict]:
        """
        Find shortest path using Dijkstra's algorithm
        
        Args:
            start: Starting node ID
            end: Destination node ID
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        start_time = time.time()
        
        try:
            # Use NetworkX's built-in Dijkstra implementation
            path = nx.shortest_path(
                self.graph, 
                start, 
                end, 
                weight='weight',
                method='dijkstra'
            )
            
            # Calculate total distance
            total_distance = 0
            for i in range(len(path) - 1):
                edge_data = self.graph[path[i]][path[i+1]]
                # Get the first edge data (since it's a MultiDiGraph)
                edge_weight = list(edge_data.values())[0].get('weight', 0)
                total_distance += edge_weight
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            execution_info = {
                'algorithm': self.name,
                'execution_time': execution_time,
                'path_length': len(path),
                'total_distance': total_distance,
                'nodes_visited': len(path),
                'success': True
            }
            
            return path, total_distance, execution_info
            
        except nx.NetworkXNoPath:
            end_time = time.time()
            execution_time = end_time - start_time
            
            execution_info = {
                'algorithm': self.name,
                'execution_time': execution_time,
                'path_length': 0,
                'total_distance': float('inf'),
                'nodes_visited': 0,
                'success': False,
                'error': 'No path found'
            }
            
            return [], float('inf'), execution_info
            
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            
            execution_info = {
                'algorithm': self.name,
                'execution_time': execution_time,
                'path_length': 0,
                'total_distance': float('inf'),
                'nodes_visited': 0,
                'success': False,
                'error': str(e)
            }
            
            return [], float('inf'), execution_info
    
    def find_multiple_paths(self, start: int, end: int, k: int = 3) -> List[Tuple[List[int], float, Dict]]:
        """
        Find k shortest paths using Yen's algorithm
        
        Args:
            start: Starting node ID
            end: Destination node ID
            k: Number of paths to find
            
        Returns:
            List of tuples (path, distance, execution_info)
        """
        start_time = time.time()
        
        try:
            # Use NetworkX's k shortest paths implementation
            paths = list(nx.shortest_simple_paths(
                self.graph, 
                start, 
                end, 
                weight='weight'
            ))
            
            results = []
            for i, path in enumerate(paths[:k]):
                # Calculate total distance
                total_distance = 0
                for j in range(len(path) - 1):
                    edge_data = self.graph[path[j]][path[j+1]]
                    edge_weight = list(edge_data.values())[0].get('weight', 0)
                    total_distance += edge_weight
                
                execution_info = {
                    'algorithm': f"{self.name} (Path {i+1})",
                    'execution_time': time.time() - start_time,
                    'path_length': len(path),
                    'total_distance': total_distance,
                    'nodes_visited': len(path),
                    'success': True
                }
                
                results.append((path, total_distance, execution_info))
            
            return results
            
        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            
            execution_info = {
                'algorithm': self.name,
                'execution_time': execution_time,
                'path_length': 0,
                'total_distance': float('inf'),
                'nodes_visited': 0,
                'success': False,
                'error': str(e)
            }
            
            return [([], float('inf'), execution_info)]
    
    def get_algorithm_info(self) -> Dict:
        """
        Get information about the algorithm
        
        Returns:
            Dictionary with algorithm information
        """
        return {
            'name': self.name,
            'description': 'Dijkstra\'s algorithm for finding shortest paths in weighted graphs',
            'time_complexity': 'O((V + E) log V)',
            'space_complexity': 'O(V)',
            'optimal': True,
            'heuristic': False
        }


def main():
    """Main function to test baseline algorithm"""
    from data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    if not loader.load_graph("hcmc_graph.pkl"):
        print("Loading graph from OSM...")
        loader.download_osm_data()
        loader.create_weighted_graph()
        loader.save_graph()
    else:
        # Ensure weighted graph is created
        loader.create_weighted_graph()
    
    # Initialize algorithm
    baseline = BaselineAlgorithm(loader.weighted_graph)
    
    # Get random start and end points
    nodes = loader.get_random_nodes(2)
    if len(nodes) >= 2:
        start, end = nodes[0], nodes[1]
        
        print(f"Testing baseline algorithm from node {start} to node {end}")
        
        # Find shortest path
        path, distance, info = baseline.find_shortest_path(start, end)
        
        print(f"\nResults:")
        print(f"  Path found: {info['success']}")
        print(f"  Path length: {info['path_length']} nodes")
        print(f"  Total distance: {distance:.2f} meters")
        print(f"  Execution time: {info['execution_time']:.4f} seconds")
        
        if info['success']:
            print(f"  Path: {path[:5]}{'...' if len(path) > 5 else ''}")


if __name__ == "__main__":
    main()
