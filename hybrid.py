"""
Hybrid algorithm implementation for traffic routing
Combines multiple algorithms for optimal performance
"""

import networkx as nx
import time
from typing import List, Tuple, Optional, Dict
import numpy as np
from baseline import BaselineAlgorithm
from gbfs import GreedyBestFirstSearch
from aco import AntColonyOptimization


class HybridAlgorithm:
    """Hybrid algorithm combining multiple pathfinding approaches"""
    
    def __init__(self, graph: nx.MultiDiGraph, 
                 use_baseline: bool = True,
                 use_gbfs: bool = True,
                 use_aco: bool = True,
                 gbfs_heuristic: str = "haversine",
                 aco_params: Dict = None):
        """
        Initialize hybrid algorithm
        
        Args:
            graph: NetworkX MultiDiGraph with weighted edges
            use_baseline: Whether to include baseline (Dijkstra) algorithm
            use_gbfs: Whether to include Greedy Best-First Search
            use_aco: Whether to include Ant Colony Optimization
            gbfs_heuristic: Heuristic type for GBFS
            aco_params: Parameters for ACO algorithm
        """
        self.graph = graph
        self.name = "Hybrid Algorithm"
        
        # Initialize component algorithms
        self.algorithms = {}
        
        if use_baseline:
            self.algorithms['baseline'] = BaselineAlgorithm(graph)
        
        if use_gbfs:
            self.algorithms['gbfs'] = GreedyBestFirstSearch(graph, gbfs_heuristic)
        
        if use_aco:
            aco_default_params = {
                'num_ants': 20,
                'num_iterations': 30,
                'alpha': 1.0,
                'beta': 2.0,
                'rho': 0.5,
                'q0': 0.9
            }
            if aco_params:
                aco_default_params.update(aco_params)
            
            self.algorithms['aco'] = AntColonyOptimization(graph, **aco_default_params)
    
    def find_shortest_path(self, start: int, end: int, 
                          strategy: str = "best_of_all") -> Tuple[List[int], float, Dict]:
        """
        Find shortest path using hybrid approach
        
        Args:
            start: Starting node ID
            end: Destination node ID
            strategy: Strategy to use ('best_of_all', 'cascade', 'weighted_vote')
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        start_time = time.time()
        
        if strategy == "best_of_all":
            return self._best_of_all_strategy(start, end, start_time)
        elif strategy == "cascade":
            return self._cascade_strategy(start, end, start_time)
        elif strategy == "weighted_vote":
            return self._weighted_vote_strategy(start, end, start_time)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def _best_of_all_strategy(self, start: int, end: int, start_time: float) -> Tuple[List[int], float, Dict]:
        """
        Run all algorithms and return the best result
        
        Args:
            start: Starting node ID
            end: Destination node ID
            start_time: Start time for execution tracking
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        results = []
        algorithm_times = {}
        
        # Run all algorithms
        for name, algorithm in self.algorithms.items():
            try:
                path, distance, info = algorithm.find_shortest_path(start, end)
                results.append((path, distance, info, name))
                algorithm_times[name] = info['execution_time']
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue
        
        # Find best result
        if not results:
            end_time = time.time()
            execution_info = {
                'algorithm': self.name,
                'execution_time': end_time - start_time,
                'path_length': 0,
                'total_distance': float('inf'),
                'nodes_visited': 0,
                'success': False,
                'error': 'All algorithms failed',
                'strategy': 'best_of_all'
            }
            return [], float('inf'), execution_info
        
        # Sort by distance (best first)
        results.sort(key=lambda x: x[1])
        best_path, best_distance, best_info, best_algorithm = results[0]
        
        end_time = time.time()
        total_execution_time = end_time - start_time
        
        execution_info = {
            'algorithm': self.name,
            'execution_time': total_execution_time,
            'path_length': best_info['path_length'],
            'total_distance': best_distance,
            'nodes_visited': best_info['nodes_visited'],
            'success': best_info['success'],
            'strategy': 'best_of_all',
            'best_algorithm': best_algorithm,
            'algorithm_times': algorithm_times,
            'all_results': [(r[3], r[1], r[2]['success']) for r in results]
        }
        
        return best_path, best_distance, execution_info
    
    def _cascade_strategy(self, start: int, end: int, start_time: float) -> Tuple[List[int], float, Dict]:
        """
        Run algorithms in cascade, stopping at first success
        
        Args:
            start: Starting node ID
            end: Destination node ID
            start_time: Start time for execution tracking
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        # Order algorithms by speed (fastest first)
        algorithm_order = ['gbfs', 'baseline', 'aco']
        
        for name in algorithm_order:
            if name in self.algorithms:
                try:
                    path, distance, info = self.algorithms[name].find_shortest_path(start, end)
                    
                    if info['success']:
                        end_time = time.time()
                        total_execution_time = end_time - start_time
                        
                        execution_info = {
                            'algorithm': self.name,
                            'execution_time': total_execution_time,
                            'path_length': info['path_length'],
                            'total_distance': distance,
                            'nodes_visited': info['nodes_visited'],
                            'success': True,
                            'strategy': 'cascade',
                            'successful_algorithm': name,
                            'algorithm_time': info['execution_time']
                        }
                        
                        return path, distance, execution_info
                        
                except Exception as e:
                    print(f"Error in {name}: {e}")
                    continue
        
        # No algorithm succeeded
        end_time = time.time()
        execution_info = {
            'algorithm': self.name,
            'execution_time': end_time - start_time,
            'path_length': 0,
            'total_distance': float('inf'),
            'nodes_visited': 0,
            'success': False,
            'error': 'All algorithms failed',
            'strategy': 'cascade'
        }
        
        return [], float('inf'), execution_info
    
    def _weighted_vote_strategy(self, start: int, end: int, start_time: float) -> Tuple[List[int], float, Dict]:
        """
        Use weighted voting to combine results from multiple algorithms
        
        Args:
            start: Starting node ID
            end: Destination node ID
            start_time: Start time for execution tracking
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        # Algorithm weights (can be adjusted based on performance)
        weights = {
            'baseline': 0.4,  # High weight for optimality
            'gbfs': 0.3,      # Medium weight for speed
            'aco': 0.3        # Medium weight for exploration
        }
        
        results = []
        algorithm_times = {}
        
        # Run all algorithms
        for name, algorithm in self.algorithms.items():
            try:
                path, distance, info = algorithm.find_shortest_path(start, end)
                results.append((path, distance, info, name))
                algorithm_times[name] = info['execution_time']
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue
        
        if not results:
            end_time = time.time()
            execution_info = {
                'algorithm': self.name,
                'execution_time': end_time - start_time,
                'path_length': 0,
                'total_distance': float('inf'),
                'nodes_visited': 0,
                'success': False,
                'error': 'All algorithms failed',
                'strategy': 'weighted_vote'
            }
            return [], float('inf'), execution_info
        
        # Calculate weighted scores
        successful_results = [(r, weights.get(r[3], 0.1)) for r in results if r[2]['success']]
        
        if not successful_results:
            # No successful results, return first result
            best_path, best_distance, best_info, best_algorithm = results[0]
        else:
            # Select result with highest weighted score
            best_result = max(successful_results, key=lambda x: x[1])
            best_path, best_distance, best_info, best_algorithm = best_result[0]
        
        end_time = time.time()
        total_execution_time = end_time - start_time
        
        execution_info = {
            'algorithm': self.name,
            'execution_time': total_execution_time,
            'path_length': best_info['path_length'],
            'total_distance': best_distance,
            'nodes_visited': best_info['nodes_visited'],
            'success': best_info['success'],
            'strategy': 'weighted_vote',
            'selected_algorithm': best_algorithm,
            'algorithm_times': algorithm_times,
            'weights_used': weights
        }
        
        return best_path, best_distance, execution_info
    
    def find_multiple_paths(self, start: int, end: int, k: int = 3, 
                           strategy: str = "best_of_all") -> List[Tuple[List[int], float, Dict]]:
        """
        Find k different paths using hybrid approach
        
        Args:
            start: Starting node ID
            end: Destination node ID
            k: Number of paths to find
            strategy: Strategy to use
            
        Returns:
            List of tuples (path, distance, execution_info)
        """
        results = []
        used_paths = set()
        
        # Try each algorithm to get diverse paths
        for name, algorithm in self.algorithms.items():
            if len(results) >= k:
                break
                
            try:
                paths = algorithm.find_multiple_paths(start, end, k - len(results))
                
                for path, distance, info in paths:
                    if info['success']:
                        path_tuple = tuple(path)
                        if path_tuple not in used_paths:
                            used_paths.add(path_tuple)
                            # Update info to reflect hybrid nature
                            info['algorithm'] = f"{self.name} ({name})"
                            info['strategy'] = strategy
                            results.append((path, distance, info))
                            
                            if len(results) >= k:
                                break
                                
            except Exception as e:
                print(f"Error in {name}: {e}")
                continue
        
        return results
    
    def get_algorithm_info(self) -> Dict:
        """
        Get information about the hybrid algorithm
        
        Returns:
            Dictionary with algorithm information
        """
        component_info = {}
        for name, algorithm in self.algorithms.items():
            component_info[name] = algorithm.get_algorithm_info()
        
        return {
            'name': self.name,
            'description': 'Hybrid algorithm combining multiple pathfinding approaches',
            'components': list(self.algorithms.keys()),
            'component_info': component_info,
            'strategies': ['best_of_all', 'cascade', 'weighted_vote']
        }


def main():
    """Main function to test hybrid algorithm"""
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
    
    # Initialize hybrid algorithm
    hybrid = HybridAlgorithm(loader.weighted_graph)
    
    # Get random start and end points
    nodes = loader.get_random_nodes(2)
    if len(nodes) >= 2:
        start, end = nodes[0], nodes[1]
        
        # Test different strategies
        strategies = ['best_of_all', 'cascade', 'weighted_vote']
        
        for strategy in strategies:
            print(f"\nTesting Hybrid algorithm with {strategy} strategy:")
            
            path, distance, info = hybrid.find_shortest_path(start, end, strategy)
            
            print(f"  Path found: {info['success']}")
            print(f"  Path length: {info['path_length']} nodes")
            print(f"  Total distance: {distance:.2f} meters")
            print(f"  Execution time: {info['execution_time']:.4f} seconds")
            
            if 'best_algorithm' in info:
                print(f"  Best algorithm: {info['best_algorithm']}")
            if 'selected_algorithm' in info:
                print(f"  Selected algorithm: {info['selected_algorithm']}")


if __name__ == "__main__":
    main()
