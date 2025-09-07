"""
Greedy Best-First Search (GBFS) algorithm implementation for traffic routing
Uses heuristic-based search for faster pathfinding
"""

import networkx as nx
import time
import heapq
from typing import List, Tuple, Optional, Dict, Set
import numpy as np
import math


class GreedyBestFirstSearch:
    """Greedy Best-First Search implementation with heuristic functions"""
    
    def __init__(self, graph: nx.MultiDiGraph, heuristic_type: str = "euclidean"):
        """
        Initialize GBFS algorithm with graph and heuristic
        
        Args:
            graph: NetworkX MultiDiGraph with weighted edges
            heuristic_type: Type of heuristic ('euclidean', 'manhattan', 'haversine')
        """
        self.graph = graph
        self.heuristic_type = heuristic_type
        self.name = f"Greedy Best-First Search ({heuristic_type.title()})"
        self.nodes_visited = 0
        
    def _calculate_heuristic(self, node1: int, node2: int) -> float:
        """
        Calculate heuristic distance between two nodes
        
        Args:
            node1: First node ID
            node2: Second node ID
            
        Returns:
            Heuristic distance
        """
        try:
            # Get coordinates
            coord1 = (self.graph.nodes[node1]['y'], self.graph.nodes[node1]['x'])
            coord2 = (self.graph.nodes[node2]['y'], self.graph.nodes[node2]['x'])
            
            if self.heuristic_type == "euclidean":
                return math.sqrt(
                    (coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2
                )
            elif self.heuristic_type == "manhattan":
                return abs(coord1[0] - coord2[0]) + abs(coord1[1] - coord2[1])
            elif self.heuristic_type == "haversine":
                # Haversine formula for great circle distance
                lat1, lon1 = math.radians(coord1[0]), math.radians(coord1[1])
                lat2, lon2 = math.radians(coord2[0]), math.radians(coord2[1])
                
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                
                a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
                c = 2 * math.asin(math.sqrt(a))
                
                # Earth's radius in meters
                r = 6371000
                return r * c
            else:
                return 0
                
        except (KeyError, TypeError):
            return 0
    
    def find_shortest_path(self, start: int, end: int) -> Tuple[List[int], float, Dict]:
        """
        Find shortest path using Greedy Best-First Search
        
        Args:
            start: Starting node ID
            end: Destination node ID
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        start_time = time.time()
        self.nodes_visited = 0
        
        # Priority queue: (heuristic_value, node, path)
        pq = [(0, start, [start])]
        visited = set()
        
        while pq:
            _, current, path = heapq.heappop(pq)
            
            if current in visited:
                continue
                
            visited.add(current)
            self.nodes_visited += 1
            
            # Check if we reached the goal
            if current == end:
                # Calculate total distance
                total_distance = self._calculate_path_distance(path)
                
                end_time = time.time()
                execution_time = end_time - start_time
                
                execution_info = {
                    'algorithm': self.name,
                    'execution_time': execution_time,
                    'path_length': len(path),
                    'total_distance': total_distance,
                    'nodes_visited': self.nodes_visited,
                    'success': True
                }
                
                return path, total_distance, execution_info
            
            # Explore neighbors
            for neighbor in self.graph.neighbors(current):
                if neighbor not in visited:
                    # Calculate heuristic from neighbor to goal
                    heuristic_value = self._calculate_heuristic(neighbor, end)
                    
                    # Add to priority queue
                    new_path = path + [neighbor]
                    heapq.heappush(pq, (heuristic_value, neighbor, new_path))
        
        # No path found
        end_time = time.time()
        execution_time = end_time - start_time
        
        execution_info = {
            'algorithm': self.name,
            'execution_time': execution_time,
            'path_length': 0,
            'total_distance': float('inf'),
            'nodes_visited': self.nodes_visited,
            'success': False,
            'error': 'No path found'
        }
        
        return [], float('inf'), execution_info
    
    def _calculate_path_distance(self, path: List[int]) -> float:
        """
        Calculate total distance of a path
        
        Args:
            path: List of node IDs representing the path
            
        Returns:
            Total distance of the path
        """
        total_distance = 0
        for i in range(len(path) - 1):
            try:
                edge_data = self.graph[path[i]][path[i+1]]
                edge_weight = list(edge_data.values())[0].get('weight', 0)
                total_distance += edge_weight
            except (KeyError, TypeError):
                # If edge doesn't exist or has no weight, use heuristic
                total_distance += self._calculate_heuristic(path[i], path[i+1])
        
        return total_distance
    
    def find_multiple_paths(self, start: int, end: int, k: int = 3) -> List[Tuple[List[int], float, Dict]]:
        """
        Find k different paths using modified GBFS
        
        Args:
            start: Starting node ID
            end: Destination node ID
            k: Number of paths to find
            
        Returns:
            List of tuples (path, distance, execution_info)
        """
        start_time = time.time()
        results = []
        used_paths = set()
        
        for attempt in range(k):
            # Priority queue: (heuristic_value, node, path)
            pq = [(0, start, [start])]
            visited = set()
            
            while pq:
                _, current, path = heapq.heappop(pq)
                
                if current in visited:
                    continue
                    
                visited.add(current)
                
                # Check if we reached the goal
                if current == end:
                    path_tuple = tuple(path)
                    if path_tuple not in used_paths:
                        used_paths.add(path_tuple)
                        
                        # Calculate total distance
                        total_distance = self._calculate_path_distance(path)
                        
                        execution_info = {
                            'algorithm': f"{self.name} (Path {attempt + 1})",
                            'execution_time': time.time() - start_time,
                            'path_length': len(path),
                            'total_distance': total_distance,
                            'nodes_visited': len(visited),
                            'success': True
                        }
                        
                        results.append((path, total_distance, execution_info))
                        break
                
                # Explore neighbors
                for neighbor in self.graph.neighbors(current):
                    if neighbor not in visited:
                        # Calculate heuristic from neighbor to goal
                        heuristic_value = self._calculate_heuristic(neighbor, end)
                        
                        # Add to priority queue
                        new_path = path + [neighbor]
                        heapq.heappush(pq, (heuristic_value, neighbor, new_path))
            
            if len(results) <= attempt:
                # No more unique paths found
                break
        
        return results
    
    def get_algorithm_info(self) -> Dict:
        """
        Get information about the algorithm
        
        Returns:
            Dictionary with algorithm information
        """
        return {
            'name': self.name,
            'description': f'Greedy Best-First Search using {self.heuristic_type} heuristic',
            'time_complexity': 'O(b^m) where b is branching factor, m is depth',
            'space_complexity': 'O(b^m)',
            'optimal': False,
            'heuristic': True,
            'heuristic_type': self.heuristic_type
        }


def main():
    """Main function to test GBFS algorithm"""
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
    
    # Test different heuristics
    heuristics = ["euclidean", "manhattan", "haversine"]
    
    for heuristic in heuristics:
        print(f"\nTesting GBFS with {heuristic} heuristic:")
        
        # Initialize algorithm
        gbfs = GreedyBestFirstSearch(loader.weighted_graph, heuristic)
        
        # Get random start and end points
        nodes = loader.get_random_nodes(2)
        if len(nodes) >= 2:
            start, end = nodes[0], nodes[1]
            
            # Find shortest path
            path, distance, info = gbfs.find_shortest_path(start, end)
            
            print(f"  Path found: {info['success']}")
            print(f"  Path length: {info['path_length']} nodes")
            print(f"  Total distance: {distance:.2f} meters")
            print(f"  Execution time: {info['execution_time']:.4f} seconds")
            print(f"  Nodes visited: {info['nodes_visited']}")


if __name__ == "__main__":
    main()
