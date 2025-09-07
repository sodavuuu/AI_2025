"""
Ant Colony Optimization (ACO) algorithm implementation for traffic routing
Uses swarm intelligence to find optimal paths
"""

import networkx as nx
import time
import random
import numpy as np
from typing import List, Tuple, Optional, Dict, Set
import math


class AntColonyOptimization:
    """Ant Colony Optimization implementation for pathfinding"""
    
    def __init__(self, graph: nx.MultiDiGraph, 
                 num_ants: int = 50,
                 num_iterations: int = 100,
                 alpha: float = 1.0,
                 beta: float = 2.0,
                 rho: float = 0.5,
                 q0: float = 0.9):
        """
        Initialize ACO algorithm
        
        Args:
            graph: NetworkX MultiDiGraph with weighted edges
            num_ants: Number of ants in the colony
            num_iterations: Number of iterations to run
            alpha: Pheromone importance parameter
            beta: Heuristic information importance parameter
            rho: Pheromone evaporation rate
            q0: Probability of choosing best path vs random choice
        """
        self.graph = graph
        self.num_ants = num_ants
        self.num_iterations = num_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q0 = q0
        self.name = "Ant Colony Optimization"
        
        # Initialize pheromone matrix
        self.pheromone = {}
        self.initial_pheromone = 1.0
        
        # Statistics
        self.best_path = []
        self.best_distance = float('inf')
        self.convergence_history = []
        
    def _initialize_pheromones(self):
        """Initialize pheromone levels on all edges"""
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edge_id = (u, v, key)
            self.pheromone[edge_id] = self.initial_pheromone
    
    def _get_heuristic_value(self, current: int, next_node: int, end: int) -> float:
        """
        Calculate heuristic value for edge selection
        
        Args:
            current: Current node
            next_node: Next candidate node
            end: Destination node
            
        Returns:
            Heuristic value (inverse of distance)
        """
        try:
            # Get edge weight
            edge_data = self.graph[current][next_node]
            edge_weight = list(edge_data.values())[0].get('weight', 1)
            
            # Calculate distance to goal
            coord_current = (self.graph.nodes[current]['y'], self.graph.nodes[current]['x'])
            coord_next = (self.graph.nodes[next_node]['y'], self.graph.nodes[next_node]['x'])
            coord_end = (self.graph.nodes[end]['y'], self.graph.nodes[end]['x'])
            
            dist_to_goal = math.sqrt(
                (coord_next[0] - coord_end[0])**2 + (coord_next[1] - coord_end[1])**2
            )
            
            # Heuristic is inverse of (edge_weight + distance_to_goal)
            return 1.0 / (edge_weight + dist_to_goal + 1e-6)
            
        except (KeyError, TypeError):
            return 1e-6
    
    def _select_next_node(self, current: int, unvisited: Set[int], end: int) -> Optional[int]:
        """
        Select next node using ACO probability rule
        
        Args:
            current: Current node
            unvisited: Set of unvisited nodes
            end: Destination node
            
        Returns:
            Selected next node or None
        """
        if not unvisited:
            return None
        
        # Calculate probabilities for all possible next nodes
        probabilities = []
        nodes = []
        
        for next_node in unvisited:
            if next_node in self.graph[current]:
                edge_id = (current, next_node, 0)  # Use first edge if multiple exist
                
                # Get pheromone level
                pheromone_level = self.pheromone.get(edge_id, self.initial_pheromone)
                
                # Get heuristic value
                heuristic_value = self._get_heuristic_value(current, next_node, end)
                
                # Calculate probability
                prob = (pheromone_level ** self.alpha) * (heuristic_value ** self.beta)
                probabilities.append(prob)
                nodes.append(next_node)
            else:
                probabilities.append(0)
                nodes.append(next_node)
        
        if not probabilities or sum(probabilities) == 0:
            return random.choice(list(unvisited))
        
        # Normalize probabilities
        total_prob = sum(probabilities)
        probabilities = [p / total_prob for p in probabilities]
        
        # Choose next node
        if random.random() < self.q0:
            # Choose best option
            best_idx = np.argmax(probabilities)
            return nodes[best_idx]
        else:
            # Choose probabilistically
            return np.random.choice(nodes, p=probabilities)
    
    def _construct_solution(self, start: int, end: int) -> Tuple[List[int], float]:
        """
        Construct a solution using ant behavior
        
        Args:
            start: Starting node
            end: Destination node
            
        Returns:
            Tuple of (path, total_distance)
        """
        path = [start]
        current = start
        unvisited = set(self.graph.nodes()) - {start}
        total_distance = 0
        
        while current != end and unvisited:
            next_node = self._select_next_node(current, unvisited, end)
            
            if next_node is None:
                break
            
            # Add to path
            path.append(next_node)
            unvisited.remove(next_node)
            
            # Calculate distance
            try:
                edge_data = self.graph[current][next_node]
                edge_weight = list(edge_data.values())[0].get('weight', 0)
                total_distance += edge_weight
            except (KeyError, TypeError):
                # Use Euclidean distance as fallback
                coord1 = (self.graph.nodes[current]['y'], self.graph.nodes[current]['x'])
                coord2 = (self.graph.nodes[next_node]['y'], self.graph.nodes[next_node]['x'])
                dist = math.sqrt(
                    (coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2
                )
                total_distance += dist
            
            current = next_node
        
        return path, total_distance
    
    def _update_pheromones(self, solutions: List[Tuple[List[int], float]]):
        """
        Update pheromone levels based on ant solutions
        
        Args:
            solutions: List of (path, distance) tuples from ants
        """
        # Evaporate pheromones
        for edge_id in self.pheromone:
            self.pheromone[edge_id] *= (1 - self.rho)
        
        # Add new pheromones based on solutions
        for path, distance in solutions:
            if distance < float('inf'):
                pheromone_deposit = 1.0 / distance
                
                for i in range(len(path) - 1):
                    edge_id = (path[i], path[i+1], 0)
                    if edge_id in self.pheromone:
                        self.pheromone[edge_id] += pheromone_deposit
    
    def find_shortest_path(self, start: int, end: int) -> Tuple[List[int], float, Dict]:
        """
        Find shortest path using Ant Colony Optimization
        
        Args:
            start: Starting node ID
            end: Destination node ID
            
        Returns:
            Tuple of (path, total_distance, execution_info)
        """
        start_time = time.time()
        
        # Initialize pheromones
        self._initialize_pheromones()
        
        # Reset statistics
        self.best_path = []
        self.best_distance = float('inf')
        self.convergence_history = []
        
        # Main ACO loop
        for iteration in range(self.num_iterations):
            solutions = []
            
            # Each ant constructs a solution
            for ant in range(self.num_ants):
                path, distance = self._construct_solution(start, end)
                solutions.append((path, distance))
                
                # Update best solution
                if distance < self.best_distance and path[-1] == end:
                    self.best_path = path.copy()
                    self.best_distance = distance
            
            # Update pheromones
            self._update_pheromones(solutions)
            
            # Record convergence
            self.convergence_history.append(self.best_distance)
            
            # Early stopping if converged
            if len(self.convergence_history) > 10:
                recent_improvement = min(self.convergence_history[-10:]) - min(self.convergence_history[-20:-10])
                if recent_improvement < 1e-6:
                    break
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Prepare result
        if self.best_path and self.best_path[-1] == end:
            success = True
            final_path = self.best_path
            final_distance = self.best_distance
        else:
            success = False
            final_path = []
            final_distance = float('inf')
        
        execution_info = {
            'algorithm': self.name,
            'execution_time': execution_time,
            'path_length': len(final_path),
            'total_distance': final_distance,
            'nodes_visited': len(final_path),
            'success': success,
            'iterations': iteration + 1,
            'convergence_history': self.convergence_history
        }
        
        return final_path, final_distance, execution_info
    
    def find_multiple_paths(self, start: int, end: int, k: int = 3) -> List[Tuple[List[int], float, Dict]]:
        """
        Find k different paths using ACO
        
        Args:
            start: Starting node ID
            end: Destination node ID
            k: Number of paths to find
            
        Returns:
            List of tuples (path, distance, execution_info)
        """
        results = []
        used_paths = set()
        
        for attempt in range(k):
            # Reset pheromones for diversity
            self._initialize_pheromones()
            
            # Run ACO
            path, distance, info = self.find_shortest_path(start, end)
            
            if info['success']:
                path_tuple = tuple(path)
                if path_tuple not in used_paths:
                    used_paths.add(path_tuple)
                    results.append((path, distance, info))
            
            if len(results) >= k:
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
            'description': 'Ant Colony Optimization for pathfinding using swarm intelligence',
            'time_complexity': f'O({self.num_ants} * {self.num_iterations} * V)',
            'space_complexity': 'O(E)',
            'optimal': False,
            'heuristic': True,
            'parameters': {
                'num_ants': self.num_ants,
                'num_iterations': self.num_iterations,
                'alpha': self.alpha,
                'beta': self.beta,
                'rho': self.rho,
                'q0': self.q0
            }
        }


def main():
    """Main function to test ACO algorithm"""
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
    aco = AntColonyOptimization(loader.weighted_graph, num_ants=30, num_iterations=50)
    
    # Get random start and end points
    nodes = loader.get_random_nodes(2)
    if len(nodes) >= 2:
        start, end = nodes[0], nodes[1]
        
        print(f"Testing ACO algorithm from node {start} to node {end}")
        
        # Find shortest path
        path, distance, info = aco.find_shortest_path(start, end)
        
        print(f"\nResults:")
        print(f"  Path found: {info['success']}")
        print(f"  Path length: {info['path_length']} nodes")
        print(f"  Total distance: {distance:.2f} meters")
        print(f"  Execution time: {info['execution_time']:.4f} seconds")
        print(f"  Iterations: {info['iterations']}")
        
        if info['success']:
            print(f"  Path: {path[:5]}{'...' if len(path) > 5 else ''}")


if __name__ == "__main__":
    main()
