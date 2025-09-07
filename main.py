"""
Main application for traffic routing system
Provides a unified interface to test and compare different algorithms
"""

import os
import time
import json
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import DataLoader
from baseline import BaselineAlgorithm
from gbfs import GreedyBestFirstSearch
from aco import AntColonyOptimization
from hybrid import HybridAlgorithm


class TrafficRoutingSystem:
    """Main system class for traffic routing"""
    
    def __init__(self, city_name: str = "Ho Chi Minh City, Vietnam"):
        """
        Initialize traffic routing system
        
        Args:
            city_name: Name of the city to load data for
        """
        self.city_name = city_name
        self.loader = DataLoader(city_name)
        self.algorithms = {}
        self.results = []
        
    def load_data(self, force_download: bool = False):
        """
        Load or download city data
        
        Args:
            force_download: Whether to force download new data
        """
        print(f"Loading data for {self.city_name}...")
        
        if force_download or not self.loader.load_graph("hcmc_graph.pkl"):
            print("Downloading OSM data...")
            self.loader.download_osm_data()
            self.loader.create_weighted_graph()
            self.loader.save_graph()
        else:
            print("Loading existing graph...")
            self.loader.create_weighted_graph()
        
        # Get graph statistics
        stats = self.loader.get_graph_stats()
        print(f"\nGraph Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    
    def initialize_algorithms(self):
        """Initialize all available algorithms"""
        print("\nInitializing algorithms...")
        
        # Baseline (Dijkstra)
        self.algorithms['baseline'] = BaselineAlgorithm(self.loader.weighted_graph)
        
        # GBFS with different heuristics
        for heuristic in ['euclidean', 'manhattan', 'haversine']:
            self.algorithms[f'gbfs_{heuristic}'] = GreedyBestFirstSearch(
                self.loader.weighted_graph, heuristic
            )
        
        # ACO
        self.algorithms['aco'] = AntColonyOptimization(
            self.loader.weighted_graph,
            num_ants=30,
            num_iterations=50
        )
        
        # Hybrid
        self.algorithms['hybrid'] = HybridAlgorithm(self.loader.weighted_graph)
        
        print(f"Initialized {len(self.algorithms)} algorithms")
    
    def run_comparison(self, start: int = None, end: int = None, 
                      num_tests: int = 5) -> Dict:
        """
        Run comparison between all algorithms
        
        Args:
            start: Starting node (if None, will be randomly selected)
            end: Destination node (if None, will be randomly selected)
            num_tests: Number of test cases to run
            
        Returns:
            Dictionary with comparison results
        """
        print(f"\nRunning comparison with {num_tests} test cases...")
        
        comparison_results = {
            'test_cases': [],
            'algorithm_stats': {},
            'summary': {}
        }
        
        # Initialize algorithm statistics
        for name in self.algorithms:
            comparison_results['algorithm_stats'][name] = {
                'success_count': 0,
                'total_time': 0,
                'total_distance': 0,
                'path_lengths': [],
                'execution_times': []
            }
        
        for test_idx in range(num_tests):
            print(f"\nTest case {test_idx + 1}/{num_tests}")
            
            # Select start and end points
            if start is None or end is None:
                nodes = self.loader.get_random_nodes(2)
                if len(nodes) < 2:
                    print("Not enough nodes for testing")
                    continue
                test_start, test_end = nodes[0], nodes[1]
            else:
                test_start, test_end = start, end
            
            print(f"  From node {test_start} to node {test_end}")
            
            test_results = {
                'start': test_start,
                'end': test_end,
                'algorithms': {}
            }
            
            # Run each algorithm
            for name, algorithm in self.algorithms.items():
                try:
                    path, distance, info = algorithm.find_shortest_path(test_start, test_end)
                    
                    test_results['algorithms'][name] = {
                        'success': info['success'],
                        'path_length': info['path_length'],
                        'total_distance': distance,
                        'execution_time': info['execution_time'],
                        'nodes_visited': info.get('nodes_visited', 0)
                    }
                    
                    # Update statistics
                    stats = comparison_results['algorithm_stats'][name]
                    if info['success']:
                        stats['success_count'] += 1
                        stats['total_distance'] += distance
                        stats['path_lengths'].append(info['path_length'])
                    
                    stats['total_time'] += info['execution_time']
                    stats['execution_times'].append(info['execution_time'])
                    
                    print(f"    {name}: {'✓' if info['success'] else '✗'} "
                          f"({info['execution_time']:.4f}s, {distance:.2f}m)")
                    
                except Exception as e:
                    print(f"    {name}: Error - {e}")
                    test_results['algorithms'][name] = {
                        'success': False,
                        'error': str(e)
                    }
            
            comparison_results['test_cases'].append(test_results)
        
        # Calculate summary statistics
        self._calculate_summary_stats(comparison_results)
        
        # Store results
        self.results = comparison_results
        
        return comparison_results
    
    def _calculate_summary_stats(self, results: Dict):
        """Calculate summary statistics for comparison results"""
        for name, stats in results['algorithm_stats'].items():
            if stats['success_count'] > 0:
                stats['success_rate'] = stats['success_count'] / len(results['test_cases'])
                stats['avg_distance'] = stats['total_distance'] / stats['success_count']
                stats['avg_path_length'] = sum(stats['path_lengths']) / len(stats['path_lengths'])
            else:
                stats['success_rate'] = 0
                stats['avg_distance'] = float('inf')
                stats['avg_path_length'] = 0
            
            stats['avg_execution_time'] = stats['total_time'] / len(results['test_cases'])
            stats['avg_nodes_visited'] = sum(stats.get('nodes_visited', [0])) / len(results['test_cases'])
    
    def visualize_results(self, save_path: str = "comparison_results.html"):
        """
        Create visualization of comparison results
        
        Args:
            save_path: Path to save the visualization
        """
        if not self.results:
            print("No results to visualize. Run comparison first.")
            return
        
        print(f"\nCreating visualization...")
        
        # Create interactive map
        map_path = self.loader.visualize_graph("map_visualization.html")
        
        # Create performance charts
        self._create_performance_charts()
        
        print(f"Visualization saved to {map_path}")
    
    def _create_performance_charts(self):
        """Create performance comparison charts"""
        if not self.results:
            return
        
        # Prepare data for plotting
        algorithms = list(self.results['algorithm_stats'].keys())
        success_rates = [self.results['algorithm_stats'][alg]['success_rate'] for alg in algorithms]
        avg_times = [self.results['algorithm_stats'][alg]['avg_execution_time'] for alg in algorithms]
        avg_distances = [self.results['algorithm_stats'][alg]['avg_distance'] for alg in algorithms]
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Success rate
        ax1.bar(algorithms, success_rates)
        ax1.set_title('Success Rate by Algorithm')
        ax1.set_ylabel('Success Rate')
        ax1.tick_params(axis='x', rotation=45)
        
        # Average execution time
        ax2.bar(algorithms, avg_times)
        ax2.set_title('Average Execution Time by Algorithm')
        ax2.set_ylabel('Time (seconds)')
        ax2.tick_params(axis='x', rotation=45)
        
        # Average distance
        ax3.bar(algorithms, avg_distances)
        ax3.set_title('Average Path Distance by Algorithm')
        ax3.set_ylabel('Distance (meters)')
        ax3.tick_params(axis='x', rotation=45)
        
        # Performance scatter plot
        ax4.scatter(avg_times, avg_distances, s=100)
        for i, alg in enumerate(algorithms):
            ax4.annotate(alg, (avg_times[i], avg_distances[i]), 
                        xytext=(5, 5), textcoords='offset points')
        ax4.set_xlabel('Average Execution Time (s)')
        ax4.set_ylabel('Average Distance (m)')
        ax4.set_title('Performance Trade-off')
        
        plt.tight_layout()
        plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, filename: str = "comparison_results.json"):
        """
        Save comparison results to file
        
        Args:
            filename: Path to save results
        """
        if not self.results:
            print("No results to save. Run comparison first.")
            return
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        # Deep convert the results
        import copy
        results_copy = copy.deepcopy(self.results)
        
        def deep_convert(obj):
            if isinstance(obj, dict):
                return {k: deep_convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [deep_convert(item) for item in obj]
            else:
                return convert_numpy(obj)
        
        results_copy = deep_convert(results_copy)
        
        with open(filename, 'w') as f:
            json.dump(results_copy, f, indent=2)
        
        print(f"Results saved to {filename}")
    
    def print_summary(self):
        """Print summary of comparison results"""
        if not self.results:
            print("No results to summarize. Run comparison first.")
            return
        
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        
        # Sort algorithms by success rate
        sorted_algs = sorted(
            self.results['algorithm_stats'].items(),
            key=lambda x: x[1]['success_rate'],
            reverse=True
        )
        
        print(f"{'Algorithm':<20} {'Success':<10} {'Avg Time':<12} {'Avg Distance':<15}")
        print("-" * 60)
        
        for name, stats in sorted_algs:
            success_rate = f"{stats['success_rate']:.1%}"
            avg_time = f"{stats['avg_execution_time']:.4f}s"
            avg_distance = f"{stats['avg_distance']:.2f}m" if stats['avg_distance'] != float('inf') else "N/A"
            
            print(f"{name:<20} {success_rate:<10} {avg_time:<12} {avg_distance:<15}")


def main():
    """Main function to run the traffic routing system"""
    print("Traffic Routing System")
    print("=" * 30)
    
    # Initialize system
    system = TrafficRoutingSystem()
    
    # Load data
    system.load_data()
    
    # Initialize algorithms
    system.initialize_algorithms()
    
    # Run comparison
    results = system.run_comparison(num_tests=3)
    
    # Print summary
    system.print_summary()
    
    # Create visualizations
    system.visualize_results()
    
    # Save results
    system.save_results()
    
    print("\nTraffic routing system completed successfully!")


if __name__ == "__main__":
    main()
