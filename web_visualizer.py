"""
Web-based visualizer for traffic routing system
Creates an interactive HTML page with path visualization
"""

import json
import os
from typing import List, Tuple, Dict
import networkx as nx
import folium
from folium import plugins

from data_loader import DataLoader
from baseline import BaselineAlgorithm
from gbfs import GreedyBestFirstSearch
from aco import AntColonyOptimization
from hybrid import HybridAlgorithm


class WebVisualizer:
    """Web-based visualizer for traffic routing results"""
    
    def __init__(self):
        self.loader = DataLoader()
        self.algorithms = {}
        self.results = {}
        
    def load_data(self):
        """Load graph data"""
        print("Loading data...")
        self.loader.load_graph()
        self.loader.create_weighted_graph()
        
        # Initialize algorithms
        self.algorithms = {
            'baseline': BaselineAlgorithm(self.loader.weighted_graph),
            'gbfs_euclidean': GreedyBestFirstSearch(self.loader.weighted_graph, 'euclidean'),
            'gbfs_manhattan': GreedyBestFirstSearch(self.loader.weighted_graph, 'manhattan'),
            'gbfs_haversine': GreedyBestFirstSearch(self.loader.weighted_graph, 'haversine'),
            'aco': AntColonyOptimization(self.loader.weighted_graph, num_ants=15, num_iterations=20),
            'hybrid': HybridAlgorithm(self.loader.weighted_graph)
        }
        
        print(f"Data loaded: {len(self.loader.graph.nodes)} nodes, {len(self.loader.graph.edges)} edges")
    
    def run_comparison(self, start_node: int, end_node: int) -> Dict:
        """Run all algorithms and return results"""
        print(f"Running comparison from {start_node} to {end_node}...")
        
        results = {}
        for name, algorithm in self.algorithms.items():
            print(f"  Running {name}...")
            try:
                path, distance, info = algorithm.find_shortest_path(start_node, end_node)
                results[name] = {
                    'path': path,
                    'distance': distance,
                    'info': info
                }
            except Exception as e:
                results[name] = {
                    'path': [],
                    'distance': float('inf'),
                    'info': {'success': False, 'error': str(e)}
                }
        
        self.results = results
        return results
    
    def create_visualization(self, start_node: int, end_node: int, output_file: str = "traffic_routing_visualization.html", highlight_nodes: list = None):
        """Create interactive web visualization"""
        print("Creating visualization...")
        
        # Run comparison
        self.run_comparison(start_node, end_node)
        
        # Get node coordinates
        start_coords = (self.loader.graph.nodes[start_node]['y'], self.loader.graph.nodes[start_node]['x'])
        end_coords = (self.loader.graph.nodes[end_node]['y'], self.loader.graph.nodes[end_node]['x'])
        
        # Create base map centered roughly at HCMC center
        m = folium.Map(location=[10.7769, 106.7009], zoom_start=13, tiles='OpenStreetMap')
        
        # Color palette for different algorithms
        colors = {
            'baseline': 'red',
            'gbfs_euclidean': 'blue',
            'gbfs_manhattan': 'green',
            'gbfs_haversine': 'purple',
            'aco': 'orange',
            'hybrid': 'darkred'
        }
        
        # Add start and end markers (always visible)
        folium.Marker(
            start_coords,
            popup=f"Start Node: {start_node}",
            tooltip="Start",
            icon=folium.Icon(color='green', icon='play')
        ).add_to(m)
        
        folium.Marker(
            end_coords,
            popup=f"End Node: {end_node}",
            tooltip="End",
            icon=folium.Icon(color='red', icon='stop')
        ).add_to(m)

        # Optionally highlight additional specific nodes
        if highlight_nodes:
            for nid in highlight_nodes:
                if nid in self.loader.graph.nodes:
                    ny, nx_ = self.loader.graph.nodes[nid]['y'], self.loader.graph.nodes[nid]['x']
                    folium.CircleMarker([ny, nx_], radius=5, color='black', fill=True,
                                        popup=f"Node: {nid}", tooltip=str(nid)).add_to(m)
        
        # Add paths for each algorithm
        legend_html = "<div style='position: fixed; top: 10px; right: 10px; width: 200px; height: auto; background-color: white; border:2px solid grey; z-index:9999; font-size:14px; padding: 10px'>"
        legend_html += "<h4>Algorithms</h4>"
        
        all_coords_for_bounds = [start_coords, end_coords]
        for name, result in self.results.items():
            if result['info']['success'] and result['path']:
                path_coords = []
                # Build coordinates per node and collect per-edge distances for labeling
                edge_labels = []
                for idx, node in enumerate(result['path']):
                    if node in self.loader.graph.nodes:
                        coord = (self.loader.graph.nodes[node]['y'], self.loader.graph.nodes[node]['x'])
                        path_coords.append(coord)
                    # For every edge, compute distance if the next node exists
                    if idx < len(result['path']) - 1:
                        u = result['path'][idx]
                        v = result['path'][idx + 1]
                        try:
                            edge_data = self.loader.graph[u][v]
                            # Take first edge in MultiDiGraph
                            edge_attr = list(edge_data.values())[0]
                            seg_len = edge_attr.get('length', edge_attr.get('weight', 0.0))
                        except Exception:
                            seg_len = 0.0
                        # Midpoint for label placement
                        try:
                            uy, ux = self.loader.graph.nodes[u]['y'], self.loader.graph.nodes[u]['x']
                            vy, vx = self.loader.graph.nodes[v]['y'], self.loader.graph.nodes[v]['x']
                            mid = ((uy + vy) / 2.0, (ux + vx) / 2.0)
                            edge_labels.append((mid, seg_len))
                        except Exception:
                            pass
                
                if path_coords:
                    # Collect for map bounds
                    all_coords_for_bounds.extend(path_coords)

                    color = colors.get(name, 'black')
                    
                    # Group for each algorithm to toggle visibility
                    group = folium.FeatureGroup(name=f"{name} ({result['distance']:.1f} m)")
                    
                    # Add full path polyline with tooltip and popup
                    folium.PolyLine(
                        path_coords,
                        color=color,
                        weight=4,
                        opacity=0.9,
                        tooltip=f"{name}: {result['distance']:.1f} m",
                        popup=f"Algorithm: {name}<br>Total distance: {result['distance']:.1f} m<br>Path length: {result['info']['path_length']} nodes"
                    ).add_to(group)
                    
                    # Add small labels along edges with segment distances (to reduce clutter, cap to first 20)
                    for (mid_latlon, seg_len) in edge_labels[:20]:
                        folium.CircleMarker(
                            location=[mid_latlon[0], mid_latlon[1]],
                            radius=2,
                            color=color,
                            fill=True,
                            fill_opacity=0.8,
                            popup=f"Segment: {seg_len:.1f} m"
                        ).add_to(group)
                    
                    group.add_to(m)
                    
                    # Add to legend
                    legend_html += f"<p><span style='color:{color}'>●</span> {name}: {result['distance']:.1f}m</p>"
        
        legend_html += "</div>"
        m.get_root().html.add_child(folium.Element(legend_html))
        
        # Add performance summary
        summary_html = "<div style='position: fixed; bottom: 10px; left: 10px; width: 300px; height: auto; background-color: white; border:2px solid grey; z-index:9999; font-size:12px; padding: 10px'>"
        summary_html += "<h4>Performance Summary</h4>"
        
        successful_results = {k: v for k, v in self.results.items() if v['info']['success']}
        if successful_results:
            sorted_results = sorted(successful_results.items(), key=lambda x: x[1]['distance'])
            
            for i, (name, result) in enumerate(sorted_results, 1):
                summary_html += f"<p>{i}. {name}: {result['distance']:.1f}m ({result['info']['execution_time']:.4f}s)</p>"
        else:
            summary_html += "<p>No successful paths found</p>"
        
        summary_html += "</div>"
        m.get_root().html.add_child(folium.Element(summary_html))
        
        # Fit the map to all involved coordinates so HCMC paths are centered and visible
        if all_coords_for_bounds:
            min_lat = min(lat for lat, _ in all_coords_for_bounds)
            max_lat = max(lat for lat, _ in all_coords_for_bounds)
            min_lon = min(lon for _, lon in all_coords_for_bounds)
            max_lon = max(lon for _, lon in all_coords_for_bounds)
            m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(20, 20))

        # Layer control to toggle algorithms
        folium.LayerControl(collapsed=False).add_to(m)

        # Save map
        m.save(output_file)
        print(f"Visualization saved to: {output_file}")
        
        return output_file
    
    def create_comparison_dashboard(self, output_file: str = "traffic_routing_dashboard.html"):
        """Create a comprehensive dashboard with multiple test cases"""
        print("Creating comparison dashboard...")
        
        # Get multiple random test cases
        test_cases = []
        for i in range(3):
            nodes = self.loader.get_random_nodes(2)
            if len(nodes) >= 2:
                test_cases.append((nodes[0], nodes[1]))
        
        # Create HTML dashboard
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Traffic Routing System - Comparison Dashboard</title>
            <meta charset="utf-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .header { text-align: center; color: #2c3e50; }
                .test-case { margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
                .results { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; }
                .algorithm { padding: 10px; border: 1px solid #eee; border-radius: 3px; }
                .success { background-color: #d4edda; }
                .error { background-color: #f8d7da; }
                .best { border: 2px solid #28a745; font-weight: bold; }
                table { width: 100%; border-collapse: collapse; margin: 10px 0; }
                th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                th { background-color: #f2f2f2; }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🚗 Traffic Routing System</h1>
                <h2>Ho Chi Minh City - Algorithm Comparison</h2>
            </div>
        """
        
        # Process each test case
        for i, (start, end) in enumerate(test_cases, 1):
            print(f"Processing test case {i}...")
            results = self.run_comparison(start, end)
            
            html_content += f"""
            <div class="test-case">
                <h3>Test Case {i}: Node {start} → Node {end}</h3>
                <div class="results">
            """
            
            successful_results = {k: v for k, v in results.items() if v['info']['success']}
            best_algo = min(successful_results.items(), key=lambda x: x[1]['distance']) if successful_results else None
            
            for name, result in results.items():
                css_class = "success" if result['info']['success'] else "error"
                if best_algo and name == best_algo[0]:
                    css_class += " best"
                
                html_content += f"""
                <div class="algorithm {css_class}">
                    <h4>{name.replace('_', ' ').title()}</h4>
                """
                
                if result['info']['success']:
                    html_content += f"""
                    <p><strong>Distance:</strong> {result['distance']:.2f} meters</p>
                    <p><strong>Path Length:</strong> {result['info']['path_length']} nodes</p>
                    <p><strong>Execution Time:</strong> {result['info']['execution_time']:.4f} seconds</p>
                    """
                    if 'nodes_visited' in result['info']:
                        html_content += f"<p><strong>Nodes Visited:</strong> {result['info']['nodes_visited']}</p>"
                else:
                    html_content += f"<p><strong>Error:</strong> {result['info'].get('error', 'Unknown error')}</p>"
                
                html_content += "</div>"
            
            html_content += """
                </div>
            </div>
            """
        
        # Add summary table
        html_content += """
            <div class="test-case">
                <h3>Overall Performance Summary</h3>
                <table>
                    <tr>
                        <th>Algorithm</th>
                        <th>Success Rate</th>
                        <th>Avg Distance (m)</th>
                        <th>Avg Time (s)</th>
                        <th>Best Performance</th>
                    </tr>
        """
        
        # Calculate summary statistics
        algo_stats = {}
        for name in self.algorithms.keys():
            algo_stats[name] = {
                'success_count': 0,
                'total_distance': 0,
                'total_time': 0,
                'best_count': 0
            }
        
        for start, end in test_cases:
            results = self.run_comparison(start, end)
            successful_results = {k: v for k, v in results.items() if v['info']['success']}
            best_algo = min(successful_results.items(), key=lambda x: x[1]['distance']) if successful_results else None
            
            for name, result in results.items():
                if result['info']['success']:
                    algo_stats[name]['success_count'] += 1
                    algo_stats[name]['total_distance'] += result['distance']
                    algo_stats[name]['total_time'] += result['info']['execution_time']
                    
                    if best_algo and name == best_algo[0]:
                        algo_stats[name]['best_count'] += 1
        
        for name, stats in algo_stats.items():
            success_rate = (stats['success_count'] / len(test_cases)) * 100
            avg_distance = stats['total_distance'] / stats['success_count'] if stats['success_count'] > 0 else 0
            avg_time = stats['total_time'] / stats['success_count'] if stats['success_count'] > 0 else 0
            best_performance = f"{stats['best_count']}/{len(test_cases)}"
            
            html_content += f"""
            <tr>
                <td>{name.replace('_', ' ').title()}</td>
                <td>{success_rate:.1f}%</td>
                <td>{avg_distance:.1f}</td>
                <td>{avg_time:.4f}</td>
                <td>{best_performance}</td>
            </tr>
            """
        
        html_content += """
                </table>
            </div>
        </body>
        </html>
        """
        
        # Save dashboard
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"Dashboard saved to: {output_file}")
        return output_file


def main():
    """Main function to create visualizations"""
    visualizer = WebVisualizer()
    
    # Load data
    visualizer.load_data()
    
    # Get random test case
    nodes = visualizer.loader.get_random_nodes(2)
    if len(nodes) >= 2:
        start, end = nodes[0], nodes[1]
        
        print(f"Creating visualization for path from {start} to {end}")
        
        # Create single path visualization
        map_file = visualizer.create_visualization(start, end)
        
        # Create comparison dashboard
        dashboard_file = visualizer.create_comparison_dashboard()
        
        print(f"\n✅ Visualizations created:")
        print(f"   🗺️  Interactive map: {map_file}")
        print(f"   📊 Comparison dashboard: {dashboard_file}")
        print(f"\nOpen these files in your web browser to view the results!")


if __name__ == "__main__":
    main()

