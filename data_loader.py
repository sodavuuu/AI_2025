"""
Data loader module for OSM data and weighted graph creation
Handles downloading Ho Chi Minh City map data and creating distance-weighted graphs
"""

import osmnx as ox
import networkx as nx
import folium
import numpy as np
from typing import Tuple, Dict, List, Optional
import pickle
import os


class DataLoader:
    """Class to handle OSM data loading and graph creation for Ho Chi Minh City"""
    
    def __init__(self, city_name: str = "Ho Chi Minh City, Vietnam", radius_m: int = 2000):
        """
        Initialize DataLoader for specific city
        
        Args:
            city_name: Name of the city to download data for
        """
        self.city_name = city_name
        self.radius_m = radius_m
        self.graph = None
        self.weighted_graph = None
        
    def download_osm_data(self, network_type: str = "drive") -> nx.MultiDiGraph:
        """
        Download OSM data for Ho Chi Minh City
        
        Args:
            network_type: Type of network ('drive', 'walk', 'bike', 'all')
            
        Returns:
            NetworkX MultiDiGraph containing the street network
        """
        print(f"Downloading OSM data for {self.city_name}...")
        
        try:
            # For Ho Chi Minh City, use a smaller central area to avoid query limits
            if "Ho Chi Minh" in self.city_name:
                # Use central district coordinates for a manageable area
                center_point = (10.7769, 106.7009)  # Central Ho Chi Minh City
                self.graph = ox.graph_from_point(
                    center_point,
                    dist=self.radius_m,  # configurable radius
                    network_type=network_type,
                    simplify=True
                )
                print(f"Downloaded central HCMC area ({self.radius_m/1000:.1f}km radius)")
            else:
                # Download the street network for other cities
                self.graph = ox.graph_from_place(
                    self.city_name,
                    network_type=network_type,
                    simplify=True
                )
            
            print(f"Downloaded graph with {len(self.graph.nodes)} nodes and {len(self.graph.edges)} edges")
            return self.graph
            
        except Exception as e:
            print(f"Error downloading OSM data: {e}")
            return None
    
    def create_weighted_graph(self, weight_attribute: str = "length") -> nx.MultiDiGraph:
        """
        Create a weighted graph based on distance/length
        
        Args:
            weight_attribute: Edge attribute to use as weight ('length', 'travel_time', etc.)
            
        Returns:
            Weighted NetworkX MultiDiGraph
        """
        if self.graph is None:
            print("No graph loaded. Please download OSM data first.")
            return None
        
        print(f"Creating weighted graph using '{weight_attribute}' attribute...")
        
        # Create a copy of the original graph
        self.weighted_graph = self.graph.copy()
        
        # Add weight attribute to edges
        for u, v, key, data in self.weighted_graph.edges(keys=True, data=True):
            if weight_attribute in data:
                self.weighted_graph[u][v][key]['weight'] = data[weight_attribute]
            else:
                # If length not available, calculate approximate distance
                if 'length' not in data:
                    # Get coordinates
                    u_coords = (self.weighted_graph.nodes[u]['y'], self.weighted_graph.nodes[u]['x'])
                    v_coords = (self.weighted_graph.nodes[v]['y'], self.weighted_graph.nodes[v]['x'])
                    
                    # Calculate Euclidean distance as fallback
                    distance = ox.distance.great_circle_vec(
                        u_coords[0], u_coords[1], v_coords[0], v_coords[1]
                    )
                    self.weighted_graph[u][v][key]['weight'] = distance
                else:
                    self.weighted_graph[u][v][key]['weight'] = data['length']
        
        print(f"Weighted graph created with {len(self.weighted_graph.nodes)} nodes and {len(self.weighted_graph.edges)} edges")
        return self.weighted_graph
    
    def get_graph_stats(self) -> Dict:
        """
        Get statistics about the loaded graph
        
        Returns:
            Dictionary containing graph statistics
        """
        if self.graph is None:
            return {"error": "No graph loaded"}
        
        stats = {
            "nodes": len(self.graph.nodes),
            "edges": len(self.graph.edges),
            "is_strongly_connected": nx.is_strongly_connected(self.graph),
            "is_weakly_connected": nx.is_weakly_connected(self.graph),
            "density": nx.density(self.graph)
        }
        
        if self.weighted_graph:
            stats["weighted_edges"] = len(self.weighted_graph.edges)
        
        return stats
    
    def visualize_graph(self, save_path: str = "hcmc_map.html", 
                       sample_size: int = 400) -> str:
        """
        Create an interactive map visualization of the graph
        
        Args:
            save_path: Path to save the HTML map
            sample_size: Number of edges to sample for visualization (for performance)
            
        Returns:
            Path to the saved HTML file
        """
        if self.graph is None:
            print("No graph loaded. Please download OSM data first.")
            return None
        
        print("Creating interactive map visualization...")
        
        # Get graph bounds
        bbox = ox.utils_geo.bbox_from_point(
            (self.graph.nodes[list(self.graph.nodes)[0]]['y'], 
             self.graph.nodes[list(self.graph.nodes)[0]]['x']),
            dist=10000
        )
        
        # Create base map
        center_lat = (bbox[0] + bbox[2]) / 2
        center_lon = (bbox[1] + bbox[3]) / 2
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles='OpenStreetMap'
        )
        
        # Sample edges for visualization (for performance)
        edges = list(self.graph.edges(keys=True, data=True))
        if len(edges) > sample_size:
            edge_indices = np.random.choice(len(edges), sample_size, replace=False)
            edges = [edges[i] for i in edge_indices]
        
        # Add edges to map
        for u, v, key, data in edges:
            if 'x' in self.graph.nodes[u] and 'y' in self.graph.nodes[u]:
                u_coords = [self.graph.nodes[u]['y'], self.graph.nodes[u]['x']]
                v_coords = [self.graph.nodes[v]['y'], self.graph.nodes[v]['x']]
                
                folium.PolyLine(
                    locations=[u_coords, v_coords],
                    color='blue',
                    weight=1,
                    opacity=0.6
                ).add_to(m)
        
        # Save map
        m.save(save_path)
        print(f"Map saved to {save_path}")
        return save_path
    
    def save_graph(self, filepath: str = "hcmc_graph.pkl"):
        """
        Save the graph to a pickle file
        
        Args:
            filepath: Path to save the graph
        """
        if self.graph is None:
            print("No graph loaded. Please download OSM data first.")
            return False
        
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(self.graph, f)
            print(f"Graph saved to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving graph: {e}")
            return False
    
    def load_graph(self, filepath: str = "hcmc_graph.pkl") -> bool:
        """
        Load a graph from a pickle file
        
        Args:
            filepath: Path to load the graph from
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with open(filepath, 'rb') as f:
                self.graph = pickle.load(f)
            print(f"Graph loaded from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading graph: {e}")
            return False
    
    def get_random_nodes(self, n: int = 2) -> List[int]:
        """
        Get n random nodes from the graph
        
        Args:
            n: Number of random nodes to return
            
        Returns:
            List of random node IDs
        """
        if self.graph is None:
            return []
        
        nodes = list(self.graph.nodes())
        return np.random.choice(nodes, min(n, len(nodes)), replace=False).tolist()


def main():
    """Main function to demonstrate data loading functionality"""
    # Initialize data loader
    loader = DataLoader()
    
    # Download OSM data
    graph = loader.download_osm_data()
    
    if graph is not None:
        # Create weighted graph
        weighted_graph = loader.create_weighted_graph()
        
        # Get statistics
        stats = loader.get_graph_stats()
        print("\nGraph Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # Visualize graph
        map_path = loader.visualize_graph()
        
        # Save graph for future use
        loader.save_graph()
        
        print(f"\nData loading completed successfully!")
        print(f"Interactive map saved to: {map_path}")


if __name__ == "__main__":
    main()
