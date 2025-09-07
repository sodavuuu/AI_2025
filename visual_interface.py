"""
Visual Interface for Traffic Routing System
GUI application using PyQt5 for interactive pathfinding visualization
"""

import sys
import os
import time
from typing import List, Tuple, Optional
import networkx as nx
import folium
import webbrowser
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QComboBox, 
                             QTextEdit, QProgressBar, QMessageBox, QFileDialog,
                             QGroupBox, QGridLayout, QSpinBox, QCheckBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont, QIcon

from data_loader import DataLoader
from baseline import BaselineAlgorithm
from gbfs import GreedyBestFirstSearch
from aco import AntColonyOptimization
from hybrid import HybridAlgorithm


class PathfindingWorker(QThread):
    """Worker thread for pathfinding algorithms"""
    finished = pyqtSignal(str, float, dict)  # algorithm_name, distance, info
    progress = pyqtSignal(str)  # progress message
    
    def __init__(self, algorithm, start_node, end_node, algorithm_name):
        super().__init__()
        self.algorithm = algorithm
        self.start_node = start_node
        self.end_node = end_node
        self.algorithm_name = algorithm_name
    
    def run(self):
        try:
            self.progress.emit(f"Running {self.algorithm_name}...")
            path, distance, info = self.algorithm.find_shortest_path(self.start_node, self.end_node)
            self.finished.emit(self.algorithm_name, distance, info)
        except Exception as e:
            error_info = {
                'success': False,
                'error': str(e),
                'execution_time': 0,
                'path_length': 0
            }
            self.finished.emit(self.algorithm_name, float('inf'), error_info)


class TrafficRoutingGUI(QMainWindow):
    """Main GUI application for traffic routing system"""
    
    def __init__(self):
        super().__init__()
        self.loader = None
        self.algorithms = {}
        self.current_results = {}
        self.workers = []
        
        self.init_ui()
        self.load_data()
    
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("Traffic Routing System - Ho Chi Minh City")
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel for controls
        left_panel = self.create_control_panel()
        main_layout.addWidget(left_panel, 1)
        
        # Right panel for results
        right_panel = self.create_results_panel()
        main_layout.addWidget(right_panel, 2)
        
        # Status bar
        self.statusBar().showMessage("Ready")
    
    def create_control_panel(self):
        """Create the control panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Title
        title = QLabel("Traffic Routing System")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Data loading section
        data_group = QGroupBox("Data Management")
        data_layout = QVBoxLayout(data_group)
        
        self.load_btn = QPushButton("Load/Reload Data")
        self.load_btn.clicked.connect(self.load_data)
        data_layout.addWidget(self.load_btn)
        
        self.data_status = QLabel("Data not loaded")
        data_layout.addWidget(self.data_status)
        
        layout.addWidget(data_group)
        
        # Algorithm selection
        algo_group = QGroupBox("Algorithm Selection")
        algo_layout = QVBoxLayout(algo_group)
        
        # Algorithm checkboxes
        self.algo_checkboxes = {}
        algorithms = [
            ("baseline", "Dijkstra (Baseline)"),
            ("gbfs_euclidean", "GBFS (Euclidean)"),
            ("gbfs_manhattan", "GBFS (Manhattan)"),
            ("gbfs_haversine", "GBFS (Haversine)"),
            ("aco", "Ant Colony Optimization"),
            ("hybrid", "Hybrid Algorithm")
        ]
        
        for algo_id, algo_name in algorithms:
            checkbox = QCheckBox(algo_name)
            # Default to lighter algorithms enabled; heavy ones off
            if algo_id in ("aco", "hybrid"):
                checkbox.setChecked(False)
            else:
                checkbox.setChecked(True)
            self.algo_checkboxes[algo_id] = checkbox
            algo_layout.addWidget(checkbox)
        
        layout.addWidget(algo_group)
        
        # ACO parameters
        aco_group = QGroupBox("ACO Parameters")
        aco_layout = QGridLayout(aco_group)
        
        aco_layout.addWidget(QLabel("Ants:"), 0, 0)
        self.aco_ants = QSpinBox()
        self.aco_ants.setRange(10, 100)
        self.aco_ants.setValue(20)
        aco_layout.addWidget(self.aco_ants, 0, 1)
        
        aco_layout.addWidget(QLabel("Iterations:"), 1, 0)
        self.aco_iterations = QSpinBox()
        self.aco_iterations.setRange(10, 100)
        self.aco_iterations.setValue(30)
        aco_layout.addWidget(self.aco_iterations, 1, 1)
        
        layout.addWidget(aco_group)
        
        # Node selection
        node_group = QGroupBox("Path Selection")
        node_layout = QVBoxLayout(node_group)
        
        self.random_btn = QPushButton("Random Start/End Points")
        self.random_btn.clicked.connect(self.select_random_points)
        node_layout.addWidget(self.random_btn)
        
        node_layout.addWidget(QLabel("Start Node:"))
        self.start_node_label = QLabel("Not selected")
        node_layout.addWidget(self.start_node_label)
        
        node_layout.addWidget(QLabel("End Node:"))
        self.end_node_label = QLabel("Not selected")
        node_layout.addWidget(self.end_node_label)
        
        layout.addWidget(node_group)
        
        # Run algorithms
        run_group = QGroupBox("Run Algorithms")
        run_layout = QVBoxLayout(run_group)
        
        self.run_btn = QPushButton("Find Paths")
        self.run_btn.clicked.connect(self.run_algorithms)
        self.run_btn.setEnabled(False)
        run_layout.addWidget(self.run_btn)
        
        self.progress_bar = QProgressBar()
        run_layout.addWidget(self.progress_bar)
        
        layout.addWidget(run_group)
        
        # Visualization
        viz_group = QGroupBox("Visualization")
        viz_layout = QVBoxLayout(viz_group)
        
        self.show_map_btn = QPushButton("Show Interactive Map")
        self.show_map_btn.clicked.connect(self.show_interactive_map)
        self.show_map_btn.setEnabled(False)
        viz_layout.addWidget(self.show_map_btn)
        
        self.export_results_btn = QPushButton("Export Results")
        self.export_results_btn.clicked.connect(self.export_results)
        viz_layout.addWidget(self.export_results_btn)
        
        layout.addWidget(viz_group)
        
        # Spacer
        layout.addStretch()
        
        return panel
    
    def create_results_panel(self):
        """Create the results panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Results title
        results_title = QLabel("Results")
        results_title.setFont(QFont("Arial", 14, QFont.Bold))
        layout.addWidget(results_title)
        
        # Results text area
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont("Consolas", 10))
        layout.addWidget(self.results_text)
        
        return panel
    
    def load_data(self):
        """Load the graph data"""
        self.statusBar().showMessage("Loading data...")
        self.load_btn.setEnabled(False)
        
        try:
            self.loader = DataLoader()
            if not self.loader.load_graph("hcmc_graph.pkl"):
                self.results_text.append("Downloading OSM data... This may take a few minutes.")
                QApplication.processEvents()
                self.loader.download_osm_data()
                self.loader.create_weighted_graph()
                self.loader.save_graph()
            else:
                self.loader.create_weighted_graph()
            
            # Initialize algorithms
            self.initialize_algorithms()
            
            # Update UI
            stats = self.loader.get_graph_stats()
            self.data_status.setText(f"Loaded: {stats['nodes']} nodes, {stats['edges']} edges")
            self.run_btn.setEnabled(True)
            self.show_map_btn.setEnabled(True)
            
            self.results_text.append(f"✅ Data loaded successfully!")
            self.results_text.append(f"   Nodes: {stats['nodes']}")
            self.results_text.append(f"   Edges: {stats['edges']}")
            self.results_text.append(f"   Connected: {stats['is_weakly_connected']}")
            self.results_text.append("")
            
            self.statusBar().showMessage("Data loaded successfully")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load data: {str(e)}")
            self.results_text.append(f"❌ Error loading data: {str(e)}")
            self.statusBar().showMessage("Error loading data")
        
        finally:
            self.load_btn.setEnabled(True)
    
    def initialize_algorithms(self):
        """Initialize all algorithms"""
        self.algorithms = {}
        
        if self.algo_checkboxes['baseline'].isChecked():
            self.algorithms['baseline'] = BaselineAlgorithm(self.loader.weighted_graph)
        
        if self.algo_checkboxes['gbfs_euclidean'].isChecked():
            self.algorithms['gbfs_euclidean'] = GreedyBestFirstSearch(
                self.loader.weighted_graph, 'euclidean'
            )
        
        if self.algo_checkboxes['gbfs_manhattan'].isChecked():
            self.algorithms['gbfs_manhattan'] = GreedyBestFirstSearch(
                self.loader.weighted_graph, 'manhattan'
            )
        
        if self.algo_checkboxes['gbfs_haversine'].isChecked():
            self.algorithms['gbfs_haversine'] = GreedyBestFirstSearch(
                self.loader.weighted_graph, 'haversine'
            )
        
        if self.algo_checkboxes['aco'].isChecked():
            self.algorithms['aco'] = AntColonyOptimization(
                self.loader.weighted_graph,
                num_ants=self.aco_ants.value(),
                num_iterations=self.aco_iterations.value()
            )
        
        if self.algo_checkboxes['hybrid'].isChecked():
            self.algorithms['hybrid'] = HybridAlgorithm(self.loader.weighted_graph)
    
    def select_random_points(self):
        """Select random start and end points"""
        if not self.loader:
            QMessageBox.warning(self, "Warning", "Please load data first")
            return
        
        nodes = self.loader.get_random_nodes(2)
        if len(nodes) >= 2:
            self.start_node = nodes[0]
            self.end_node = nodes[1]
            
            self.start_node_label.setText(str(self.start_node))
            self.end_node_label.setText(str(self.end_node))
            
            self.results_text.append(f"📍 Selected random points:")
            self.results_text.append(f"   Start: {self.start_node}")
            self.results_text.append(f"   End: {self.end_node}")
            self.results_text.append("")
    
    def run_algorithms(self):
        """Run selected algorithms"""
        if not hasattr(self, 'start_node') or not hasattr(self, 'end_node'):
            QMessageBox.warning(self, "Warning", "Please select start and end points first")
            return
        
        if not self.algorithms:
            QMessageBox.warning(self, "Warning", "Please select at least one algorithm")
            return
        
        # Clear previous results
        self.results_text.clear()
        self.current_results = {}
        
        # Initialize progress
        self.progress_bar.setMaximum(len(self.algorithms))
        self.progress_bar.setValue(0)
        self.run_btn.setEnabled(False)
        
        # Start workers
        self.workers = []
        for name, algorithm in self.algorithms.items():
            worker = PathfindingWorker(algorithm, self.start_node, self.end_node, name)
            worker.finished.connect(self.on_algorithm_finished)
            worker.progress.connect(self.on_progress_update)
            worker.start()
            self.workers.append(worker)
        
        self.results_text.append(f"🚀 Running {len(self.algorithms)} algorithms...")
        self.results_text.append(f"📍 From node {self.start_node} to node {self.end_node}")
        self.results_text.append("")
    
    def on_progress_update(self, message):
        """Handle progress updates"""
        self.statusBar().showMessage(message)
    
    def on_algorithm_finished(self, algorithm_name, distance, info):
        """Handle algorithm completion"""
        self.current_results[algorithm_name] = (distance, info)
        
        # Update progress
        self.progress_bar.setValue(self.progress_bar.value() + 1)
        
        # Display results
        status = "✅" if info['success'] else "❌"
        self.results_text.append(f"{status} {algorithm_name}:")
        
        if info['success']:
            self.results_text.append(f"   Distance: {distance:.2f} meters")
            self.results_text.append(f"   Path length: {info['path_length']} nodes")
            self.results_text.append(f"   Execution time: {info['execution_time']:.4f} seconds")
            if 'nodes_visited' in info:
                self.results_text.append(f"   Nodes visited: {info['nodes_visited']}")
        else:
            self.results_text.append(f"   Error: {info.get('error', 'Unknown error')}")
        
        self.results_text.append("")
        
        # Check if all algorithms are done
        if len(self.current_results) == len(self.algorithms):
            self.on_all_algorithms_finished()
    
    def on_all_algorithms_finished(self):
        """Handle completion of all algorithms"""
        self.run_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage("All algorithms completed")
        
        # Show summary
        self.results_text.append("=" * 50)
        self.results_text.append("SUMMARY")
        self.results_text.append("=" * 50)
        
        successful_results = {k: v for k, v in self.current_results.items() if v[1]['success']}
        
        if successful_results:
            # Find best result
            best_algo = min(successful_results.items(), key=lambda x: x[1][0])
            self.results_text.append(f"🏆 Best algorithm: {best_algo[0]}")
            self.results_text.append(f"   Distance: {best_algo[1][0]:.2f} meters")
            self.results_text.append(f"   Time: {best_algo[1][1]['execution_time']:.4f} seconds")
            
            # Performance comparison
            self.results_text.append("\n📊 Performance Comparison:")
            sorted_results = sorted(successful_results.items(), key=lambda x: x[1][0])
            for i, (algo, (dist, info)) in enumerate(sorted_results, 1):
                self.results_text.append(f"   {i}. {algo}: {dist:.2f}m ({info['execution_time']:.4f}s)")
        else:
            self.results_text.append("❌ No algorithms found a valid path")
    
    def show_interactive_map(self):
        """Show the interactive map"""
        if not self.loader:
            QMessageBox.warning(self, "Warning", "Please load data first")
            return
        
        try:
            map_path = self.loader.visualize_graph("interactive_map.html")
            if map_path:
                # Open in default browser
                webbrowser.open(f"file://{os.path.abspath(map_path)}")
                self.results_text.append(f"🗺️ Interactive map opened: {map_path}")
            else:
                QMessageBox.warning(self, "Warning", "Failed to create map")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to show map: {str(e)}")
    
    def export_results(self):
        """Export results to file"""
        if not self.current_results:
            QMessageBox.warning(self, "Warning", "No results to export")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export Results", "traffic_routing_results.txt", "Text Files (*.txt)"
        )
        
        if filename:
            try:
                with open(filename, 'w') as f:
                    f.write("Traffic Routing Results\n")
                    f.write("=" * 50 + "\n\n")
                    
                    for algo, (distance, info) in self.current_results.items():
                        f.write(f"Algorithm: {algo}\n")
                        if info['success']:
                            f.write(f"  Success: Yes\n")
                            f.write(f"  Distance: {distance:.2f} meters\n")
                            f.write(f"  Path length: {info['path_length']} nodes\n")
                            f.write(f"  Execution time: {info['execution_time']:.4f} seconds\n")
                        else:
                            f.write(f"  Success: No\n")
                            f.write(f"  Error: {info.get('error', 'Unknown error')}\n")
                        f.write("\n")
                
                self.results_text.append(f"📄 Results exported to: {filename}")
                QMessageBox.information(self, "Success", f"Results exported to {filename}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to export results: {str(e)}")


def main():
    """Main function to run the GUI application"""
    app = QApplication(sys.argv)
    
    # Set application properties
    app.setApplicationName("Traffic Routing System")
    app.setApplicationVersion("1.0")
    
    # Create and show main window
    window = TrafficRoutingGUI()
    window.show()
    
    # Run the application
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
