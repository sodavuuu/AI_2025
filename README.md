# Traffic Routing System

A comprehensive traffic routing system for Ho Chi Minh City using multiple pathfinding algorithms including Dijkstra's algorithm, Greedy Best-First Search, Ant Colony Optimization, and a hybrid approach.

## Features

- **Multiple Algorithms**: Implements 4 different pathfinding algorithms
- **OSM Integration**: Downloads and processes OpenStreetMap data for Ho Chi Minh City
- **Interactive Visualization**: Creates interactive maps using Folium
- **Performance Comparison**: Compares algorithm performance across multiple metrics
- **Modular Design**: Easy to extend with new algorithms

## Algorithms Implemented

### 1. Baseline Algorithm (`baseline.py`)
- **Algorithm**: Dijkstra's shortest path algorithm
- **Characteristics**: Optimal, guaranteed shortest path
- **Time Complexity**: O((V + E) log V)
- **Use Case**: Baseline for comparison

### 2. Greedy Best-First Search (`gbfs.py`)
- **Algorithm**: Heuristic-based search
- **Heuristics**: Euclidean, Manhattan, Haversine distance
- **Characteristics**: Fast but not always optimal
- **Use Case**: Quick pathfinding when optimality is not critical

### 3. Ant Colony Optimization (`aco.py`)
- **Algorithm**: Swarm intelligence approach
- **Characteristics**: Good for exploring multiple paths, handles dynamic environments
- **Parameters**: Configurable ant count, iterations, pheromone parameters
- **Use Case**: Complex routing scenarios with multiple constraints

### 4. Hybrid Algorithm (`hybrid.py`)
- **Algorithm**: Combines multiple approaches
- **Strategies**: 
  - Best of All: Runs all algorithms and selects best result
  - Cascade: Runs algorithms in sequence until success
  - Weighted Vote: Uses weighted voting to combine results
- **Use Case**: Robust routing with fallback options

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd traffic-routing-template
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download data** (first run only):
   ```bash
   python data_loader.py
   ```

## Usage

### Basic Usage

Run the complete system with comparison:
```bash
python main.py
```

### Individual Algorithm Testing

Test specific algorithms:
```bash
# Test baseline algorithm
python baseline.py

# Test GBFS with different heuristics
python gbfs.py

# Test Ant Colony Optimization
python aco.py

# Test hybrid approach
python hybrid.py
```

### Data Management

Load and process OSM data:
```bash
python data_loader.py
```

## Project Structure

```
traffic-routing-template/
├── data_loader.py          # OSM data loading and graph creation
├── baseline.py             # Dijkstra's algorithm implementation
├── gbfs.py                 # Greedy Best-First Search implementation
├── aco.py                  # Ant Colony Optimization implementation
├── hybrid.py               # Hybrid algorithm implementation
├── main.py                 # Main application and comparison system
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── hcmc_graph.pkl         # Cached graph data (created after first run)
```

## Configuration

### ACO Parameters
Modify ACO parameters in `aco.py` or `hybrid.py`:
```python
aco_params = {
    'num_ants': 30,        # Number of ants
    'num_iterations': 50,  # Number of iterations
    'alpha': 1.0,          # Pheromone importance
    'beta': 2.0,           # Heuristic importance
    'rho': 0.5,            # Evaporation rate
    'q0': 0.9              # Exploitation vs exploration
}
```

### GBFS Heuristics
Available heuristics in `gbfs.py`:
- `euclidean`: Straight-line distance
- `manhattan`: City-block distance
- `haversine`: Great-circle distance (most accurate for geographic data)

## Output Files

- `hcmc_map.html`: Interactive map visualization
- `performance_comparison.png`: Performance charts
- `comparison_results.json`: Detailed comparison results
- `hcmc_graph.pkl`: Cached graph data

## Performance Metrics

The system compares algorithms based on:
- **Success Rate**: Percentage of successful pathfinding attempts
- **Execution Time**: Average time to find a path
- **Path Distance**: Average length of found paths
- **Nodes Visited**: Number of nodes explored during search

## Example Results

```
COMPARISON SUMMARY
============================================================
Algorithm            Success    Avg Time     Avg Distance
------------------------------------------------------------
baseline             100.0%     0.0234s      1234.56m
gbfs_haversine       100.0%     0.0156s      1245.78m
hybrid               100.0%     0.0456s      1234.56m
gbfs_euclidean       95.0%      0.0123s      1267.89m
aco                  90.0%      2.3456s      1256.78m
gbfs_manhattan       85.0%      0.0134s      1289.01m
```

## Requirements

- Python 3.7+
- NetworkX 3.0+
- OSMnx 1.6+
- Folium 0.14+
- PyQt5 5.15+
- Matplotlib 3.5+
- Pandas 1.5+
- NumPy 1.21+

## Contributing

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Acknowledgments

- OpenStreetMap contributors for providing map data
- NetworkX team for graph algorithms
- OSMnx developers for OSM integration
- Folium team for interactive mapping
