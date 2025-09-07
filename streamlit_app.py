import os
import json
from typing import Dict, List, Tuple

import streamlit as st
from streamlit_folium import st_folium
import folium

from data_loader import DataLoader
from baseline import BaselineAlgorithm
from gbfs import GreedyBestFirstSearch
from aco import AntColonyOptimization
from hybrid import HybridAlgorithm


@st.cache_resource(show_spinner=False)
def get_loader(radius_m: int = 1500) -> DataLoader:
	loader = DataLoader(radius_m=radius_m)
	if not loader.load_graph("hcmc_graph.pkl"):
		loader.download_osm_data()
		loader.create_weighted_graph()
		loader.save_graph()
	else:
		loader.create_weighted_graph()
	return loader


def nearest_node(loader: DataLoader, lat: float, lon: float) -> int:
	"""Return nearest graph node to a lat/lon point.

	Tries osmnx fast method first; falls back to a numpy haversine search
	when optional dependencies (e.g., scipy) are unavailable.
	"""
	try:
		import osmnx as ox
		return ox.distance.nearest_nodes(loader.graph, X=[lon], Y=[lat])[0]
	except Exception:
		# Fallback: simple haversine over all nodes
		import math
		nodes = list(loader.graph.nodes())
		if not nodes:
			raise RuntimeError("Graph has no nodes")
		lat_rad = math.radians(lat)
		lon_rad = math.radians(lon)
		best_node = nodes[0]
		best_dist = float("inf")
		for n in nodes:
			ny = loader.graph.nodes[n].get('y')
			nx = loader.graph.nodes[n].get('x')
			if ny is None or nx is None:
				continue
			ny_r = math.radians(ny)
			nx_r = math.radians(nx)
			dlat = ny_r - lat_rad
			dlon = nx_r - lon_rad
			a = math.sin(dlat/2)**2 + math.cos(lat_rad) * math.cos(ny_r) * math.sin(dlon/2)**2
			d = 2 * 6371000 * math.asin(math.sqrt(a))
			if d < best_dist:
				best_dist = d
				best_node = n
		return best_node


def run_algorithm(name: str, loader: DataLoader, start: int, end: int):
	if name == "baseline":
		algo = BaselineAlgorithm(loader.weighted_graph)
	elif name.startswith("gbfs_"):
		heur = name.split("_", 1)[1]
		algo = GreedyBestFirstSearch(loader.weighted_graph, heur)
	elif name == "aco":
		algo = AntColonyOptimization(loader.weighted_graph, num_ants=20, num_iterations=30)
	elif name == "hybrid":
		algo = HybridAlgorithm(loader.weighted_graph)
	else:
		raise ValueError("Unknown algorithm")
	return algo.find_shortest_path(start, end)


def build_map(loader: DataLoader, start: int = None, end: int = None, paths: Dict[str, Dict] = None):
	m = folium.Map(location=[10.7769, 106.7009], zoom_start=13, tiles="OpenStreetMap")
	# Show base edges (subsampled for speed)
	edges = list(loader.graph.edges(keys=True, data=True))
	for idx, (u, v, key, data) in enumerate(edges[::max(1, len(edges)//400)]):
		uy, ux = loader.graph.nodes[u]['y'], loader.graph.nodes[u]['x']
		vy, vx = loader.graph.nodes[v]['y'], loader.graph.nodes[v]['x']
		folium.PolyLine([(uy, ux), (vy, vx)], color="#9aa7b0", weight=1, opacity=0.5).add_to(m)
	# Markers
	if start is not None:
		folium.Marker((loader.graph.nodes[start]['y'], loader.graph.nodes[start]['x']),
					tooltip="Start", icon=folium.Icon(color="green", icon="play")).add_to(m)
	if end is not None:
		folium.Marker((loader.graph.nodes[end]['y'], loader.graph.nodes[end]['x']),
					tooltip="End", icon=folium.Icon(color="red", icon="stop")).add_to(m)
	# Paths
	colors = {
		"baseline": "red",
		"gbfs_euclidean": "blue",
		"gbfs_manhattan": "green",
		"gbfs_haversine": "purple",
		"aco": "orange",
		"hybrid": "darkred",
	}
	if paths:
		for name, res in paths.items():
			if not res["info"]["success"] or not res["path"]:
				continue
			coords = [(loader.graph.nodes[n]['y'], loader.graph.nodes[n]['x']) for n in res["path"] if n in loader.graph.nodes]
			folium.PolyLine(coords, color=colors.get(name, "black"), weight=4, opacity=0.9,
						  tooltip=f"{name}: {res['distance']:.1f} m",
						  popup=f"Algorithm: {name}<br>Total distance: {res['distance']:.1f} m").add_to(m)
			# Add per-segment markers (limited)
			for i in range(min(20, len(res["path"]) - 1)):
				u, v = res["path"][i], res["path"][i+1]
				try:
					edge_data = loader.graph[u][v]
					seg = list(edge_data.values())[0].get('length', 0.0)
					uy, ux = loader.graph.nodes[u]['y'], loader.graph.nodes[u]['x']
					vy, vx = loader.graph.nodes[v]['y'], loader.graph.nodes[v]['x']
					mid = ((uy+vy)/2, (ux+vx)/2)
					folium.CircleMarker(mid, radius=2, color=colors.get(name, "black"), fill=True,
									  popup=f"{name} segment: {seg:.1f} m").add_to(m)
				except Exception:
					pass
	return m


def main():
	st.set_page_config(page_title="Traffic Routing - HCMC", layout="wide")
	st.title("Traffic Routing - Ho Chi Minh City")

	with st.sidebar:
		st.header("Controls")
		radius = st.slider("Download radius (meters)", 800, 5000, 1500, 100)
		loader = get_loader(radius)
		algos = st.multiselect("Algorithms", [
			"baseline", "gbfs_euclidean", "gbfs_manhattan", "gbfs_haversine", "aco", "hybrid"
		], default=["baseline", "gbfs_haversine"]) 
		st.caption("Tip: ACO/Hybrid are slower")

	# State
	if "start" not in st.session_state:
		st.session_state.start = None
	if "end" not in st.session_state:
		st.session_state.end = None
	if "paths" not in st.session_state:
		st.session_state.paths = {}

	st.write("Click on the map to set Start (first click) and End (second click). Click again to reset.")
	m = build_map(loader, st.session_state.start, st.session_state.end, st.session_state.paths)
	map_data = st_folium(m, height=650, returned_objects=["last_object_clicked"])

	if map_data and map_data.get("last_object_clicked"):
		lat = map_data["last_object_clicked"]["lat"]
		lon = map_data["last_object_clicked"]["lng"]
		node = nearest_node(loader, lat, lon)
		if st.session_state.start is None:
			st.session_state.start = node
			st.success(f"Start set: {node}")
		elif st.session_state.end is None:
			st.session_state.end = node
			st.success(f"End set: {node}")
		else:
			# Reset
			st.session_state.start = node
			st.session_state.end = None
			st.session_state.paths = {}

	col1, col2, col3 = st.columns(3)
	with col1:
		if st.button("Random Points"):
			nodes = loader.get_random_nodes(2)
			st.session_state.start, st.session_state.end = nodes[0], nodes[1]
			st.session_state.paths = {}
	with col2:
		if st.button("Clear"):
			st.session_state.start = None
			st.session_state.end = None
			st.session_state.paths = {}
	with col3:
		if st.button("Run") and st.session_state.start and st.session_state.end:
			paths = {}
			for name in algos:
				with st.spinner(f"Running {name}..."):
					path, dist, info = run_algorithm(name, loader, st.session_state.start, st.session_state.end)
					paths[name] = {"path": path, "distance": dist, "info": info}
			st.session_state.paths = paths

	# Render updated map with paths
	m2 = build_map(loader, st.session_state.start, st.session_state.end, st.session_state.paths)
	st_folium(m2, height=650)

	# Results table
	if st.session_state.paths:
		st.subheader("Results")
		for name, res in st.session_state.paths.items():
			if res["info"]["success"]:
				st.write(f"- {name}: {res['distance']:.1f} m, time: {res['info']['execution_time']:.4f} s, length: {res['info']['path_length']}")
			else:
				st.write(f"- {name}: failed")


if __name__ == "__main__":
	main()
