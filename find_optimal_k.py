
'''
This script implements the Elbow Method to find the optimal number of clusters (k)
for K-Means clustering. It loads pre-computed embeddings, runs K-Means for a
range of k values, and plots the inertia to find the 'elbow' point.
'''

import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os

# --- Constants ---
EMBEDDINGS_FILE = 'embeddings.npy'
PLOT_OUTPUT_FILE = 'elbow_plot.png'
MAX_K = 20  # Maximum number of clusters to test

def find_optimal_k(embeddings_path, plot_path):
    """
    Loads embeddings, calculates inertia for a range of k values,
    and saves a plot of the results.
    """
    # 1. Load the pre-computed embeddings
    try:
        print(f"Loading embeddings from {embeddings_path}...")
        embeddings = np.load(embeddings_path)
    except FileNotFoundError:
        print(f"Error: Embeddings file not found at '{embeddings_path}'.")
        print("Please run main.py first to generate the embeddings.")
        return

    # 2. Run K-Means for a range of k values
    k_range = range(2, MAX_K + 1)
    inertias = []

    print(f"Calculating inertia for k from 2 to {MAX_K}...")
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans.fit(embeddings)
        inertias.append(kmeans.inertia_)
        print(f"  k={k}, inertia={kmeans.inertia_:.2f}")

    # 3. Plot the results
    print(f"\nPlotting the results and saving to {plot_path}...")
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertias, 'bx-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method For Optimal k')
    plt.xticks(k_range)
    plt.grid(True)
    
    # Save the plot to a file
    plt.savefig(plot_path)
    print("Plot saved successfully.")

if __name__ == "__main__":
    find_optimal_k(EMBEDDINGS_FILE, PLOT_OUTPUT_FILE)
