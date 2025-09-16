# Sentence Clustering and Profiling Project

This project is a command-line tool that analyzes a list of sentences from a `.docx` file, groups them into semantically similar clusters, and provides tools to help a user profile these clusters.

## Process Overview

The project follows a sophisticated NLP pipeline to achieve its goal:

1.  **Sentence Extraction**: Reads sentences from a specified `.docx` file.
2.  **Semantic Embedding**: Uses a pre-trained multilingual BERT model (`bert-base-multilingual-cased`) to convert each sentence into a high-dimensional vector that represents its semantic meaning. These embeddings are saved to `embeddings.npy` to speed up subsequent runs.
3.  **Optimal Cluster Discovery (Elbow Method)**: To determine the best number of clusters for the given data, the script `find_optimal_k.py` implements the Elbow Method. It runs K-Means for a range of `k` values and plots the resulting "inertia" to a file, `elbow_plot.png`, allowing the user to identify the optimal `k`.
4.  **Clustering**: The main script (`main.py`) uses the K-Means algorithm to group the sentence embeddings into a specified number of clusters. It also runs the DBSCAN algorithm for comparison.
5.  **Analysis & Reporting**: The `analyze_clusters.py` script processes the results, creating a separate, human-readable text file for each cluster in the `cluster_reports/` directory. This allows for easy review and profiling of each group.

## File Structure

-   `main.py`: The main script to run the full extraction, embedding, and clustering process.
-   `find_optimal_k.py`: A utility script to find the optimal number of clusters using the Elbow Method.
-   `analyze_clusters.py`: A utility script to generate human-readable report files from the clustering results.
-   `requirements.txt`: A list of all the Python dependencies required for the project.
-   `.gitignore`: Standard gitignore for a Python project to exclude virtual environments and cache files.
-   `data for ML.docx`: The input file where the source sentences should be placed.
-   `cluster_reports/`: The output directory where the final text file reports for each cluster are saved.
-   `elbow_plot.png`: The output graph from the Elbow Method script.
-   `embeddings.npy`: A file containing the saved sentence embeddings for faster re-runs.

## How to Use

1.  **Setup Environment**:
    ```bash
    # Create a virtual environment
    python -m venv venv

    # Activate the environment
    # On Windows:
    .\venv\Scripts\activate
    # On macOS/Linux:
    source venv/bin/activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Add Data**: Place your sentences in the `data for ML.docx` file.

4.  **Find Optimal `k` (Optional but Recommended)**:
    ```bash
    python find_optimal_k.py
    ```
    Open the generated `elbow_plot.png` and identify the "elbow" point. Update the `KMEANS_N_CLUSTERS` variable in `main.py` with this number.

5.  **Run Main Clustering**:
    ```bash
    python main.py
    ```
    This will generate the `results_kmeans.json` and `embeddings.npy` files.

6.  **Analyze Results**:
    ```bash
    python analyze_clusters.py
    ```
    This will create the final report files in the `cluster_reports/` directory.
