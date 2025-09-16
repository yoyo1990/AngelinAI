'''
This script reads the JSON output from a clustering script, and for each cluster,
creates a separate text file containing all its sentences.
It cleans the output directory before creating new files.
'''

import json
import os
from collections import defaultdict

# The file to analyze
INPUT_FILE = "results_kmeans.json"
# The directory to save the report files to
OUTPUT_DIR = "cluster_reports"

def create_cluster_files(input_path, output_dir):
    """
    Reads a JSON file with clustered sentences and creates a separate
    text file for each cluster, cleaning the target directory first.
    """
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Input file not found at '{input_path}'.")
        return

    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Clean up old report files from the directory
    print(f"Cleaning up old files in '{output_dir}'...")
    for old_file in os.listdir(output_dir):
        file_path_to_remove = os.path.join(output_dir, old_file)
        try:
            if os.path.isfile(file_path_to_remove):
                os.remove(file_path_to_remove)
        except Exception as e:
            print(f"Error while deleting file {file_path_to_remove}: {e}")
    print("Cleanup complete.")

    # Group sentences by cluster ID
    clusters = defaultdict(list)
    for item in data:
        clusters[item['cluster']].append(item['sentence'])

    print(f"Found {len(clusters)} clusters. Creating a file for each...")

    # Create a separate file for each cluster
    for cluster_id, sentences in clusters.items():
        cluster_name = f"cluster_{cluster_id}.txt"
        file_path = os.path.join(output_dir, cluster_name)
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"# Sentences for Cluster #{cluster_id}\n")
                f.write(f"# Total: {len(sentences)} sentences\n")
                f.write("="*30 + "\n\n")
                
                for sentence in sentences:
                    cleaned_sentence = ' '.join(sentence.strip().split())
                    f.write(cleaned_sentence + '\n')
        except IOError as e:
            print(f"Error writing to file '{file_path}': {e}")

    print("Finished creating cluster files.")

if __name__ == "__main__":
    create_cluster_files(INPUT_FILE, OUTPUT_DIR)