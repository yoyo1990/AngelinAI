'''
This script reads sentences from a DOCX file, generates sentence embeddings, 
and then clusters them using both DBSCAN and K-Means algorithms.
The results are saved to two separate JSON files for comparison.
'''

import os
import json
import docx
import nltk
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
from sklearn.cluster import DBSCAN, KMeans

# --- Constants ---
FILE_PATH = r"C:\Users\shove\זמני\יובב\אנגלינה\data for ML.docx"
OUTPUT_DBSCAN_JSON_PATH = r"C:\Users\shove\זמני\יובב\אנגלינה\results_dbscan.json"
OUTPUT_KMEANS_JSON_PATH = r"C:\Users\shove\זמני\יובב\אנגלינה\results_kmeans.json"
MODEL_NAME = 'bert-base-multilingual-cased'

# --- Algorithm Parameters ---
DBSCAN_EPS = 0.6
DBSCAN_MIN_SAMPLES = 3
KMEANS_N_CLUSTERS = 5

def download_nltk_punkt():
    """Downloads the NLTK 'punkt' and 'punkt_tab' tokenizers if not already present."""
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        print("One or more NLTK tokenizers (punkt, punkt_tab) not found. Downloading...")
        nltk.download('punkt')
        nltk.download('punkt_tab')
        print("Download complete.")

def extract_text_from_docx(file_path):
    """Reads a .docx file and returns its text content."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at: {file_path}")
    print(f"Reading text from {os.path.basename(file_path)}...")
    doc = docx.Document(file_path)
    full_text = [para.text for para in doc.paragraphs]
    return '\n'.join(full_text)

def get_sentence_embeddings(sentences, model, tokenizer):
    """Generates sentence embeddings using a BERT model."""
    print(f"Generating embeddings for {len(sentences)} sentences...")
    encoded_input = tokenizer(sentences, padding=True, truncation=True, return_tensors='pt', max_length=128)
    with torch.no_grad():
        model_output = model(**encoded_input)
    sentence_embeddings = model_output.last_hidden_state.mean(dim=1)
    print("Embeddings generated.")
    return sentence_embeddings.numpy()

def save_results(output_path, sentences, clusters):
    """Saves the clustering results to a JSON file."""
    output_data = []
    for i, sentence in enumerate(sentences):
        output_data.append({
            "id": i,
            "sentence": sentence,
            "cluster": int(clusters[i])
        })
    
    print(f"Saving results to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)

def main():
    """Main function to run the clustering pipeline."""
    download_nltk_punkt()
    
    # 1. Read and process text
    text = extract_text_from_docx(FILE_PATH)
    sentences = [s.strip() for s in nltk.sent_tokenize(text) if len(s.strip()) > 5]
    if not sentences:
        print("No valid sentences found in the document.")
        return

    # 2. Load model and generate embeddings
    print(f"Loading model: {MODEL_NAME}...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertModel.from_pretrained(MODEL_NAME)
    print("Model loaded.")
    embeddings = get_sentence_embeddings(sentences, model, tokenizer)

    # Save embeddings to a file for faster re-runs and external analysis
    print("Saving embeddings to embeddings.npy...")
    np.save('embeddings.npy', embeddings)

    # --- 3. Run DBSCAN ---
    print("\n--- Running DBSCAN ---")
    print(f"Performing DBSCAN clustering with eps={DBSCAN_EPS} and min_samples={DBSCAN_MIN_SAMPLES}...")
    dbscan = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, metric='cosine')
    dbscan_clusters = dbscan.fit_predict(embeddings)
    num_dbscan_clusters = len(set(dbscan_clusters)) - (1 if -1 in dbscan_clusters else 0)
    print(f"DBSCAN complete. Found {num_dbscan_clusters} clusters.")
    save_results(OUTPUT_DBSCAN_JSON_PATH, sentences, dbscan_clusters)

    # --- 4. Run K-Means ---
    print("\n--- Running K-Means ---")
    print(f"Performing K-Means clustering with n_clusters={KMEANS_N_CLUSTERS}...")
    kmeans = KMeans(n_clusters=KMEANS_N_CLUSTERS, random_state=42, n_init='auto')
    kmeans_clusters = kmeans.fit_predict(embeddings)
    print("K-Means complete.")
    save_results(OUTPUT_KMEANS_JSON_PATH, sentences, kmeans_clusters)
    
    print("\nProcess finished successfully!")

if __name__ == "__main__":
    main()