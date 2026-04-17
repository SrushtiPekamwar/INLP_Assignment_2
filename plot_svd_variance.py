import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from dataset import BrownDataset
from svd_embeddings import build_cooccurrence_matrix
import os

def plot_variance():
    print("Loading dataset...")
    dataset = BrownDataset(min_freq=5)
    corpus = dataset.encode_corpus(subsample=False)
    
    window_size = 5
    max_components = 500
    
    print("Building co-occurrence matrix...")
    co_matrix = build_cooccurrence_matrix(corpus, dataset.vocab_size, window_size)
    
    # If vocab size is smaller than max_components, adjust max_components
    max_components = min(max_components, dataset.vocab_size - 1)
    
    print(f"Applying TruncatedSVD with {max_components} components...")
    svd = TruncatedSVD(n_components=max_components, n_iter=7, random_state=42)
    svd.fit(co_matrix)
    
    explained_variance_ratio = svd.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print("Generating plot...")
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_components + 1), cumulative_variance, linestyle='-', color='b')
    plt.title('Cumulative Explained Variance vs. Number of Dimensions (SVD)')
    plt.xlabel('Number of Dimensions')
    plt.ylabel('Cumulative Explained Variance Ratio')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plot_path = os.path.join(os.path.dirname(__file__), 'svd_variance_plot.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {plot_path}")

if __name__ == "__main__":
    plot_variance()
