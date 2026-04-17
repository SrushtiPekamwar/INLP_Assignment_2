import torch
import numpy as np
from scipy.sparse import lil_matrix
from sklearn.decomposition import TruncatedSVD
import os
import argparse
import optuna
from dataset import BrownDataset

# count based embedding model using : Co-occurrence matrix, distance weighting, truncated svd

def build_cooccurrence_matrix(corpus, vocab_size, window_size=2):
    """
    Builds a sparse co-occurrence matrix from the corpus.
    Applies symmetric context window weighting (1/distance).
    """
    print(f"Building co-occurrence matrix with window size {window_size}")
    matrix = lil_matrix((vocab_size, vocab_size), dtype=np.float32) # list of lists
    # row : target word
    # column : context word
    
    for sentence in corpus:
        length = len(sentence)
        for i, target_word in enumerate(sentence):
            start = max(0, i - window_size)
            end = min(length, i + window_size + 1)
            
            for j in range(start, end):
                if i != j: # ignore self
                    context_word = sentence[j]
                    distance = abs(i - j)
                    # Weight by 1/distance, closer words matter more 
                    matrix[target_word, context_word] += 1.0 / distance
                    
    return matrix.tocsr()   # compressed sparse row, good for computation

def compute_ppmi(co_matrix, vocab_size):
    """
    Computes Positive Pointwise Mutual Information (PPMI) from the co-occurrence matrix.
    Uses sparse representations to avoid memory issues.
    """
    print("Computing PPMI matrix...")
    
    # Calculate row, column, and total sums
    # Using np.array(.sum()) returns a matrix/array of shape (1, n), so we flatten it
    row_sums = np.array(co_matrix.sum(axis=1)).flatten()
    col_sums = np.array(co_matrix.sum(axis=0)).flatten()
    total_sum = co_matrix.sum()
    
    # Avoid logs of zero by adding a tiny smoothing factor
    # But since it's sparse, we only operate on non-zero entries using the CSR data structure!
    
    # Getting the non-zero indices and their values from the CSR matrix
    co_matrix_coo = co_matrix.tocoo()
    rows = co_matrix_coo.row
    cols = co_matrix_coo.col
    data = co_matrix_coo.data
    
    # Calculate probabilities
    p_wc = data / total_sum
    p_w = row_sums[rows] / total_sum
    p_c = col_sums[cols] / total_sum
    
    # Calculate PMI: log(P(w, c) / (P(w) * P(c)))
    pmi_data = np.log2(p_wc / (p_w * p_c))
    
    # Apply Positive constrain: PPMI = max(PMI, 0)
    ppmi_data = np.maximum(pmi_data, 0.0)
    
    # Reconstruct the sparse matrix
    from scipy.sparse import csr_matrix
    ppmi_matrix = csr_matrix((ppmi_data, (rows, cols)), shape=(vocab_size, vocab_size))
    
    return ppmi_matrix

def train_svd(use_ppmi=True, check_variance=True):
    dataset = BrownDataset(min_freq=5)
    corpus = dataset.encode_corpus(subsample=False)
    
    window_size = 9     # best from optuna
    embedding_dim = 200 # matched to word2vec best
    
    co_matrix = build_cooccurrence_matrix(corpus, dataset.vocab_size, window_size)
    
    use_ppmi = False    # best from optuna
    if use_ppmi:
        process_matrix = compute_ppmi(co_matrix, dataset.vocab_size)
    else:
        process_matrix = co_matrix
        
    print(f"Applying TruncatedSVD to reduce dimensions to {embedding_dim}")
    # Use TruncatedSVD which handles sparse matrices efficiently
    svd = TruncatedSVD(n_components=embedding_dim, n_iter=7, random_state=42)
    embeddings = svd.fit_transform(process_matrix)
    
    explained_variance = svd.explained_variance_ratio_.sum()
    print(f"Explained variance ratio (for {embedding_dim} components): {explained_variance:.4f}")
    
    # Check total possible variance up to 500 components to give a baseline
    if check_variance:
        print("Checking variance for extended components (this will take longer)...")
        test_dim = min(500, dataset.vocab_size - 1)
        test_svd = TruncatedSVD(n_components=test_dim, n_iter=5, random_state=42)
        test_svd.fit(process_matrix)
        total_variance = test_svd.explained_variance_ratio_.sum()
        print(f"Explained variance ratio (for {test_dim} components): {total_variance:.4f}")
        
        # We can also plot it
        import matplotlib.pyplot as plt
        cumulative_variance = np.cumsum(test_svd.explained_variance_ratio_)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', markersize=2)
        plt.axvline(x=embedding_dim, color='r', linestyle='--', label=f'Chosen Dim ({embedding_dim})')
        plt.title('Cumulative Explained Variance by SVD Components (PPMI)')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.grid(True)
        plt.legend()
        plt.savefig('svd_variance_check.png')
        print("Saved variance plot to 'svd_variance_check.png'")
    
    # convert to torch tensor so we can use embeddings in pytorch models
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float32)
    
    # Save the embeddings and vocabulary mappings
    save_path = "svd_embeddings.pt"
    vocab_path = "svd_vocab.pt"
    
    torch.save(embeddings_tensor, save_path)
    torch.save({'word2id': dataset.word2id, 'id2word': dataset.id2word}, vocab_path)
    print(f"Saved SVD embeddings to {save_path} and vocab to {vocab_path}")

def objective(trial, dataset, corpus):
    window_size = trial.suggest_int('window_size', 2, 10)
    embedding_dim = trial.suggest_int('embedding_dim', 50, 300)
    use_ppmi = trial.suggest_categorical('use_ppmi', [True, False])
    
    co_matrix = build_cooccurrence_matrix(corpus, dataset.vocab_size, window_size)
    
    if use_ppmi:
        process_matrix = compute_ppmi(co_matrix, dataset.vocab_size)
    else:
        process_matrix = co_matrix
        
    svd = TruncatedSVD(n_components=embedding_dim, n_iter=7, random_state=42)
    svd.fit(process_matrix)
    
    score = svd.explained_variance_ratio_.sum()
    return score

def tune_svd(n_trials=10):
    print(f"Initializing dataset for SVD Optuna Tuning ({n_trials} trials)")
    dataset = BrownDataset(min_freq=5)
    corpus = dataset.encode_corpus(subsample=False)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial, dataset, corpus), n_trials=n_trials)
    
    print("\nBest hyperparameters:", study.best_params)
    print(f"Best Explained Variance Ratio: {study.best_value:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or tune SVD embeddings.")
    parser.add_argument('--tune', action='store_true', help='Run Optuna hyperparameter tuning')
    parser.add_argument('--trials', type=int, default=10, help='Number of trials for tuning')
    args = parser.parse_args()
    
    if args.tune:
        tune_svd(n_trials=args.trials)
    else:
        train_svd()
