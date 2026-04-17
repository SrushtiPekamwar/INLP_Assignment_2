import torch
import torch.nn as nn
import torch.optim as optim
from dataset import BrownDataset
import random
from tqdm import tqdm
import math
import optuna
import argparse

# Predicts the context given the center word
class SkipGramNeg(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SkipGramNeg, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # 2 embeddings, one when the word is center and one when the word is context 
        # each row = embedding of one word, word id -> vector
        self.in_embed = nn.Embedding(vocab_size, embedding_dim, sparse=True)  # matrix for center word, creates embedding matrix of size (vocab_size, embedding_dim)
        self.out_embed = nn.Embedding(vocab_size, embedding_dim, sparse=True)  # matrix for context word, creates embedding matrix of size (vocab_size, embedding_dim)
        
        # Initialize weights
        initrange = 1.0 / self.embedding_dim
        self.in_embed.weight.data.uniform_(-initrange, initrange)
        self.out_embed.weight.data.uniform_(-initrange, initrange)

    def forward(self, input_words, target_words, negative_words):
        # next 3 lines madhye sagalyanchi embeddings bhetatat
        in_vectors = self.in_embed(input_words) # (batch_size, embedding_dim), for each word ID in input_words, look up its vector in the embedding matrix
        out_vectors = self.out_embed(target_words) # (batch_size, embedding_dim), for each word ID in target_words, look up its vector in the embedding matrix
        neg_vectors = self.out_embed(negative_words) # (batch_size, num_negatives, embedding_dim), for each word ID in negative_words, look up its vector in the embedding matrix. Embedding layer rule: Output shape = input shape + embedding_dim
        
        # Positive loss
        # bmm required 3D tensors, so nsqueeze to add dimension
        pos_score = torch.bmm(
            out_vectors.unsqueeze(1),  # (batch_size, 1, embedding_dim)
            in_vectors.unsqueeze(2)  # (batch_size, embedding_dim, 1)
        ).squeeze() # (batch_size,), computes dot product between each target vector and input vector

        # negative log likelihood because if probability is high loss should be low
        pos_loss = -torch.nn.functional.logsigmoid(pos_score) # (batch_size,)
        
        # Negative loss
        neg_score = torch.bmm(
            neg_vectors, 
            -in_vectors.unsqueeze(2)
        ).squeeze(2) # (batch_size, num_negatives), computes dot product between each negative vector and input vector
        neg_loss = -torch.sum(torch.nn.functional.logsigmoid(neg_score), dim=1) # (batch_size,)
        
        return torch.mean(pos_loss + neg_loss)

def generate_batches(corpus, window_size, batch_size, unigram_dist, num_negatives):
    """This function generates all (center, context) pairs, generates negative samples and yields batches for training"""
    data = []
    for sentence in corpus:
        length = len(sentence)
        for i, input_word in enumerate(sentence):
            start = max(0, i - window_size)
            end = min(length, i + window_size + 1)
            
            for j in range(start, end):
                if i != j:
                    target_word = sentence[j]
                    data.append((input_word, target_word))
                    
    random.shuffle(data)
    
    # Generate negative samples for the entire dataset
    num_samples = len(data) * num_negatives
    # Randomly sample indices based on given probabilities.
    all_negatives = torch.multinomial(unigram_dist, num_samples, replacement=True)  # It samples word IDs according to: P(w)∝count(w)^0.75
    all_negatives = all_negatives.view(len(data), num_negatives)    # Each training pair gets 5 negative words
    
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        input_words = torch.tensor([x[0] for x in batch], dtype=torch.long) # take first element of each pair
        target_words = torch.tensor([x[1] for x in batch], dtype=torch.long) # take second element of each pair
        negative_words = all_negatives[i:i+batch_size]
        
        yield input_words, target_words, negative_words # sends batch of (input_word, target_word, negative_words) to the model

def train_word2vec():
    print("Initializing dataset for Word2Vec")
    dataset = BrownDataset(min_freq=5)
    corpus = dataset.encode_corpus(subsample=True)  # converts words -> words ids, subsampling
    
    # hyperparameters
    window_size = 3     # best from optuna
    batch_size = 256    # best from optuna
    num_negatives = 2   # best from optuna
    embedding_dim = 200 # best from optuna
    epochs = 11         # best from optuna
    learning_rate = 0.0092  # best from optuna
    
    unigram_dist = dataset.get_unigram_distribution()   # computes P(w)∝count(w)^0.75
    
    # Model & Optimizer
    model = SkipGramNeg(dataset.vocab_size, embedding_dim)  # creates in_embed and out_embed
    optimizer = optim.SparseAdam(model.parameters(), lr=learning_rate)
    
    device = torch.device("cpu")
    model.to(device)
    unigram_dist = unigram_dist.to(device)
    
    print(f"Training on device: {device}")
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        batches = generate_batches(corpus, window_size, batch_size, unigram_dist, num_negatives)

        for input_words, target_words, negative_words in batches:
            input_words = input_words.to(device)
            target_words = target_words.to(device)
            negative_words = negative_words.to(device)
            
            optimizer.zero_grad()   # clearing old gradients
            loss = model(input_words, target_words, negative_words)
            loss.backward()         # backpropagation
            optimizer.step()        # updating weights
            
            total_loss += loss.item()   # accumulating loss
            num_batches += 1
            
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")
        
    # Save the input embeddings
    embeddings_tensor = model.in_embed.weight.data.cpu()
    
    save_path = "word2vec_embeddings.pt"
    vocab_path = "w2v_vocab.pt"
    
    torch.save(embeddings_tensor, save_path)
    torch.save({'word2id': dataset.word2id, 'id2word': dataset.id2word}, vocab_path)
    print(f"Saved Word2Vec embeddings to {save_path} and vocab to {vocab_path}")

def objective(trial, dataset, corpus, unigram_dist, device):
    window_size = trial.suggest_int('window_size', 2, 8)
    embedding_dim = trial.suggest_categorical('embedding_dim', [50, 100, 200, 300])
    epochs = trial.suggest_int('epochs', 5, 15)
    learning_rate = trial.suggest_float('learning_rate', 1e-3, 1e-1, log=True)
    batch_size = trial.suggest_categorical('batch_size', [128, 256, 512, 1024])
    num_negatives = trial.suggest_int('num_negatives', 2, 10)

    model = SkipGramNeg(dataset.vocab_size, embedding_dim)
    optimizer = optim.SparseAdam(model.parameters(), lr=learning_rate)
    model.to(device)
    
    avg_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        batches = generate_batches(corpus, window_size, batch_size, unigram_dist, num_negatives)

        for input_words, target_words, negative_words in batches:
            input_words = input_words.to(device)
            target_words = target_words.to(device)
            negative_words = negative_words.to(device)
            
            optimizer.zero_grad()
            loss = model(input_words, target_words, negative_words)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        
        trial.report(avg_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return avg_loss

def tune_word2vec():
    print("Initializing dataset for Optuna Tuning")
    dataset = BrownDataset(min_freq=5)
    corpus = dataset.encode_corpus(subsample=True)
    unigram_dist = dataset.get_unigram_distribution()
    device = torch.device("cpu")
    unigram_dist = unigram_dist.to(device)
    
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, dataset, corpus, unigram_dist, device), n_trials=10)
    
    print("Best hyperparameters:", study.best_params)
    print("Best average loss:", study.best_value)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or tune Word2Vec model.")
    parser.add_argument('--tune', action='store_true', help='Run Optuna hyperparameter tuning')
    args = parser.parse_args()
    
    if args.tune:
        tune_word2vec()
    else:
        train_word2vec()
