import nltk
import re
from collections import Counter
import random
import torch
from nltk.corpus import brown

class BrownDataset:
    def __init__(self, min_freq=5, subsample_threshold=1e-3):
        self.min_freq = min_freq
        self.subsample_threshold = subsample_threshold

        self.corpus = []    # cleaned sentences
        self.vocab = {} # word -> count 
        self.word2id = {} # word -> id
        self.id2word = {} # id -> word
        
        self._load_and_preprocess()
        self._build_vocab()
        
    def _load_and_preprocess(self):
        try:
            nltk.data.find('corpora/brown')
        except LookupError:
            nltk.download('brown')
            
        
        # We will iterate through sentences, lowercase them, and remove non-alphanumeric tokens
        sentences = brown.sents()
        for sentence in sentences:
            cleaned_sentence = []
            for word in sentence:
                word = word.lower()
                # Keep only words with alphabetic characters
                if re.match(r'^[a-z]+$', word):
                    cleaned_sentence.append(word)
            if len(cleaned_sentence) > 1: # Ignore sentences with 0 or 1 word
                self.corpus.append(cleaned_sentence)
                
    def _build_vocab(self):
        # Count all words
        word_counts = Counter()
        for sentence in self.corpus:
            word_counts.update(sentence)
            
        # Filter by min_freq and assign IDs
        self.total_words = 0
        current_id = 0
        
        for word, count in word_counts.items():
            if count >= self.min_freq:
                self.vocab[word] = count
                self.word2id[word] = current_id
                self.id2word[current_id] = word
                self.total_words += count
                current_id += 1
                
        self.vocab_size = len(self.vocab)
        
        # Calculate discard probabilities for subsampling
        # The probability of randomly discarding a word during training
        self.discard_probs = {}
        for word, count in self.vocab.items():
            freq = count / self.total_words
            # Formula: p(w) = 1 - sqrt(t / f(w))
            prob = max(0, 1.0 - (self.subsample_threshold / freq)**0.5)
            self.discard_probs[word] = prob

    # Converts the words into word IDs, and optionally removes frequent words using subsampling
    def encode_corpus(self, subsample=True):
        encoded_corpus = [] # stores the final result
        for sentence in self.corpus:
            encoded_sentence = []   # converting the words into word IDs example: "the" -> 0, "cat" -> 1, "sat" -> 2, "on" -> 3, "the" -> 0, "mat" -> 4 
            for word in sentence:
                if word in self.word2id:    # if the word id is present 
                    if subsample:   # if subsampling is enabled, we randomly discard frequent words
                        if random.random() < self.discard_probs[word]:
                            continue
                    encoded_sentence.append(self.word2id[word])
            if len(encoded_sentence) > 1:
                encoded_corpus.append(encoded_sentence)
        return encoded_corpus

    def get_unigram_distribution(self):
        """Returns the unigram distribution for negative sampling (counts^0.75)"""
        counts = torch.zeros(self.vocab_size)
        for i in range(self.vocab_size):
            counts[i] = self.vocab[self.id2word[i]]
        
        # Raise to power 0.75
        counts = torch.pow(counts, 0.75)
        # Normalize
        probs = counts / torch.sum(counts)
        return probs

if __name__ == "__main__":
    dataset = BrownDataset(min_freq=5)
    print(f"Vocabulary size: {dataset.vocab_size}")
    print(f"Total valid words in corpus: {dataset.total_words}")
    encoded = dataset.encode_corpus()
    print(f"Number of sentences after processing: {len(encoded)}")
    print(dataset.corpus[:2])
    print()
    print(list(dataset.word2id.items())[:5])

    
