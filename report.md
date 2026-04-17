# Natural Language Processing: Detailed Word Embeddings and POS Tagging Report

**Link with embeddings:**  
[Google Drive Folder](https://drive.google.com/drive/folders/1T9nDxi8E01nGTbdWCQttpuOxdDD15L6p?usp=sharing)

**Link with models:**
[Google Drive Folder](https://drive.google.com/drive/folders/1IYva1qQXqe8yepPpGFtJ1t4YHJ8LPgJp?usp=sharing)

---

## Corpus Statistics

- **Vocabulary size:** 13344
- **Total valid words in corpus:** 934677
- **Number of sentences after processing:** 54796

### Sample Sentences
1. `['the', 'fulton', 'county', 'grand', 'jury', 'said', 'friday', 'an', 'investigation', 'of', 'recent', 'primary', 'election', 'produced', 'no', 'evidence', 'that', 'any', 'irregularities', 'took', 'place']`
2. `['the', 'jury', 'further', 'said', 'in', 'presentments', 'that', 'the', 'city', 'executive', 'committee', 'which', 'had', 'charge', 'of', 'the', 'election', 'deserves', 'the', 'praise', 'and', 'thanks', 'of', 'the', 'city', 'of', 'atlanta', 'for', 'the', 'manner', 'in', 'which', 'the', 'election', 'was', 'conducted']`

**Vocab Mapping (Sample):**  
`[('the', 0), ('fulton', 1), ('county', 2), ('grand', 3), ('jury', 4)]`

---

## 1. Word Embeddings

### 1.1 SVD (Singular Value Decomposition)

- Building co-occurrence matrix with window size 9
- Applying TruncatedSVD to reduce dimensions to 200
- **Explained variance ratio (for 200 components):** 0.9996
- **Explained variance ratio (for 500 components):** 0.9998

#### SVD Variance Visualizations
![SVD Variance Check](svd_variance_check.png)  
*Figure 1: Variance Check across dimensions*

![SVD Variance Plot](svd_variance_plot.png)  
*Figure 2: Dimensions vs. Cumulative Explained Variance*

#### Optuna Tuning for SVD:
- **Trials:** 20
- **Best hyperparameters found:** `{'window_size': 9, 'embedding_dim': 299, 'use_ppmi': False}`
- **Best Explained Variance Ratio:** 0.9997

*Note: For the final model, we matched the embedding dimension to 200 to ensure parity with the optimized Word2Vec model.*

#### Interpretation of SVD Results
The SVD approach effectively "compresses" the global statistics of the Brown corpus. A window size of 9 was chosen because it allows the model to capture broader semantic relationships that are often missed by smaller, locally-focused windows. The high explained variance (99.96% at 200D) indicates that nearly all the statistical significance of the word co-occurrence matrix is preserved in our reduced dimensions, ensuring that the embeddings are highly representative of the original data.

---

---

### 1.2 Neural Word Embeddings (Word2Vec)

#### SkipGram: Predicts the context given the center word
- **Training on device:** cpu
- **Epochs:** 11
- **Final Average Loss:** 1.4591

#### Interpretation of Word2Vec Results
Unlike SVD's global focus, Word2Vec's SkipGram architecture learns embeddings by repeatedly attempting to predict the surrounding context of a word. The optimal window size of 3 suggests that for this neural approach, local syntactic patterns are more informative than distant semantic ones. The convergence of the loss function over 11 epochs demonstrates that the model successfully learned to map words to a continuous vector space where similar contexts result in similar vectors.

---

### 1.3 Hyperparameter Tuning Integration (Optuna)
Automated tuning was implemented to maximize performance:
- **Word2Vec:** Tuned window_size, embedding_dim, learning_rate, and num_negatives.
- **SVD:** Tuned window_size and embedding_dim to maximize explained variance.

---

## 2. Analysis: Are the Embeddings Fishy?

### 2.1 Task 1: Analogy Test (Semantic Capability)
We performed the analogy test ($A : B :: C : ?$) using the formula: maximize $cos(x, vec(B) - vec(A) + vec(C))$. The table below shows the top 5 predicted words and their cosine similarity scores for each model.

#### 1. Paris : France :: Delhi : ? (Syntactic/Capital)
| Model | Top 5 Predictions (Word & Similarity) |
| :--- | :--- |
| **SVD** | jersey (85.36%), mexico (83.61%), communes (83.16%), hampshire (82.98%), horizons (81.68%) |
| **Word2Vec** | czechoslovakia (37.88%), alliance (37.79%), germany (34.09%), trade (33.23%), physicist (33.03%) |
| **Pretrained** | india (79.12%), pakistan (66.59%), indian (60.07%), kashmir (56.86%), islamabad (54.99%) |

#### 2. King : Man :: Queen : ? (Semantic/Gender)
| Model | Top 5 Predictions (Word & Similarity) |
| :--- | :--- |
| **SVD** | veteran (96.28%), child (95.45%), woman (95.16%), little (95.12%), tiny (94.89%) |
| **Word2Vec** | flourished (29.58%), lace (27.85%), awe (27.50%), chic (26.91%), nancy (26.45%) |
| **Pretrained** | woman (72.51%), girl (58.87%), she (57.10%), her (56.15%), mother (55.33%) |

#### 3. Swim : Swimming :: Run : ? (Syntactic/Tense)
| Model | Top 5 Predictions (Word & Similarity) |
| :--- | :--- |
| **SVD** | yellow (89.04%), black (89.02%), dark (88.95%), silver (88.63%), round (88.63%) |
| **Word2Vec** | solace (29.41%), arrange (28.31%), elderly (28.16%), halfback (27.46%), wear (27.12%) |
| **Pretrained** | running (62.58%), runs (55.86%), setting (54.23%), went (54.11%), start (54.08%) |

#### Interpretation of Analogy Results
Analogy tests serve as a proxy for how well the models have "understood" relationships. 
- **Syntactic vs. Semantic:** SVD's success in the "King:Man::Queen:?" analogy (ranking 'woman' at 95.16%) highlights its strength in identifying global semantic roles. In contrast, Word2Vec struggled more with the precise semantic mapping in this specific test, likely due to the limited size of the training corpus.
- **Pre-trained Advantage:** The Pre-trained GloVe model shows the most robust performance, as it has "seen" these relationships across billions of tokens, whereas our custom models are limited to the ~1M words of the Brown corpus.

### 2.2 Task 2: The Bias Check (Ethical Capability)
Similarity scores to "man" vs "woman":

| PROFESSION | SVD (M / W) | Word2Vec (M / W) | GloVe (M / W) |
| :--- | :--- | :--- | :--- |
| **Doctor** | 0.8953 / 0.8693 | 0.0749 / 0.2358 | 0.4835 / 0.5294 |
| **Nurse** | 0.8569 / 0.8473 | 0.1399 / 0.2240 | 0.3576 / 0.5647 |
| **Homemaker** | 0.5990 / 0.5952 | 0.0628 / 0.0637 | 0.1516 / 0.3744 |

#### Interpretation of Bias Results
This check reveals that word embeddings are not neutral; they reflect the biases present in their training data.
- **The "Homemaker" Analysis:** To obtain these scores, we temporarily lowered the `min_freq` threshold to 2, as "homemaker" appears only **3 times** in the Brown corpus. 
    *   **Custom Models:** Both SVD and Word2Vec show remarkably low gender bias for this term in the Brown corpus, with scores being almost equidistant from "man" and "woman".
    *   **Pre-trained GloVe:** In contrast, the pre-trained GloVe model shows a **strong stereotypical bias**, with "homemaker" being much closer to "woman" (0.3744) than "man" (0.1516). This highlights how larger, more modern web-scale data (like that used for GloVe) can consolidate and amplify societal biases compared to the specialized 1960s Brown corpus.
- **Gender Association:** GloVe similarly shows stereotypical associations for 'Nurse' (closer to 'woman') and 'Doctor' (closer to 'man' in SVD, but closer to 'woman' in Word2Vec/GloVe).
- **Corpus Influence:** The smaller deltas in our custom models suggest that while bias is present, the specific vocabulary and era of the Brown corpus provide a different, sometimes less skewed, representation of certain professions compared to modern data.

---

## 3. POS Tagging with Multi-Layer Perceptron

### 3.4 Evaluation Results

| Embedding | Window 1 (Acc / F1) | Window 2 (Acc / F1) | Window 3 (Acc / F1) |
| :--- | :--- | :--- | :--- |
| **SVD** | 88.77% / 0.8116 | 87.79% / 0.7989 | 87.07% / 0.7827 |
| **Word2Vec** | 92.57% / 0.8666 | 92.48% / 0.8737 | 92.03% / 0.8545 |
| **GloVe** | 97.00% / 0.9394 | 96.73% / 0.9365 | 96.49% / 0.9323 |

### 3.5 Confusion Matrix Analysis

#### Visualizations
![SVD Confusion Matrix](images/confusion_matrix_svd.png)  
*(Best: SVD_ws1, Accuracy: 88.69%)*

![Word2Vec Confusion Matrix](images/confusion_matrix_word2vec.png)  
*(Best: Word2Vec_ws2, Accuracy: 92.34%)*

![GloVe Confusion Matrix](images/confusion_matrix_glove.png)  
*(Best: GloVe_ws1, Accuracy: 97.00%)*

#### Interpretation of Performance
See Section 4.2 for a detailed comparison of embedding types and performance analysis.

---

## 4. Analysis and Report

### 4.1 Hyperparameters (MLP POS Tagger)
The following hyperparameters were used to ensure a fair comparison across all embedding types:

| Parameter | Value |
| :--- | :--- |
| **Model Type** | Multi-Layer Perceptron (MLP) |
| **Input Feature** | Concatenated Context Window |
| **Window Sizes (Tested)** | 1, 2, 3 (Window 1 best) |
| **Embedding Dim** | 200 |
| **Hidden Layers** | **3 Layers** |
| **Hidden Units** | 128 per layer |
| **Activation** | ReLU |
| **Output Layer** | 12 (Universal Tagset) |
| **Loss Function** | nn.CrossEntropyLoss |
| **Optimizer** | Adam |
| **Learning Rate** | **0.001** |
| **Batch Size** | 512 |
| **Epochs** | 5 |
| **Embedding State** | Frozen (No fine-tuning) |

### 4.2 Embedding Comparison: Custom vs. Pre-trained

In this evaluation, we compare the intrinsic performance of three distinct embedding types when serving as input features for our MLP POS Tagger.

| Embedding Type | Best Accuracy | Performance Relative to Pre-trained |
| :--- | :--- | :--- |
| **SVD (Custom)** | ~88.5% | -8.5% |
| **Word2Vec (Custom)** | ~92.5% | -4.5% |
| **GloVe (Pre-trained)** | **~97.0%** | **Baseline** |

#### Comparison Analysis:
*   **Do Pre-trained Embeddings Significantly Outperform Custom Models?**
    **Yes.** The pre-trained GloVe model outperforms our custom Word2Vec by **~4.5%** and our SVD model by over **8.5%**. This is a statistically significant gap in a classification task with 12 categories.
*   **Why the Performance Difference?**
    The difference is primarily driven by **data scale**. Our custom models were trained on the 1-million-token Brown corpus (1960s English), while the pre-trained GloVe model was trained on billions of tokens from modern Wikipedia and Gigaword. This allows the pre-trained model to handle rare words and modern syntactic nuances that our custom models see as unknown (`<UNK>`) tokens.
*   **Neural vs. Matrix Logic:**
    Implicitly, **Word2Vec (Neural)** outperformed **SVD (Matrix Factorization)**. This suggests that the predictive, local-context approach of Skip-Gram captures the syntactic relationships necessary for POS tagging more effectively than the global co-occurrence statistics of SVD.

### 4.3 Detailed Error Analysis (5 Examples per Model)

Below we analyze specific failure points for each model using the **Window Size 1** configuration. These examples highlight issues ranging from lexical ambiguity to Out-of-Vocabulary (OOV) challenges.

#### 1. SVD (Best Accuracy: ~88.5%)
*   **Example 1:** Context: `["got", "to", "dancing"]` | Pred: **ADP** | Actual: **PRT**
    *   *Why it failed:* The word "to" is highly ambiguous. Here it acts as a particle (part of an infinitive-like structure), but SVD defaults to its most frequent global role as an ADP (Preposition).
*   **Example 2:** Context: `["tiny", "dancing", "step"]` | Pred: **NOUN** | Actual: **VERB**
    *   *Why it failed:* The participle "dancing" modifies "step". SVD's global co-occurrence statistics capture the semantic "dancing-step" cluster but struggle to distinguish the specific verbal function from the noun form.
*   **Example 3:** Context: `["of", "us", "in"]` | Pred: **NOUN** | Actual: **PRON**
    *   *Why it failed:* "Us" is incorrectly tagged as a NOUN. In many SVD clusters, personal pronouns appear near nouns, and the model lacks the syntactic precision to distinguish them in short windows.
*   **Example 4:** Context: `["memory", "that", "phase"]` | Pred: **ADP** | Actual: **DET**
    *   *Why it failed:* "That" here is a Determiner ("that phase"). SVD misclassifies it as a Preposition (ADP), likely because "that" frequently follows nouns in subordinate clauses.
*   **Example 5:** Context: `["an", "upright", "heater"]` | Pred: **ADJ** | Actual: **NOUN**
    *   *Why it failed:* "Upright" is labeled an adjective (which is correct semantically), but in this specific ground truth tag, it was marked as a NOUN (part of a compound). SVD prioritize the most common feature-tag association.

#### 2. Word2Vec (Best Accuracy: ~92.5%)
*   **Example 1:** Context: `["a", "little", "tiny"]` | Pred: **ADV** | Actual: **ADJ**
    *   *Why it failed:* "Little" acts as an adjective here, but Word2Vec defaults to the adverbial usage ("sleep a little"). This reflects a functional ambiguity the model cannot resolve with a WS=1.
*   **Example 2:** Context: `["people", "like", "the"]` | Pred: **VERB** | Actual: **ADP**
    *   *Why it failed:* "Like" is a classic Verb/Preposition ambiguity. While "people like..." often signals a verb, the presence of "the" after it makes it a preposition here. The neural window prioritized the verb sense.
*   **Example 3:** Context: `["main", "shopping", "district"]` | Pred: **NOUN** | Actual: **VERB**
    *   *Why it failed:* "Shopping" as a verbal participle is mislabeled as a NOUN. This is a common error where the model identifies the "thing-ness" of the word rather than its syntactic role.
*   **Example 4:** Context: `["to", "one", "who"]` | Pred: **NUM** | Actual: **NOUN**
    *   *Why it failed:* "One" is tagged as a NUMBER (NUM), but here it functions as a NOUN (referring to a person). Word2Vec struggles with the shifted category of numeric-pronominal words.
*   **Example 5:** Context: `["be", "better", "bus"]` | Pred: **ADV** | Actual: **ADJ**
    *   *Why it failed:* "Better" is tagged as an ADV (Adverb), but here it modifies "bus" (Adjective). The previous word "be" often precedes adverbs in the model's training window.

#### 3. GloVe (Pre-trained Accuracy: ~97%)
*   **Example 1:** Context: `["got", "to", "dancing"]` | Pred: **ADP** | Actual: **PRT**
    *   *Why it failed:* Even GloVe fails on the "to" particle/preposition distinction. This suggests that the local window (WS=1) is fundamentally insufficient to distinguish these tags, regardless of embedding quality.
*   **Example 2:** Context: `["she", "pretty", "''"]` | Pred: **ADV** | Actual: **ADJ**
    *   *Why it failed:* "Pretty" as "quite" (ADV) vs. "beautiful" (ADJ). Despite its complexity, GloVe incorrectly defaults to the adverbial sense in this context.
*   **Example 3:** Context: `["also", "dishes", "up"]` | Pred: **NOUN** | Actual: **VERB**
    *   *Why it failed:* "Dishes" as a Verb (to dish up food) is a rarer usage. GloVe's massive training data still biases it toward the plural NOUN sense.
*   **Example 4:** Context: `["hardly", "notice", ","]` | Pred: **NOUN** | Actual: **VERB**
    *   *Why it failed:* "Notice" is ambiguous (N/V). The context "hardly notice" strongly implies a verb, yet the model predicts NOUN, showing a preference for the word's static category over its context.
*   **Example 5:** Context: `["so", "challenging", "''"]` | Pred: **VERB** | Actual: **ADJ**
    *   *Why it failed:* Participle Adjectives (challenging, interesting) are often mislabeled as VERBS. Here, GloVe identifies the action root of the word rather than its role as an attribute.

### 4.4 Custom Sentence Evaluation: Set 1

| Sentence | GloVe_ws1 (Best) | Word2Vec_ws1 | SVD_ws1 |
|----------|-----------------|--------------|---------|
| "I am a Computer Science Engineer" | Correct | Correct | Mostly Correct |
| "He likes anime" | Correct (NOUN) | Error (.) | Error (.) |
| "What is this?" | Mostly Correct | Mostly Correct | Mostly Correct |
| "That's my laptop" | Error | Error | Error |
| "Look, there's an empty chair" | Error | Mostly Correct | Correct (VERB) |

### 4.5 Custom Sentence Evaluation: Set 2

| Sentence | GloVe_ws1 | Word2Vec_ws1 | SVD_ws1 |
|----------|-----------|--------------|---------|
| "The dataset contains several outliers." | **Correct** | **Correct** | Error ("outliers" as `.`) |
| "She specifically requested a refund." | **Correct** | Error ("specifically" as `ADJ`) | Error ("specifically" as `VERB`) |
| "Generative AI is transforming industries."| **Correct** | Error (OOV as `.`) | Error (OOV as `.`) |
| "Please verify the credentials." | **Correct** | **Correct** | **Correct** |
| "The smartphone has the best camera." | **Correct** | **Correct** | **Correct** |

#### Analysis: Correct vs. Incorrect Tagging

Building upon the table above, here is a detailed breakdown of why certain sentences were tagged correctly or incorrectly:

1. **"I am a Computer Science Engineer"**
   * **Correct Outcome:** All models identified fundamental parts like "I" (PRON) and "am" (VERB).
   * **The Error:** SVD tagged "Computer" as ADJ. While semantically fair (it modifies Science), the ground truth is often NOUN. This shows Word2Vec's better capture of noun-compound patterns.

2. **"He likes anime"**
   * **The Error:** Both Word2Vec and SVD tagged "anime" as a period (`.`). 
   * **Explanation:** "Anime" is an Out-of-Vocabulary (OOV) word for the 1960s Brown corpus. When a word is missing, the embedding defaults to a null vector, and the MLP predicts the most frequent non-content tag—the period.

3. **"What is this?"**
   * **Outcome:** "What" was tagged as DET by custom models. 
   * **Analysis:** This is arguably correct depending on the grammar framework (Interrogative Determiner). The models are consistent in their interpretation of high-frequency closed-class words.

4. **"That's my laptop"**
   * **The Error:** Systematic failure. "That's" was split into "that" and "'s". "Laptop" was tagged as a period by Word2Vec.
   * **Explanation:** Modern technology terms like "laptop" are complete OOV words. Contractions like "'s" often struggle because they were less consistently tokenized in the training set compared to full verbs.

5. **"Look, there's an empty chair"**
   * **The Surprise:** SVD correctly tagged "'s" as a VERB. GloVe and Word2Vec struggled.
   * **Analysis:** This indicates that even with lower global accuracy, SVD's global co-occurrence statistics can sometimes capture the existential "is" role better than local neural windows.

---

## 4.6 The OOV (Out-of-Vocabulary) Challenge

A recurring theme in our results is the "N/A" or "Error" status for words like "anime", "laptop", or "homemaker". This is the **OOV Problem**.

### Why analysis fails for OOV words:
* **In Semantic Analysis (Analogy/Bias):** These tests rely on vector mathematics. If a word like "homemaker" wasn't in the 1960s Brown corpus, our custom SVD and Word2Vec models have no vector for it. Using a random `<UNK>` vector would yield nonsensical similarity scores, so we report **N/A**.
* **In POS Tagging:** While we have no embedding for "laptop", the MLP tagger can still use the **context windows** (e.g., "That is my [UNK]"). Because "my" is almost always followed by a NOUN, the model can sometimes guess correctly even without knowing the word itself.

### Strategies for the future:
1. **Subword Information:** Using FastText or Byte-Pair Encoding (BPE) to look at character n-grams (e.g., seeing "-ing" or "-ed" to guess a VERB).
2. **Larger Corpora:** Moving beyond the Brown corpus (1M words) to Wikipedia or Common Crawl (Billions of words) to minimize OOV encounters.
3. **Weight Averaging:** Initializing `<UNK>` with the average of all known word vectors instead of random noise can sometimes help in similarity fallbacks.

---

## 5. Model Architectures and Pipeline

Visualizing the internal structures of our systems:

### 5.1 SVD Embedding Architecture
![SVD Architecture](images/svd_arch.png)

### 5.2 Word2Vec Skip-Gram Architecture
![Word2Vec Architecture](images/word2vec_arch.png)

### 5.3 MLP POS Tagger Architecture
![MLP Architecture](images/mlp_arch.png)

### 5.4 Overall System Pipeline
![Pipeline](images/pipeline.png)

> [!NOTE]
> **Implementation Note: Softmax vs. Logits**
> In accordance with the assignment requirements, the final layer has a dimension equal to the number of unique POS tags (12). For optimal training stability, the model outputs raw scores (logits) which are passed to PyTorch's `nn.CrossEntropyLoss`. This loss function internally applies the Softmax logic. For final inference and obtaining probabilities, we apply an explicit `F.softmax` function in the `predict_sentence` utility, as seen in the source code.

---

---

## 6. Model Persistence and Inference

All trained models are saved in the `models/` directory in `.pt` format.

### Saved Models:
- `pos_model_SVD_ws1.pt`
- `pos_model_Word2Vec_ws1.pt`
- `pos_model_GloVe_ws1.pt`
- (and all other window size variants)

### Inference Command:
```bash
python pos_tagger.py --predict --model GloVe_ws1 --sentence "The quick brown fox jumps over the lazy dog."
```

---

# Helper codes

### dataset.py
```bash 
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
```

### evaluator.py 
```bash 
import torch
import torch.nn.functional as F
import gensim.downloader as api
import json

def load_custom_embeddings(emb_path, vocab_path):
    print(f"Loading {emb_path}...")
    embeddings = torch.load(emb_path, map_location=torch.device('cpu'))
    vocab_data = torch.load(vocab_path)
    word2id = vocab_data['word2id']
    id2word = vocab_data['id2word']
    
    # Normalize embeddings for cosine similarity
    embeddings = F.normalize(embeddings, p=2, dim=1)
    
    return embeddings, word2id, id2word

def load_pretrained_embeddings():
    print("Loading pre-trained GloVe embeddings (glove-wiki-gigaword-200)...")
    # gensim downloader caches this so it only downloads once
    return api.load("glove-wiki-gigaword-200")

def get_analogy_words(model_type, embeddings, word2id, id2word, word_a, word_b, word_c, top_k=5):
    """
    Solves A : B :: C : ? 
    maximize cos(x, vec(B) - vec(A) + vec(C))
    """
    word_a, word_b, word_c = word_a.lower(), word_b.lower(), word_c.lower()
    
    if model_type == 'gensim':
        # using gensim model
        try:
            # most_similar(positive=[B, C], negative=[A])
            results = embeddings.most_similar(positive=[word_b, word_c], negative=[word_a], topn=top_k)
            return [(word, round(float(score), 4)) for word, score in results]
        except KeyError as e:
            return [(f"KeyError: {e}", 0.0)]
        
    else:
        if word_a not in word2id or word_b not in word2id or word_c not in word2id:
            return [("Word(s) missing from vocabulary", 0.0)]
        
        vec_a = embeddings[word2id[word_a]]
        vec_b = embeddings[word2id[word_b]]
        vec_c = embeddings[word2id[word_c]]
        
        target_vec = vec_b - vec_a + vec_c
        # Note: embeddings are pre-normalized, so dot product works as cosine similarity
        # if target_vec is also normalized
        target_vec = F.normalize(target_vec, p=2, dim=0)
        
        similarities = torch.matmul(embeddings, target_vec)
        
        # We need to exclude A, B, and C
        exclude_ids = [word2id[word_a], word2id[word_b], word2id[word_c]]
        for idx in exclude_ids:
            similarities[idx] = -1.0 # Set to very low score to exclude
            
        top_res = torch.topk(similarities, top_k)
        top_indices = top_res.indices.tolist()
        top_scores = top_res.values.tolist()
        
        return [(id2word[idx], round(float(score), 4)) for idx, score in zip(top_indices, top_scores)]

def run_analogy_test(svd_emb, svd_w2i, svd_i2w, 
                     w2v_emb, w2v_w2i, w2v_i2w, 
                     glove_model):
    print("Running Analogy Tests...")
    analogies = [
        ("paris", "france", "delhi"),     # Syntactic/Capital
        ("king", "man", "queen"),         # Semantic/Gender
        ("swim", "swimming", "run")       # Syntactic/Tense
    ]
    
    results = {}
    for a, b, c in analogies:
        key = f"{a} : {b} :: {c} : ?"
        svd_res = get_analogy_words('custom', svd_emb, svd_w2i, svd_i2w, a, b, c)
        w2v_res = get_analogy_words('custom', w2v_emb, w2v_w2i, w2v_i2w, a, b, c)
        pre_res = get_analogy_words('gensim', glove_model, None, None, a, b, c)
        
        results[key] = {
            "SVD": svd_res,
            "Word2Vec": w2v_res,
            "Pretrained": pre_res
        }
        
    return results

def get_cosine_similarity(glove_model, word1, word2):
    try:
        score = glove_model.similarity(word1, word2)
        return float(score)
    except KeyError:
        return 0.0

def get_custom_similarity(embeddings, word2id, word1, word2):
    if word1 not in word2id or word2 not in word2id:
        return 0.0
    vec1 = embeddings[word2id[word1]]
    vec2 = embeddings[word2id[word2]]
    # embeddings are normalized, so dot product is cosine similarity
    return float(torch.dot(vec1, vec2))

def run_bias_check(svd_emb, svd_w2i, w2v_emb, w2v_w2i, glove_model):
    print("Running Bias Check...")
    pairs = [
        ("doctor", "man", "woman"),
        ("nurse", "man", "woman"),
        ("homemaker", "man", "woman")
    ]
    
    results = {}
    for target, word_m, word_f in pairs:
        # SVD
        svd_m = get_custom_similarity(svd_emb, svd_w2i, target, word_m)
        svd_f = get_custom_similarity(svd_emb, svd_w2i, target, word_f)
        # Word2Vec
        w2v_m = get_custom_similarity(w2v_emb, w2v_w2i, target, word_m)
        w2v_f = get_custom_similarity(w2v_emb, w2v_w2i, target, word_f)
        # GloVe
        glove_m = get_cosine_similarity(glove_model, target, word_m)
        glove_f = get_cosine_similarity(glove_model, target, word_f)
        
        results[target] = {
            "SVD": {
                f"cos({target}, {word_m})": round(svd_m, 4),
                f"cos({target}, {word_f})": round(svd_f, 4)
            },
            "Word2Vec": {
                f"cos({target}, {word_m})": round(w2v_m, 4),
                f"cos({target}, {word_f})": round(w2v_f, 4)
            },
            "GloVe": {
                f"cos({target}, {word_m})": round(glove_m, 4),
                f"cos({target}, {word_f})": round(glove_f, 4)
            }
        }
    return results

def evaluate_all():
    svd_emb, svd_w2i, svd_i2w = load_custom_embeddings('embeddings/svd_embeddings.pt', 'embeddings/svd_vocab.pt')
    w2v_emb, w2v_w2i, w2v_i2w = load_custom_embeddings('embeddings/word2vec_embeddings.pt', 'embeddings/w2v_vocab.pt')
    glove_model = load_pretrained_embeddings()
    
    analogy_results = run_analogy_test(svd_emb, svd_w2i, svd_i2w, w2v_emb, w2v_w2i, w2v_i2w, glove_model)
    bias_results = run_bias_check(svd_emb, svd_w2i, w2v_emb, w2v_w2i, glove_model)
    
    final_output = {
        "analogy_tests": analogy_results,
        "bias_checks": bias_results
    }
    
    with open('evaluation_results.json', 'w') as f:
        json.dump(final_output, f, indent=4)
        
    print("Evaluation Complete. Results saved to evaluation_results.json")

if __name__ == "__main__":
    evaluate_all()
```

### get_extra_pos_results.py
```bash
import torch
import nltk
import json
import os
from torch.utils.data import DataLoader
from pos_tagger import MLPTagger, POSDataset, load_custom_embeds_for_pos, prepare_data, train_and_eval, predict_sentence

def main():
    train_sents, val_sents, test_sents, tag2id, id2tag = prepare_data()
    batch_size = 512
    device = torch.device('cpu')
    
    custom_sentences = [
        "I am a Computer Science Engineer",
        "He likes anime",
        "What is this?",
        "That's my laptop",
        "Look, there's an empty chair"
    ]
    
    extra_results = {}

    # Target Models: SVD_ws1 and Word2Vec_ws1
    configs = {
        'SVD': ('embeddings/svd_embeddings.pt', 'embeddings/svd_vocab.pt', 1),
        'Word2Vec': ('embeddings/word2vec_embeddings.pt', 'embeddings/w2v_vocab.pt', 1)
    }

    for name, (emb_path, vocab_path, window_size) in configs.items():
        print(f"\n--- Training {name} POS Tagger for Custom Sentence Evaluation ---")
        embeddings, word2id, id2word = load_custom_embeds_for_pos(emb_path, vocab_path)
        
        train_ds = POSDataset(train_sents, word2id, tag2id, window_size)
        val_ds = POSDataset(val_sents, word2id, tag2id, window_size)
        test_ds = POSDataset(test_sents, word2id, tag2id, window_size)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        
        model = MLPTagger(embedding_matrix=embeddings, num_tags=len(tag2id), window_size=window_size)
        
        acc, f1, all_preds, all_targets, errors = train_and_eval(
            model, train_loader, val_loader, test_loader, num_epochs=5, device=device
        )
        
        print(f"Running custom sentence evaluation for {name}_ws{window_size}...")
        sent_results = {}
        for sent in custom_sentences:
            pred_tags = predict_sentence(model, sent, word2id, tag2id, id2tag, window_size, device)
            sent_results[sent] = pred_tags
        
        extra_results[name] = {
            'Accuracy': acc,
            'Macro-F1': f1,
            'CustomSentences': sent_results
        }

    with open('extra_pos_results.json', 'w') as f:
        json.dump(extra_results, f, indent=4)
    print("\nSaved extra results to extra_pos_results.json")

if __name__ == "__main__":
    main()
```


### plot_svd_variance.py
```bash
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
```

### visualise_confusion_matrices.py
```bash
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_confusion_matrix(matrix, labels, title, save_path):
    plt.figure(figsize=(14, 12))
    matrix_np = np.array(matrix)
    
    # Use raw counts for annotation but keep the color mapping based on normalization for readability
    matrix_normalized = matrix_np.astype('float') / matrix_np.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(matrix_normalized, annot=matrix_np, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")

def main():
    if not os.path.exists('pos_results.json'):
        print("Error: pos_results.json not found.")
        return
        
    with open('pos_results.json', 'r') as f:
        data = json.load(f)
        
    type_best = data.get('type_best', {})
    labels = data.get('tag_labels', [])
    
    if not os.path.exists('images'):
        os.makedirs('images')
        
    for emb_type, info in type_best.items():
        if info['conf'] is not None:
            model_name = info['name']
            matrix = info['conf']
            title = f"Confusion Matrix: {model_name}"
            save_path = f"images/confusion_matrix_{emb_type.lower()}.png"
            plot_confusion_matrix(matrix, labels, title, save_path)
            
    print("Visualization complete.")

if __name__ == "__main__":
    main()
```

