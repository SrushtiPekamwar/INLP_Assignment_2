import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import random
import json
import numpy as np
import os
import argparse

# Download required tagset if not available
try:
    nltk.data.find('taggers/universal_tagset')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('universal_tagset')
    nltk.download('punkt_tab')

# This class converts POS-tagged sentences into training examples of (window → tag)
class POSDataset(Dataset):
    # building the dataset
    # window size = 1 means 1 word to the left + current word + 1 word to the right
    # total words = 2 * window size + 1 
    def __init__(self, sentences, word2id, tag2id, window_size=1):
        self.window_size = window_size
        self.word2id = word2id  # words -> numbers
        self.tag2id = tag2id    # tags -> numbers
        self.data = []  # [(window_of_word_ids, target_tag_id)] eg. ([3, 0, 1], 0)
        
        # gets the id of pad and unk
        pad_id = self.word2id['<PAD>']  # sentence boundaries   
        unk_id = self.word2id['<UNK>']  # for unknown words
        
        for sentence in sentences:
            # Extract words and tags, handling unknown words
            words = [word.lower() for word, tag in sentence]
            word_ids = [self.word2id.get(w, unk_id) for w in words]
            tag_ids = [self.tag2id[tag] for word, tag in sentence]
            
            # Pad the sentence with window_size on both sides
            padded_word_ids = [pad_id]*window_size + word_ids + [pad_id]*window_size
            
            # Create windows
            for i in range(len(word_ids)):
                window = padded_word_ids[i : i + 2*window_size + 1]
                target = tag_ids[i]
                self.data.append((window, target))

    # returns number of examples         
    def __len__(self):
        return len(self.data)

    # returns one example  
    def __getitem__(self, idx):
        window, target = self.data[idx]
        return torch.tensor(window, dtype=torch.long), torch.tensor(target, dtype=torch.long)

# Predict the POS tag of a word given its context window, ie given the neighbouring words what is the tag of the center word
class MLPTagger(nn.Module):
    def __init__(self, embedding_matrix, num_tags, window_size=1, hidden_dim=128):
        # Model does this:
        # 1. Takes a window of words
        # 2. Converts each word into an embedding vector
        # 3. Concatenates (flattens) them into one long vector
        # 4. Feeds that into a Linear layer

        super(MLPTagger, self).__init__()
        vocab_size, embedding_dim = embedding_matrix.shape  # each word will be embedding_dim vector
        
        # Initialize embedding layer with weights = embedding_matrix
        # words ids -> words vectors
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True) # freeze=True means we don't update the weights during training
        
        # Calculate input dimension dynamically based on window size, flattening into a long vector
        input_dim = embedding_dim * (2 * window_size + 1)
        
        # hidden layer 1
        self.fc1 = nn.Linear(input_dim, hidden_dim) # h1 = W1x + b1
        self.relu1 = nn.ReLU()  # f(x) = max(0,x)
        # hidden layer 2
        self.fc2 = nn.Linear(hidden_dim, hidden_dim) # h2 = W2h1 + b2
        self.relu2 = nn.ReLU()  # f(x) = max(0,x)
        # hidden layer 3
        self.fc3 = nn.Linear(hidden_dim, hidden_dim) # h3 = W3h2 + b3
        self.relu3 = nn.ReLU()  # f(x) = max(0,x)
        # output layer
        self.fc4 = nn.Linear(hidden_dim, num_tags) # y = W3h2 + b3

        
    def forward(self, x):
        # x shape: [batch_size, 2*window_size + 1] and x is batch of words id windows, comes from dataloader which gets it from POS dataset
        # each row of x = one context window of word IDs
        embeds = self.embedding(x) # embedding layer, which converts word ids -> word embeddings (dense vectors)
        # embeds shape: [batch_size, 2*window_size + 1, embedding_dim]
        
        # Flatten embeddings for MLP
        # shape becomes: [batch_size, (2*window_size + 1) * embedding_dim]
        embeds = embeds.view(embeds.size(0), -1)
        
        out = self.fc1(embeds)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        out = self.relu3(out)
        out = self.fc4(out)
        return out

# Loading the dataset
# Splitting it into train/validation/test
# Creating mappings for POS tags
def prepare_data():
    print("Loading Brown Corpus tagged sentences...")
    tagged_sents = list(nltk.corpus.brown.tagged_sents(tagset='universal'))
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(tagged_sents)
    
    n = len(tagged_sents)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)
    
    train_sents = tagged_sents[:train_end]
    val_sents = tagged_sents[train_end:val_end]
    test_sents = tagged_sents[val_end:]
    
    # Build tag vocab from all data (targets are finite and known)
    unique_tags = set(tag for sent in tagged_sents for word, tag in sent)
    tag2id = {tag: i for i, tag in enumerate(sorted(list(unique_tags)))}
    id2tag = {i: tag for tag, i in tag2id.items()}
    
    print(f"Dataset split: Train={len(train_sents)}, Val={len(val_sents)}, Test={len(test_sents)}")
    return train_sents, val_sents, test_sents, tag2id, id2tag

def train_and_eval(model, train_loader, val_loader, test_loader, word2id, num_epochs=5, lr=0.001, device='cpu'):
    model = model.to(device)
    # nn.CrossEntropyLoss implicitly applies LogSoftmax to the inputs and calculates NLLLoss.
    # This is numerically more stable than applying Softmax manually during training.
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    best_model_state = None
    
    # Training Loop
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x)  # forward pass
            loss = criterion(outputs, y)    # compute loss
            loss.backward() # backpropagation
            optimizer.step()    # update weights
            
            total_loss += loss.item()
            
        # Validation Loop
        model.eval()
        val_loss = 0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                loss = criterion(outputs, y)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                val_preds.extend(predicted.cpu().numpy())
                val_targets.extend(y.cpu().numpy())
        
        val_acc = accuracy_score(val_targets, val_preds)
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {total_loss/len(train_loader):.4f}, "
              f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model state based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            import copy
            best_model_state = copy.deepcopy(model.state_dict())
            
    # Load the best model state for final evaluation on test set
    if best_model_state:
        print(f"Loading best model state (Val Acc: {best_val_acc:.4f}) for test evaluation.")
        model.load_state_dict(best_model_state)
        
    # Evaluation on Test Data
    model.eval()
    all_preds = []
    all_targets = []
    
    # Also save a few failed examples
    failed_examples = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            
            # Record failed examples that do not have <UNK>
            if len(failed_examples) < 20:
                for i in range(len(y)):
                    if predicted[i] != y[i]:
                        # Get context words to check for <UNK>
                        context_ids = x[i].cpu().tolist()
                        unk_id = word2id.get('<UNK>', -1)
                        
                        if unk_id not in context_ids and len(failed_examples) < 20:
                            failed_examples.append({
                                'context_ids': context_ids,
                                'predicted': predicted[i].item(),
                                'actual': y[i].item()
                            })
            
    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='macro')
    
    return acc, f1, all_preds, all_targets, failed_examples

def setup_vocab(model_type):
    # Depending on model_type, retrieve embeddings
    pass

def load_custom_embeds_for_pos(emb_path, vocab_path):
    print(f"Loading {emb_path}...")
    embeddings_tensor = torch.load(emb_path, map_location='cpu')
    vocab_data = torch.load(vocab_path, map_location='cpu')
    
    word2id = vocab_data['word2id']
    id2word = vocab_data['id2word']
    
    # Needs <PAD> and <UNK>
    vocab_size = len(word2id)
    word2id['<PAD>'] = vocab_size
    word2id['<UNK>'] = vocab_size + 1
    
    # Add dummy vectors for PAD (zeros) and UNK (random or zeros)
    embedding_dim = embeddings_tensor.shape[1]
    
    # Use zeros for PAD, random for UNK
    pad_vec = torch.zeros(1, embedding_dim)
    unk_vec = torch.randn(1, embedding_dim) * 0.1
    
    final_embeddings = torch.cat([embeddings_tensor, pad_vec, unk_vec], dim=0)
    
    # id2word mappings back (for debugging later)
    id2word[vocab_size] = '<PAD>'
    id2word[vocab_size + 1] = '<UNK>'
    
    return final_embeddings, word2id, id2word

def load_pretrained_glove_for_pos():
    import gensim.downloader as api
    print("Loading Glove...")
    glove = api.load("glove-wiki-gigaword-200")
    
    # Extract
    word2id = {}
    id2word = {}
    
    vocab_size = len(glove.key_to_index)
    embedding_dim = 200
    # allocate tensor
    final_embeddings = torch.zeros(vocab_size + 2, embedding_dim)
    
    for word, idx in glove.key_to_index.items():
        word2id[word] = idx
        id2word[idx] = word
        final_embeddings[idx] = torch.tensor(glove[word])
        
    # Append PAD and UNK
    word2id['<PAD>'] = vocab_size
    word2id['<UNK>'] = vocab_size + 1
    id2word[vocab_size] = '<PAD>'
    id2word[vocab_size + 1] = '<UNK>'
    
    final_embeddings[vocab_size] = torch.zeros(embedding_dim)
    final_embeddings[vocab_size + 1] = torch.randn(embedding_dim) * 0.1
    
    return final_embeddings, word2id, id2word


    
def predict_sentence(model, sentence, word2id, tag2id, id2tag, window_size=1, device='cpu'):
    model.eval()
    # Use proper tokenization to handle punctuation and contractions
    tokens = nltk.word_tokenize(sentence.lower())
    unk_id = word2id.get('<UNK>')
    pad_id = word2id.get('<PAD>')
    
    word_ids = [word2id.get(w, unk_id) for w in tokens]
    padded_word_ids = [pad_id]*window_size + word_ids + [pad_id]*window_size
    
    preds = []
    with torch.no_grad():
        for i in range(len(word_ids)):
            window = padded_word_ids[i : i + 2*window_size + 1]
            x = torch.tensor([window], dtype=torch.long).to(device)
            outputs = model(x)
            # Obtain probabilities using Softmax as per project requirements
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(probs, 1)
            preds.append(id2tag[predicted.item()])
            
    return list(zip(tokens, preds))

def main():
    parser = argparse.ArgumentParser(description="POS Tagger Training and Inference")
    parser.add_argument("--predict", action="store_true", help="Run inference on a custom sentence")
    parser.add_argument("--model", type=str, default="GloVe_ws1", help="Model variant to use (e.g., GloVe_ws1, Word2Vec_ws1, SVD_ws1)")
    parser.add_argument("--sentence", type=str, help="Sentence to tag")
    
    args = parser.parse_args()
    
    if args.predict:
        if not args.sentence:
            print("Error: Please provide a sentence using --sentence")
            return
            
        print(f"Loading model: {args.model}")
        # Parse model name
        parts = args.model.split('_ws')
        if len(parts) != 2:
            print(f"Error: Invalid model name format '{args.model}'. Expected variant_wsN (e.g., GloVe_ws1)")
            return
        
        base_name = parts[0]
        window_size = int(parts[1])
        
        # Setup paths and types
        configs = {
            'SVD': ('embeddings/svd_embeddings.pt', 'embeddings/svd_vocab.pt', 'custom'),
            'Word2Vec': ('embeddings/word2vec_embeddings.pt', 'embeddings/w2v_vocab.pt', 'custom'),
            'GloVe': (None, None, 'pretrained')
        }
        
        if base_name not in configs:
            print(f"Error: Unknown embedding variant '{base_name}'")
            return
            
        emb_path, vocab_path, emb_type = configs[base_name]
        
        # Universal Tagset tags (sorted as per prepare_data logic)
        unique_tags = ['.', 'ADJ', 'ADP', 'ADV', 'CONJ', 'DET', 'NOUN', 'NUM', 'PRON', 'PRT', 'VERB', 'X']
        tag2id = {tag: i for i, tag in enumerate(unique_tags)}
        id2tag = {i: tag for tag, i in tag2id.items()}
        
        # Load Embeddings/Vocab
        if emb_type == 'custom':
            embeddings, word2id, id2word = load_custom_embeds_for_pos(emb_path, vocab_path)
        else:
            embeddings, word2id, id2word = load_pretrained_glove_for_pos()
            
        # Initialize and Load Model
        model = MLPTagger(embedding_matrix=embeddings, num_tags=len(tag2id), window_size=window_size)
        model_path = f'models/pos_model_{args.model}.pt'
        
        if not os.path.exists(model_path):
            print(f"Error: Saved model file not found at {model_path}")
            return
            
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"Successfully loaded {model_path}")
        
        # Predict
        results = predict_sentence(model, args.sentence, word2id, tag2id, id2tag, window_size, device='cpu')
        print("\nPredictions:")
        for word, tag in results:
            print(f"  {word}: {tag}")
        return

    # Original training logic
    train_sents, val_sents, test_sents, tag2id, id2tag = prepare_data()
    batch_size = 512
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Store results to save
    results = {}
    
    # Dictionary of configs
    configs = {
        'SVD': ('embeddings/svd_embeddings.pt', 'embeddings/svd_vocab.pt', 'custom'),
        'Word2Vec': ('embeddings/word2vec_embeddings.pt', 'embeddings/w2v_vocab.pt', 'custom'),
        'GloVe': (None, None, 'pretrained')
    }
    
    best_acc = 0.0
    best_conf_matrix = None
    best_model_name = None
    
    # Track best for each type
    type_best = {
        'SVD': {'acc': 0, 'conf': None, 'name': None},
        'Word2Vec': {'acc': 0, 'conf': None, 'name': None},
        'GloVe': {'acc': 0, 'conf': None, 'name': None}
    }
    
    custom_sentences = [
        "I am a Computer Science Engineer",
        "He likes anime",
        "What is this?",
        "That's my laptop",
        "Look, there's an empty chair"
    ]
    custom_results = {}

    for window_size in [1, 2, 3]:
        for name, (emb_path, vocab_path, emb_type) in configs.items():
            model_name = f"{name}_ws{window_size}"
            print(f"\n--- Training POS Tagger with {model_name} Embeddings ---")
            if emb_type == 'custom':
                embeddings, word2id, id2word = load_custom_embeds_for_pos(emb_path, vocab_path)
            else:
                embeddings, word2id, id2word = load_pretrained_glove_for_pos()
                
            # Build DataLoaders
            print("Constructing DataLoaders...")
            train_ds = POSDataset(train_sents, word2id, tag2id, window_size)
            val_ds = POSDataset(val_sents, word2id, tag2id, window_size)
            test_ds = POSDataset(test_sents, word2id, tag2id, window_size)
            
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
            
            # Build Model
            model = MLPTagger(embedding_matrix=embeddings, num_tags=len(tag2id), window_size=window_size)
            
            # Train and Eval
            acc, f1, all_preds, all_targets, errors = train_and_eval(
                model, train_loader, val_loader, test_loader, word2id, num_epochs=5, device=device
            )
            
            # Run custom sentences if this is GloVe_ws1 (our best known)
            if model_name == "GloVe_ws1":
                print("\nRunning custom sentence evaluation for GloVe_ws1...")
                for sent in custom_sentences:
                    pred_tags = predict_sentence(model, sent, word2id, tag2id, id2tag, window_size, device)
                    custom_results[sent] = pred_tags

            print(f"{model_name} Results - Accuracy: {acc:.4f}, Macro-F1: {f1:.4f}")
            
            # Record Error Data
            error_texts = []
            for err in errors:
                context = [id2word.get(idx, '<UNK-IDX>') for idx in err['context_ids']]
                predicted_tag = id2tag[err['predicted']]
                actual_tag = id2tag[err['actual']]
                error_texts.append({
                    'context': context,
                    'predicted': predicted_tag,
                    'actual': actual_tag
                })
                
            results[model_name] = {
                'Accuracy': acc,
                'Macro-F1': f1,
                'Errors': error_texts
            }
            
            # Update best for this embedding type
            if acc > type_best[name]['acc']:
                type_best[name]['acc'] = acc
                type_best[name]['conf'] = confusion_matrix(all_targets, all_preds).tolist()
                type_best[name]['name'] = model_name
            
            # Save confusion matrix if globally best
            if acc > best_acc:
                best_acc = acc
                best_model_name = model_name
                best_conf_matrix = confusion_matrix(all_targets, all_preds)
            
            # Save the trained model
            os.makedirs('models', exist_ok=True)
            model_save_path = f'models/pos_model_{model_name}.pt'
            torch.save(model.state_dict(), model_save_path)
            print(f"Saved model to {model_save_path}")
            
    # Save the best confusion matrix and the results JSON
    print(f"\nBest Model: {best_model_name} with Acc={best_acc:.4f}")
    
    # Save results to a file
    out_data = {
        'pos_metrics': results,
        'best_model': best_model_name,
        'type_best': type_best,
        'confusion_matrix': best_conf_matrix.tolist(),
        'tag_labels': [id2tag[i] for i in range(len(tag2id))],
        'custom_sentence_results': custom_results
    }
    
    with open('pos_results.json', 'w') as f:
        json.dump(out_data, f, indent=4)
        
    print("Saved POS results to pos_results.json")

if __name__ == "__main__":
    main()
