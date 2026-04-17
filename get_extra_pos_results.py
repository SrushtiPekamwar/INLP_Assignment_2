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
