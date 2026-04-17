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
    Solves A : B :: C : ? x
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
