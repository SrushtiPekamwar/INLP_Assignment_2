# POS Tagging with Custom Word Embeddings (SVD, Word2Vec, GloVe)

This project implements Part-of-Speech (POS) tagging using an MLP architecture trained on various word embedding spaces. It includes custom implementations of SVD-based embeddings and neural Word2Vec (Skip-Gram) embeddings, as well as integration with pre-trained GloVe vectors.

---

## Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:
```bash
pip install torch numpy scipy scikit-learn nltk tqdm matplotlib seaborn
```

### 2. Dataset Setup
The project uses the NLTK Brown corpus. You can download the necessary data using:
```python
import nltk
nltk.download('brown')
nltk.download('universal_tagset')
```

---

## Pipeline Execution

Run the scripts in the following order to reproduce the results:

### Step 1: Generate Word Embeddings
Generate the custom SVD and Word2Vec embeddings:
```bash
python svd_embeddings.py   # Generates embeddings/svd_embeddings.pt
python word2vec.py         # Generates embeddings/word2vec_embeddings.pt
```

### Step 2: Training and Evaluation
Train the MLP POS Tagger across all embedding types and window sizes:
```bash
python pos_tagger.py       # Trains all variants and saves models to models/
```
*Note: This script also generates `pos_results.json` containing accuracy and F1 metrics.*

### Step 3: Analysis and Visualizations
Generate additional analysis for reports:
```bash
python get_extra_pos_results.py      # Custom sentence error analysis
python plot_svd_variance.py          # Generates SVD variance plots
python visualize_confusion_matrices.py # Generates confusion matrix heatmaps
```

### Step 4: Generate Reports
```bash
python report.py                     # Generates report.txt and report.tex
```
Review `report.md` for a comprehensive overview of images, architectures, and analysis.

---

## Model Inference (CLI)

You can perform POS tagging on any custom sentence using the saved models:

**Usage:**
```bash
python pos_tagger.py --predict --model [MODEL_NAME] --sentence "[YOUR_SENTENCE]"
```

**Examples:**
```bash
# Using GloVe (Window Size 1)
python pos_tagger.py --predict --model GloVe_ws1 --sentence "I am a Computer Science Engineer."

# Using Word2Vec (Window Size 2)
python pos_tagger.py --predict --model Word2Vec_ws2 --sentence "AI is the future of technology."
```

---

## Project Structure

- `models/`: Contains 9 saved `.pt` model files for various window sizes.
- `images/`: High-resolution PNG/SVG architectural diagrams and confusion matrices.
- `execution_outputs/`: Console logs from script executions.
- `embeddings/`: Stored `.pt` files for custom trained vectors.
- `report.md`: The primary visual report with embedded architectures and analysis.

---

## Summary of Results

| Embedding | Top Accuracy (%) | Key Finding |
| :--- | :--- | :--- |
| **GloVe** | 97.00% | Superior due to massive pre-training scale. |
| **Word2Vec** | 92.57% | Effective at capturing local context for tagging. |
| **SVD** | 88.77% | Strong at global semantic relationships (e.g. analogies). |
