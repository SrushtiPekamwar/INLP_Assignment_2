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
