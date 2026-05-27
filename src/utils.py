# utils.py
import torch
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# Shared genre categories mapped to index positions
GENRE_MAP = {
    'Fantasy': 0,
    'Science Fiction': 1,
    'Mystery, Thriller & Crime': 2,
    'Poetry': 3,
    'History': 4
}

# Inverse map to lookup string labels during inference/evaluation
REVERSE_GENRE_MAP = {v: k for k, v in GENRE_MAP.items()}

class ReviewDataset(torch.utils.data.Dataset):
    """
    Custom Dataset class built to cleanly handle PyTorch/HuggingFace inputs.
    """
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(eval_pred):
    """
    Computes global multi-class metrics for model evaluation.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    
    # Calculate macro precision, recall, and F1 score
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }