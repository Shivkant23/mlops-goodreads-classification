# data.py
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast
from utils import GENRE_MAP, ReviewDataset

def load_and_prepare_data(file_path="mlops_books_dataset.csv", sample_per_genre=1600):
    """
    Loads, cleans, encodes labels, and extracts a strictly balanced dataset.
    """
    # 1. Load data
    df = pd.read_csv(file_path)
    
    # 2. Filter out missing elements
    df = df.dropna(subset=['review_text', 'genre'])
    
    # 3. Filter strictly by the chosen 5 target genres
    df = df[df['genre'].isin(GENRE_MAP.keys())]
    
    # 4. Map text labels to numeric IDs
    df['label'] = df['genre'].map(GENRE_MAP)
    
    # 5. Extract a perfectly balanced sample distribution
    balanced_df = df.groupby('genre').apply(
        lambda x: x.sample(n=sample_per_genre, random_state=42)
    ).reset_index(drop=True)
    
    # 6. Separate inputs and targets
    texts = balanced_df['review_text'].tolist()
    labels = balanced_df['label'].tolist()
    
    # 7. Execute a clean 80/20 train/test split
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.20, random_state=42, stratify=labels
    )
    
    return train_texts, test_texts, train_labels, test_labels

def tokenize_and_package(train_texts, test_texts, train_labels, test_labels, model_name='distilbert-base-uncased'):
    """
    Loads the HuggingFace tokenizer and constructs clean PyTorch dataset classes.
    """
    # Load tokenizer
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
    
    # Encode textual corpus
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)
    
    # Turn into PyTorch structural datasets
    train_dataset = ReviewDataset(train_encodings, train_labels)
    test_dataset = ReviewDataset(test_encodings, test_labels)
    
    return train_dataset, test_dataset, tokenizer

if __name__ == "__main__":
    print("Executing standalone data pipeline check...")
    tr_txt, te_txt, tr_lbl, te_lbl = load_and_prepare_data()
    train_ds, test_ds, tok = tokenize_and_package(tr_txt, te_txt, tr_lbl, te_lbl)
    print(f"Data setup successful! Training samples: {len(train_ds)}, Test samples: {len(test_ds)}")