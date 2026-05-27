# train.py
import os
import torch
from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments
from data import load_and_prepare_data, tokenize_and_package
from utils import compute_metrics, GENRE_MAP

def run_training_pipeline():
    """
    Assembles data, loads model architecture, and handles the training pipeline execution.
    """
    print("Step 1: Extracting text dataset tracks...")
    tr_txt, te_txt, tr_lbl, te_lbl = load_and_prepare_data()
    train_dataset, test_dataset, tokenizer = tokenize_and_package(tr_txt, te_txt, tr_lbl, te_lbl)
    
    print("Step 2: Loading model sequence configuration...")
    # Initialize architecture with correct categorical output targets
    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased', 
        num_labels=len(GENRE_MAP)
    )
    
    # Send model execution layers directly onto CUDA if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"Model successfully anchored onto device structure: {device}")
    
    print("Step 3: Staging hyperparameter configurations...")
    training_args = TrainingArguments(
        output_dir='./results',          # Directory to save model checkpoints
        num_train_epochs=3,              # Total number of training epochs
        per_device_train_batch_size=16,  # Batch size per device during training
        per_device_eval_batch_size=64,   # Batch size for evaluation
        warmup_steps=500,                # Number of warmup steps for learning rate scheduler
        weight_decay=0.01,               # Strength of weight decay
        logging_dir='./logs',            # Directory for storing logs
        logging_steps=100,
        evaluation_strategy="epoch",     # Evaluate at the end of each epoch
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy"
    )
    
    print("Step 4: Initializing HuggingFace Trainer configuration instance...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )
    
    print("Step 5: Beginning model fine-tuning process...")
    trainer.train()
    
    print("Step 6: Saving final trained model state assets locally...")
    model.save_pretrained("./fine_tuned_model")
    tokenizer.save_pretrained("./fine_tuned_model")
    print("Model saved to './fine_tuned_model' directory successfully!")
    
    return trainer, test_dataset

if __name__ == "__main__":
    run_training_pipeline()