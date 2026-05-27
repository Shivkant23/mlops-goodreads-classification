# eval.py
import os
import numpy as np
import torch
import pandas as pd
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast, Trainer
from data import load_and_prepare_data, tokenize_and_package
from utils import compute_metrics, REVERSE_GENRE_MAP

def evaluate_model():
    """
    Loads your saved fine-tuned model checkpoint and runs a thorough evaluation.
    """
    model_path = "./fine_tuned_model"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model parameters not spotted at '{model_path}'. Run 'train.py' first!"
        )
        
    print("Loading text inputs and labels...")
    tr_txt, te_txt, tr_lbl, te_lbl = load_and_prepare_data()
    _, test_dataset, _ = tokenize_and_package(tr_txt, te_txt, tr_lbl, te_lbl)
    
    print("Loading local fine-tuned model weights and tokenizer...")
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
    
    # Send model execution layers directly onto CUDA if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # Re-verify tracking validation stats via a passive evaluator trainer setup
    from transformers import TrainingArguments
    eval_args = TrainingArguments(output_dir='./eval_results', per_device_eval_batch_size=64)
    
    evaluator = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )
    
    print("Running evaluation loop on test dataset...")
    metrics_output = evaluator.evaluate()
    print("\n----- Final Evaluation Results Summary -----")
    for key, value in metrics_output.items():
        print(f"{key}: {value}")
        
    # Generate predictions to look at specific classification breakdowns
    print("\nGenerating confusion metrics context tracking details...")
    predictions_output = evaluator.predict(test_dataset)
    logits = predictions_output.predictions
    predicted_labels = np.argmax(logits, axis=-1)
    
    # Build a simple summary showing the true vs predicted labels
    results_summary = []
    for true_lbl, pred_lbl in zip(te_lbl, predicted_labels):
        results_summary.append({
            "True Label String": REVERSE_GENRE_MAP[true_lbl],
            "Predicted Label String": REVERSE_GENRE_MAP[pred_lbl]
        })
    
    df_results = pd.DataFrame(results_summary)
    df_results.to_csv("evaluation_predictions_log.csv", index=False)
    print("Individual classification log saved locally to 'evaluation_predictions_log.csv'.")

if __name__ == "__main__":
    evaluate_model()