"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

Model Testing

This script tests the trained model on the test dataset.

What it does:
1. Loads the trained model
2. Loads the test data
3. Makes predictions
4. Calculates accuracy and other metrics
5. Shows confusion matrix
6. Saves results to a file

Run this script: python test.py
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas
import json
import numpy
import config
import model


class ReviewDataset(Dataset):
    """
    Dataset class for loading movie reviews.
    
    Same as in train.py - loads processed review data.
    """
    
    def __init__(self, filename):
        """Initialize the dataset."""
        print(f"Loading dataset from {filename}...")
        self.data = pandas.read_csv(filename, converters={config.INPUT_COLUMN: eval})
        print(f"Loaded {len(self.data)} reviews")
    
    def __len__(self):
        """Return number of reviews."""
        return len(self.data)
    
    def __getitem__(self, index):
        """Get a single review and label."""
        input_sequence = self.data[config.INPUT_COLUMN].iloc[index]
        label = self.data[config.LABEL_COLUMN].iloc[index]
        
        input_tensor = torch.tensor(input_sequence, dtype=torch.long)
        label_tensor = torch.tensor(label, dtype=torch.float)
        
        return input_tensor, label_tensor


def get_device():
    """
    Determine whether to use GPU or CPU.
    """
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU (GPU not available)")
    
    return device


def load_vocabulary():
    """Load vocabulary from file."""
    with open(config.VOCABULARY_FILE, 'r', encoding='utf-8') as file:
        vocabulary = json.load(file)
    return vocabulary


def load_trained_model(device_obj):
    """
    Load the trained model from checkpoint file.
    
    What this does:
    - Loads the checkpoint
    - Reads the embedding dimension used during training
    - Creates a new model with the SAME architecture
    - Loads the saved weights into it
    - Returns the model ready for testing
    
    Input: device_obj - GPU or CPU
    Output: loaded model
    """
    print(f"\nLoading trained model from {config.MODEL_CHECKPOINT_FILE}...")
    
    # Load the saved checkpoint first to get embedding dimension
    checkpoint = torch.load(config.MODEL_CHECKPOINT_FILE, map_location=device_obj, weights_only=False)
    
    # Get embedding dimension from checkpoint (default to 50 if not saved)
    if 'embedding_dim' in checkpoint:
        embedding_dim = checkpoint['embedding_dim']
        print(f"Model uses {embedding_dim}-dimensional embeddings")
    else:
        embedding_dim = config.EMBEDDING_DIMENSION
        print(f"Using default embedding dimension: {embedding_dim}")
    
    # Temporarily update config to match saved model
    original_embedding_dim = config.EMBEDDING_DIMENSION
    config.EMBEDDING_DIMENSION = embedding_dim
    
    # Load vocabulary to get vocabulary size
    vocabulary = load_vocabulary()
    vocabulary_size = len(vocabulary)
    
    # Create model with same architecture as saved model
    sentiment_model = model.create_model(
        vocabulary_size=vocabulary_size,
        use_pretrained_embeddings=False,
        embedding_matrix=None,
        device=device_obj
    )
    
    # Load the model weights
    sentiment_model.load_state_dict(checkpoint['model_state'])
    
    # Restore original config
    config.EMBEDDING_DIMENSION = original_embedding_dim
    
    # Get training info
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    
    print(f"Loaded model from epoch {epoch} (loss: {loss:.{config.LOSS_DECIMAL_PLACES}f})")
    
    return sentiment_model


def calculate_confusion_matrix(true_labels, predicted_labels):
    """
    Calculate confusion matrix.
    
    What this does:
    - Compares true labels with predicted labels
    - Counts:
      * True Positives (TP): correctly predicted positive
      * True Negatives (TN): correctly predicted negative
      * False Positives (FP): incorrectly predicted positive
      * False Negatives (FN): incorrectly predicted negative
    
    Input:
    - true_labels: actual labels
    - predicted_labels: model predictions
    
    Output: dictionary with counts
    """
    true_positives = 0
    true_negatives = 0
    false_positives = 0
    false_negatives = 0
    
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        if true_label == config.POSITIVE_LABEL and predicted_label == config.POSITIVE_LABEL:
            true_positives += 1
        elif true_label == config.NEGATIVE_LABEL and predicted_label == config.NEGATIVE_LABEL:
            true_negatives += 1
        elif true_label == config.NEGATIVE_LABEL and predicted_label == config.POSITIVE_LABEL:
            false_positives += 1
        elif true_label == config.POSITIVE_LABEL and predicted_label == config.NEGATIVE_LABEL:
            false_negatives += 1
    
    return {
        'true_positives': true_positives,
        'true_negatives': true_negatives,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }


def calculate_metrics(confusion_matrix_dict):
    """
    Calculate performance metrics from confusion matrix.
    
    What this does:
    - Calculates accuracy (overall correctness)
    - Calculates precision (positive prediction correctness)
    - Calculates recall (positive detection rate)
    - Calculates F1 score (balance of precision and recall)
    
    Input: confusion_matrix_dict - counts from confusion matrix
    Output: dictionary with metrics
    """
    tp = confusion_matrix_dict['true_positives']
    tn = confusion_matrix_dict['true_negatives']
    fp = confusion_matrix_dict['false_positives']
    fn = confusion_matrix_dict['false_negatives']
    
    # Accuracy: (correct predictions) / (total predictions)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    # Precision: (true positives) / (all positive predictions)
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
    else:
        precision = 0
    
    # Recall: (true positives) / (all actual positives)
    if (tp + fn) > 0:
        recall = tp / (tp + fn)
    else:
        recall = 0
    
    # F1 Score: harmonic mean of precision and recall
    if (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score
    }


def test_model(model_obj, data_loader, device_obj):
    """
    Test the model on the test dataset.
    
    What this does:
    - Goes through all test data
    - Makes predictions
    - Compares with true labels
    - Calculates metrics
    
    Input:
    - model_obj: trained model
    - data_loader: test data loader
    - device_obj: GPU or CPU
    
    Output: tuple of (all_predictions, all_labels)
    """
    # Put model in evaluation mode (disables dropout)
    model_obj.eval()
    
    all_predictions = []
    all_labels = []
    
    print("\nMaking predictions on test data...")
    
    # Disable gradient calculation (not needed for testing)
    with torch.no_grad():
        for batch_index, (input_batch, label_batch) in enumerate(data_loader):
            # Move data to device
            input_batch = input_batch.to(device_obj)
            label_batch = label_batch.to(device_obj)
            
            # Make predictions (probabilities between 0 and 1)
            predictions = model_obj(input_batch)
            
            # Round to 0 or 1
            predicted_labels = torch.round(predictions)
            
            # Move back to CPU and convert to lists
            predicted_labels = predicted_labels.cpu().numpy().tolist()
            true_labels = label_batch.cpu().numpy().tolist()
            
            # Collect all predictions and labels
            all_predictions.extend(predicted_labels)
            all_labels.extend(true_labels)
            
            # Print progress
            if batch_index % config.PRINT_FREQUENCY == 0:
                print(f"  Processed batch {batch_index}...")
    
    print(f"Completed predictions on {len(all_predictions)} reviews")
    
    return all_predictions, all_labels


def print_results(confusion_matrix_dict, metrics_dict):
    """
    Print test results in a nice format.
    
    Input:
    - confusion_matrix_dict: confusion matrix counts
    - metrics_dict: calculated metrics
    """
    print("TEST RESULTS")
    
    # Print accuracy
    accuracy_percent = metrics_dict['accuracy'] * 100
    print(f"\nAccuracy: {accuracy_percent:.{config.ACCURACY_DECIMAL_PLACES}f}%")
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    print()
    print(f"                    Predicted")
    print(f"                Negative  Positive")
    print(f"Actual Negative    {confusion_matrix_dict['true_negatives']:5d}    {confusion_matrix_dict['false_positives']:5d}")
    print(f"       Positive    {confusion_matrix_dict['false_negatives']:5d}    {confusion_matrix_dict['true_positives']:5d}")
    
    # Print detailed metrics
    print("\nDetailed Metrics:")
    print()
    print(f"Precision: {metrics_dict['precision']:.4f}")
    print(f"Recall:    {metrics_dict['recall']:.4f}")
    print(f"F1 Score:  {metrics_dict['f1_score']:.4f}")

def save_results(confusion_matrix_dict, metrics_dict):
    """
    Save test results to a file.
    
    Input:
    - confusion_matrix_dict: confusion matrix counts
    - metrics_dict: calculated metrics
    """
    print(f"\nSaving results to {config.RESULTS_FILE}...")
    
    with open(config.RESULTS_FILE, 'w', encoding='utf-8') as file:
        file.write("\n")
        file.write("SENTIMENT ANALYSIS TEST RESULTS\n")
        file.write("\n")
        
        # Write accuracy
        accuracy_percent = metrics_dict['accuracy'] * 100
        file.write(f"Accuracy: {accuracy_percent:.{config.ACCURACY_DECIMAL_PLACES}f}%\n\n")
        
        # Write confusion matrix
        file.write("Confusion Matrix:\n")
        file.write("\n")
        file.write(f"                    Predicted\n")
        file.write(f"                Negative  Positive\n")
        file.write(f"Actual Negative    {confusion_matrix_dict['true_negatives']:5d}    {confusion_matrix_dict['false_positives']:5d}\n")
        file.write(f"       Positive    {confusion_matrix_dict['false_negatives']:5d}    {confusion_matrix_dict['true_positives']:5d}\n\n")
        
        # Write metrics
        file.write("Detailed Metrics:\n")
        file.write("\n")
        file.write(f"Precision: {metrics_dict['precision']:.4f}\n")
        file.write(f"Recall:    {metrics_dict['recall']:.4f}\n")
        file.write(f"F1 Score:  {metrics_dict['f1_score']:.4f}\n")
    
    print("Results saved!")


def run_testing():
    """
    Main testing function.
    
    What this does:
    1. Set up device
    2. Load trained model
    3. Load test data
    4. Make predictions
    5. Calculate metrics
    6. Display and save results
    """
    print("MODEL TESTING")
    print()
    
    # Step 1: Set up device
    device = get_device()
    print()
    
    # Step 2: Load trained model
    sentiment_model = load_trained_model(device)
    print()
    
    # Step 3: Load test data
    test_dataset = ReviewDataset(config.PROCESSED_TEST_DATA_FILE)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    print()
    
    # Step 4: Make predictions
    predictions, true_labels = test_model(sentiment_model, test_loader, device)
    
    # Step 5: Calculate confusion matrix
    confusion_matrix = calculate_confusion_matrix(true_labels, predictions)
    
    # Step 6: Calculate metrics
    metrics = calculate_metrics(confusion_matrix)
    
    # Step 7: Display results
    print_results(confusion_matrix, metrics)
    
    # Step 8: Save results
    save_results(confusion_matrix, metrics)
    
    print("TESTING COMPLETE!")


def main():
    """Main function."""
    run_testing()


if __name__ == "__main__":
    main()
