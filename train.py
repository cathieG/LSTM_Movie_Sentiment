"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

Model Training Script
This script trains the sentiment analysis model.

What it does:
1. Loads the processed training data
2. Creates the LSTM model
3. Trains the model on the data
4. Saves the trained model

Run this script: python train.py [--glove-dim DIM]
Optional: --glove-dim 50/100/200/300 to use GloVe embeddings
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas
import json
import argparse
import config
import model
import glove_loader


class ReviewDataset(Dataset):
    """
    Dataset class for loading movie reviews.
    
    This is a PyTorch Dataset that knows how to load our processed data.
    PyTorch uses this to efficiently load data in batches during training.
    """
    
    def __init__(self, filename):
        """
        Initialize the dataset.
        
        What this does:
        - Loads the CSV file
        - Prepares it for iteration
        
        Input: filename - path to processed CSV file
        """
        print(f"Loading dataset from {filename}...")
        
        # Load the CSV file
        # The input_x column contains string representations of lists
        # We use ast.literal_eval to convert them back to actual lists
        self.data = pandas.read_csv(filename, converters={config.INPUT_COLUMN: eval})
        
        print(f"Loaded {len(self.data)} reviews")
    
    def __len__(self):
        """
        Return the number of reviews in the dataset.
        
        This is called when you do: len(dataset)
        """
        return len(self.data)
    
    def __getitem__(self, index):
        """
        Get a single review and its label.
        
        This is called when you access the dataset like: dataset[0]
        
        Input: index - which review to get
        Output: tuple of (input_sequence, label)
        """
        # Get the input sequence (list of word numbers)
        input_sequence = self.data[config.INPUT_COLUMN].iloc[index]
        
        # Get the label (0 or 1)
        label = self.data[config.LABEL_COLUMN].iloc[index]
        
        # Convert to PyTorch tensors
        input_tensor = torch.tensor(input_sequence, dtype=torch.long)
        label_tensor = torch.tensor(label, dtype=torch.float)
        
        return input_tensor, label_tensor


def get_device():
    """
    Determine whether to use GPU or CPU.
    
    What this does:
    - Checks if a NVIDIA GPU is available
    - If yes, uses GPU (much faster)
    - If no, uses CPU
    
    Output: device object (either 'cuda:0' or 'cpu')
    """
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU (GPU not available)")
    
    return device


def load_vocabulary():
    """
    Load the vocabulary from file.
    
    Output: dictionary mapping words to numbers
    """
    with open(config.VOCABULARY_FILE, 'r', encoding='utf-8') as file:
        vocabulary = json.load(file)
    return vocabulary


def train_one_epoch(model_obj, data_loader, loss_function, optimizer_obj, device_obj, epoch_number):
    """
    Train the model for one complete pass through the data.
    
    What this does:
    - Goes through all training batches
    - For each batch:
      1. Make predictions
      2. Calculate loss (error)
      3. Update model weights to reduce error
    
    Input:
    - model_obj: the neural network
    - data_loader: provides batches of data
    - loss_function: measures how wrong predictions are
    - optimizer_obj: updates the model weights
    - device_obj: GPU or CPU
    - epoch_number: which epoch this is
    
    Output: average loss for this epoch
    """
    # Put model in training mode
    model_obj.train()
    
    total_loss = 0
    batch_count = 0
    
    # Go through each batch of data
    for batch_index, (input_batch, label_batch) in enumerate(data_loader):
        # Move data to device (GPU or CPU)
        input_batch = input_batch.to(device_obj)
        label_batch = label_batch.to(device_obj)
        
        # Step 1: Make predictions
        predictions = model_obj(input_batch)
        
        # Step 2: Calculate loss (how wrong the predictions are)
        loss = loss_function(predictions, label_batch)
        
        # Step 3: Clear previous gradients
        optimizer_obj.zero_grad()
        
        # Step 4: Calculate gradients (how to adjust weights)
        loss.backward()
        
        # Step 5: Clip gradients to prevent exploding gradients
        nn.utils.clip_grad_norm_(model_obj.parameters(), config.GRADIENT_CLIP_VALUE)
        
        # Step 6: Update model weights
        optimizer_obj.step()
        
        # Track the loss
        total_loss += loss.item()
        batch_count += 1
        
        # Print progress periodically
        if batch_index % config.PRINT_FREQUENCY == 0:
            print(f"  Epoch {epoch_number}, Batch {batch_index}, Loss: {loss.item():.{config.LOSS_DECIMAL_PLACES}f}")
    
    # Calculate average loss for this epoch
    average_loss = total_loss / batch_count
    
    return average_loss


def save_checkpoint(model_obj, optimizer_obj, epoch_number, loss_value, embedding_dim):
    """
    Save the model to a file.
    
    What this does:
    - Saves the model weights
    - Saves the optimizer state
    - Saves training progress information
    - Saves embedding dimension (important for loading!)
    
    Input:
    - model_obj: the trained model
    - optimizer_obj: the optimizer
    - epoch_number: current epoch
    - loss_value: current loss
    - embedding_dim: size of embeddings used
    """
    checkpoint_data = {
        'epoch': epoch_number,
        'model_state': model_obj.state_dict(),
        'optimizer_state': optimizer_obj.state_dict(),
        'loss': loss_value,
        'embedding_dim': embedding_dim  # Save this!
    }
    
    torch.save(checkpoint_data, config.MODEL_CHECKPOINT_FILE)
    print(f"  Saved checkpoint to {config.MODEL_CHECKPOINT_FILE}")


def train_model(use_glove=False, glove_dimension=None):
    """
    Main training function.
    
    What this does:
    1. Set up the device (GPU/CPU)
    2. Load the training data
    3. Create the model
    4. Set up optimizer and loss function
    5. Train for multiple epochs
    6. Save the trained model
    
    Input:
    - use_glove: whether to use pretrained embeddings
    - glove_dimension: size of GloVe embeddings (if using them)
    """
    print("MODEL TRAINING")
    print()
    
    # Step 1: Set up device
    device = get_device()
    print()
    
    # Step 2: Load vocabulary
    vocabulary = load_vocabulary()
    vocabulary_size = len(vocabulary)
    print(f"Vocabulary size: {vocabulary_size}")
    print()
    
    # Step 3: Load training data
    training_dataset = ReviewDataset(config.PROCESSED_TRAINING_DATA_FILE)
    training_loader = DataLoader(
        training_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    print()
    
    # Step 4: Load GloVe embeddings if requested
    embedding_matrix = None
    if use_glove:
        # Determine which GloVe file to use
        glove_files = {
            50: config.GLOVE_50D_FILE,
            100: config.GLOVE_100D_FILE,
            200: config.GLOVE_200D_FILE,
            300: config.GLOVE_300D_FILE
        }
        glove_file = glove_files[glove_dimension]
        
        # Update embedding dimension in config
        config.EMBEDDING_DIMENSION = glove_dimension
        
        # Load embeddings
        embedding_matrix = glove_loader.load_glove_embeddings(
            glove_filename=glove_file,
            vocabulary_filename=config.VOCABULARY_FILE,
            embedding_dimension=glove_dimension
        )
        print()
    
    # Step 5: Create model
    sentiment_model = model.create_model(
        vocabulary_size=vocabulary_size,
        use_pretrained_embeddings=use_glove,
        embedding_matrix=embedding_matrix,
        device=device
    )
    print()
    
    # Step 6: Set up loss function
    # Binary Cross Entropy Loss is used for binary classification
    loss_function = nn.BCELoss()
    print("Loss function: Binary Cross Entropy")
    
    # Step 7: Set up optimizer
    # Adam is an adaptive learning rate optimizer
    optimizer = optim.Adam(sentiment_model.parameters(), lr=config.LEARNING_RATE)
    print(f"Optimizer: Adam (learning rate = {config.LEARNING_RATE})")
    print()
    
    # Step 8: Training loop
    print("STARTING TRAINING")
    
    for epoch in range(config.NUMBER_OF_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{config.NUMBER_OF_EPOCHS}")
        
        # Train for one epoch
        average_loss = train_one_epoch(
            model_obj=sentiment_model,
            data_loader=training_loader,
            loss_function=loss_function,
            optimizer_obj=optimizer,
            device_obj=device,
            epoch_number=epoch + 1
        )
        
        print(f"  Average loss: {average_loss:.{config.LOSS_DECIMAL_PLACES}f}")
        
        # Save checkpoint after each epoch
        save_checkpoint(sentiment_model, optimizer, epoch + 1, average_loss, config.EMBEDDING_DIMENSION)
    
    print("TRAINING COMPLETE!")
    print(f"\nModel saved to: {config.MODEL_CHECKPOINT_FILE}")
    print(f"\nYou can now run: python test.py")


def main():
    """
    Main function - parses command line arguments and starts training.
    """
    # Set up command line argument parser
    parser = argparse.ArgumentParser(description='Train sentiment analysis model')
    parser.add_argument(
        '--glove-dim',
        type=int,
        choices=[50, 100, 200, 300],
        help='Use GloVe embeddings with specified dimension'
    )
    
    args = parser.parse_args()
    
    # Check if using GloVe
    use_glove = args.glove_dim is not None
    
    # Start training
    train_model(use_glove=use_glove, glove_dimension=args.glove_dim)


if __name__ == "__main__":
    main()
