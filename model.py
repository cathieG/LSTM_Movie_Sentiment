"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

LSTM Model Architecture
This file defines the neural network model for sentiment analysis.

The model has these parts:
1. Embedding layer - converts word numbers to dense vectors
2. LSTM layer - processes the sequence of word vectors
3. Pooling layer - combines information from all time steps
4. Dropout layer - prevents overfitting
5. Output layer - produces the final prediction
"""

import torch
import torch.nn as nn
import config


class SentimentLSTM(nn.Module):
    """
    The sentiment analysis model using LSTM.
    
    This is a class that defines our neural network.
    It inherits from nn.Module which is PyTorch's base class for all models.
    """
    
    def __init__(self, vocabulary_size, use_pretrained_embeddings=False, embedding_matrix=None):
        """
        Initialize the model by creating all its layers.
        
        What this does:
        - Sets up the embedding layer
        - Sets up the LSTM layer
        - Sets up the pooling layer
        - Sets up the dropout layer
        - Sets up the final output layer
        
        Input:
        - vocabulary_size: how many unique words we have
        - use_pretrained_embeddings: whether to use GloVe embeddings
        - embedding_matrix: the pretrained embeddings (if using them)
        """
        # Call the parent class constructor
        super(SentimentLSTM, self).__init__()
        
        # Save the sequence length (we need it later)
        self.sequence_length = config.FIXED_SEQUENCE_LENGTH
        
        # Create the embedding layer
        if use_pretrained_embeddings and embedding_matrix is not None:
            # Use pretrained embeddings from GloVe
            print("Using pretrained embeddings")
            self.embedding = nn.Embedding.from_pretrained(
                embedding_matrix,
                freeze=False  # Allow the embeddings to be updated during training
            )
        else:
            # Create random embeddings that will be learned during training
            print("Using random embeddings (will be learned)")
            self.embedding = nn.Embedding(vocabulary_size, config.EMBEDDING_DIMENSION)
            
            # Initialize the random embeddings with small random values
            self.embedding.weight.data.uniform_(-0.1, 0.1)
        
        # Create the LSTM layer
        # Input size: embedding dimension
        # Hidden size: how much information the LSTM can remember
        # Number of layers: how many LSTM layers to stack
        # batch_first=True: our data has shape (batch, sequence, features)
        self.lstm = nn.LSTM(
            input_size=config.EMBEDDING_DIMENSION,
            hidden_size=config.HIDDEN_DIMENSION,
            num_layers=config.NUMBER_OF_LSTM_LAYERS,
            batch_first=True
        )
        
        # Create max pooling layer
        # This takes the maximum value across the sequence dimension
        self.max_pool = nn.MaxPool1d(kernel_size=self.sequence_length)
        
        # Create dropout layer
        # This randomly sets some values to zero during training
        # Helps prevent overfitting
        self.dropout = nn.Dropout(p=config.DROPOUT_RATE)
        
        # Create the final output layer
        # Takes hidden dimension and outputs a single number
        self.output_layer = nn.Linear(config.HIDDEN_DIMENSION, 1)
        
        # Create sigmoid activation
        # Converts any number to a value between 0 and 1
        self.sigmoid = nn.Sigmoid()
    
    
    def forward(self, input_sequences):
        """
        Forward pass: process input through the model to get predictions.
        
        What happens:
        1. Convert word numbers to embeddings
        2. Process embeddings through LSTM
        3. Pool the LSTM outputs
        4. Apply dropout
        5. Pass through output layer
        6. Apply sigmoid to get probability
        
        Input: input_sequences - numbers representing words
               Shape: (batch_size, sequence_length)
        Output: predictions - probability of positive sentiment
                Shape: (batch_size,)
        """
        # Step 1: Convert word numbers to embeddings
        # Input shape: (batch_size, sequence_length)
        # Output shape: (batch_size, sequence_length, embedding_dimension)
        embeddings = self.embedding(input_sequences)
        
        # Step 2: Process through LSTM
        # Input shape: (batch_size, sequence_length, embedding_dimension)
        # Output shape: (batch_size, sequence_length, hidden_dimension)
        lstm_output, _ = self.lstm(embeddings)
        
        # Step 3: Rearrange dimensions for pooling
        # We need to swap the sequence and hidden dimensions
        # Change from: (batch_size, sequence_length, hidden_dimension)
        # Change to: (batch_size, hidden_dimension, sequence_length)
        lstm_output = lstm_output.permute(0, 2, 1)
        
        # Step 4: Apply max pooling across the sequence
        # This takes the maximum value for each feature across all time steps
        # Input shape: (batch_size, hidden_dimension, sequence_length)
        # Output shape: (batch_size, hidden_dimension, 1)
        pooled = self.max_pool(lstm_output)
        
        # Step 5: Remove the extra dimension and flatten
        # Change from: (batch_size, hidden_dimension, 1)
        # Change to: (batch_size, hidden_dimension)
        pooled = pooled.squeeze(2)
        
        # Step 6: Apply dropout
        # Randomly sets some values to zero (only during training)
        dropped = self.dropout(pooled)
        
        # Step 7: Pass through final output layer
        # Input shape: (batch_size, hidden_dimension)
        # Output shape: (batch_size, 1)
        output = self.output_layer(dropped)
        
        # Step 8: Apply sigmoid activation
        # Converts the output to a probability between 0 and 1
        probability = self.sigmoid(output)
        
        # Step 9: Remove extra dimension
        # Change from: (batch_size, 1)
        # Change to: (batch_size,)
        probability = probability.squeeze(1)
        
        return probability


def create_model(vocabulary_size, use_pretrained_embeddings=False, embedding_matrix=None, device=None):
    """
    Create and initialize the model.
    
    What this does:
    - Creates a new SentimentLSTM model
    - Moves it to the specified device (CPU or GPU)
    - Returns the model ready for training
    
    Input:
    - vocabulary_size: number of unique words
    - use_pretrained_embeddings: whether to use GloVe
    - embedding_matrix: the GloVe embeddings (if using them)
    - device: where to run the model (CPU or GPU)
    
    Output: initialized model
    """
    print("\nCreating model...")
    
    # Create the model
    model = SentimentLSTM(
        vocabulary_size=vocabulary_size,
        use_pretrained_embeddings=use_pretrained_embeddings,
        embedding_matrix=embedding_matrix
    )
    
    # Move model to the specified device (GPU or CPU)
    if device is not None:
        model = model.to(device)
        print(f"Model moved to {device}")
    
    # Count the total number of parameters in the model
    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    
    return model
