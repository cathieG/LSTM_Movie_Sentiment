"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

GloVe Embedding Loader
This file loads pretrained word embeddings from GloVe files.

GloVe (Global Vectors) are word embeddings trained on billions of words.
Using pretrained embeddings gives our model a head start because the
embeddings already understand word meanings and relationships.
"""

import torch
import numpy
import json
import config


def load_vocabulary(filename):
    """
    Load the vocabulary from a JSON file.
    
    What this does:
    - Reads the vocabulary file
    - Returns the word-to-number mapping
    
    Input: filename - path to vocabulary JSON file
    Output: dictionary mapping words to numbers
    """
    print(f"Loading vocabulary from {filename}...")
    
    with open(filename, 'r', encoding='utf-8') as file:
        vocabulary = json.load(file)
    
    print(f"Loaded vocabulary with {len(vocabulary)} words")
    
    return vocabulary


def read_glove_file(glove_filename):
    """
    Read a GloVe file and create a word-to-embedding dictionary.
    
    What this does:
    - Opens the GloVe text file
    - Reads each line (one line per word)
    - Each line has: word followed by numbers (the embedding)
    - Creates a dictionary where keys are words and values are embeddings
    
    Example line in GloVe file:
    the 0.418 0.24968 -0.41242 0.1217 ...
    
    Input: glove_filename - path to GloVe text file
    Output: dictionary mapping words to their embeddings (arrays of numbers)
    """
    print(f"\nReading GloVe embeddings from {glove_filename}...")
    print("This may take a minute...")
    
    word_to_embedding = {}
    
    # Open the file with UTF-8 encoding (important for special characters)
    with open(glove_filename, 'r', encoding='utf-8') as file:
        for line_number, line in enumerate(file):
            # Split the line into parts
            parts = line.split()
            
            # First part is the word
            word = parts[0]
            
            # Rest of the parts are the embedding numbers
            embedding_numbers = parts[1:]
            
            # Convert the numbers from strings to floats
            embedding = numpy.array(embedding_numbers, dtype='float32')
            
            # Store in dictionary
            word_to_embedding[word] = embedding
            
            # Print progress every 100,000 words
            if (line_number + 1) % 100000 == 0:
                print(f"  Loaded {line_number + 1:,} words...")
    
    print(f"Finished loading {len(word_to_embedding):,} GloVe embeddings")
    
    return word_to_embedding


def create_embedding_matrix(vocabulary, glove_embeddings, embedding_dimension):
    """
    Create an embedding matrix for our vocabulary using GloVe embeddings.
    
    What this does:
    - Creates a matrix (table) of embeddings
    - Each row corresponds to a word in our vocabulary
    - If a word exists in GloVe, use that embedding
    - If a word doesn't exist in GloVe, leave it as zeros
    
    Input:
    - vocabulary: our word-to-number mapping
    - glove_embeddings: GloVe word-to-embedding mapping
    - embedding_dimension: size of each embedding vector
    
    Output: matrix of shape (vocabulary_size, embedding_dimension)
    """
    print(f"\nCreating embedding matrix...")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Embedding dimension: {embedding_dimension}")
    
    # Create a matrix of zeros
    # Rows = vocabulary size, Columns = embedding dimension
    embedding_matrix = numpy.zeros((len(vocabulary), embedding_dimension))
    
    # Count how many words we find in GloVe
    found_count = 0
    
    # Go through each word in our vocabulary
    for word, word_index in vocabulary.items():
        # Check if this word exists in GloVe
        if word in glove_embeddings:
            # If yes, copy the GloVe embedding into our matrix
            embedding_matrix[word_index] = glove_embeddings[word]
            found_count += 1
        # If no, the row stays as zeros (already initialized that way)
    
    # Calculate coverage
    coverage_percentage = (found_count / len(vocabulary)) * 100
    
    print(f"Found {found_count} words in GloVe ({coverage_percentage:.1f}% coverage)")
    print(f"Missing words will have zero embeddings")
    
    # Convert numpy array to PyTorch tensor
    embedding_tensor = torch.FloatTensor(embedding_matrix)
    
    return embedding_tensor


def load_glove_embeddings(glove_filename, vocabulary_filename, embedding_dimension):
    """
    Load GloVe embeddings and create embedding matrix for our vocabulary.
    
    This is the main function you call to get GloVe embeddings.
    
    What it does:
    1. Load our vocabulary
    2. Read the GloVe file
    3. Create embedding matrix matching our vocabulary
    
    Input:
    - glove_filename: path to GloVe text file
    - vocabulary_filename: path to our vocabulary JSON file
    - embedding_dimension: size of embeddings (50, 100, 200, or 300)
    
    Output: embedding matrix as a PyTorch tensor
    """
    print("LOADING GLOVE EMBEDDINGS")
    
    # Step 1: Load our vocabulary
    vocabulary = load_vocabulary(vocabulary_filename)
    
    # Step 2: Read GloVe embeddings
    glove_embeddings = read_glove_file(glove_filename)
    
    # Step 3: Create embedding matrix for our vocabulary
    embedding_matrix = create_embedding_matrix(
        vocabulary=vocabulary,
        glove_embeddings=glove_embeddings,
        embedding_dimension=embedding_dimension
    )
    
    print("\nGloVe embeddings loaded successfully!")
    
    return embedding_matrix
