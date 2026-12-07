"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

Configuration File - All Numbers and Settings Are Defined Here

This file contains all the numbers (constants) we use in our project.
Instead of writing numbers directly in the code, we define them here
so they're easy to find and change.
"""

# DATA PROCESSING SETTINGS
# How many words to keep in our vocabulary (most common words)
VOCABULARY_SIZE = 10000

# Minimum number of words a review must have to be included
MIN_SEQUENCE_LENGTH = 100

# Maximum number of words a review can have
MAX_SEQUENCE_LENGTH = 600

# Fixed length for all reviews after padding or truncating
FIXED_SEQUENCE_LENGTH = 150

# Special token indices
PADDING_TOKEN_INDEX = 0  # Used to fill shorter sequences
UNKNOWN_TOKEN_INDEX = 1  # Used for words not in vocabulary

# MODEL ARCHITECTURE SETTINGS
# Size of word embeddings (how many numbers represent each word)
EMBEDDING_DIMENSION = 50

# Size of LSTM hidden layer (memory capacity of the model)
HIDDEN_DIMENSION = 50

# Number of LSTM layers stacked on top of each other
NUMBER_OF_LSTM_LAYERS = 1

# How much to drop randomly during training (prevents overfitting)
DROPOUT_RATE = 0.3

# TRAINING SETTINGS
# How many reviews to process at once during training
BATCH_SIZE = 300

# How many times to go through the entire dataset
NUMBER_OF_EPOCHS = 5

# How fast the model learns (step size for updates)
LEARNING_RATE = 0.002

# Maximum value for gradients (prevents exploding gradients)
GRADIENT_CLIP_VALUE = 5

# FILE PATHS
# Input data files
RAW_TRAINING_DATA_FILE = "training_raw_data.csv"
RAW_TEST_DATA_FILE = "test_raw_data.csv"

# Processed data files (created after preprocessing)
PROCESSED_TRAINING_DATA_FILE = "training_data.csv"
PROCESSED_TEST_DATA_FILE = "test_data.csv"

# Vocabulary file (maps words to numbers)
VOCABULARY_FILE = "vocabulary.json"

# Model checkpoint file (saves trained model)
MODEL_CHECKPOINT_FILE = "model_checkpoint.pt"

# Results file (saves test results)
RESULTS_FILE = "test_results.txt"

# GLOVE EMBEDDING SETTINGS
# Folder containing GloVe embedding files
GLOVE_FOLDER = "glove.6B"

# GloVe file paths for different dimensions
GLOVE_50D_FILE = "glove.6B/glove.6B.50d.txt"
GLOVE_100D_FILE = "glove.6B/glove.6B.100d.txt"
GLOVE_200D_FILE = "glove.6B/glove.6B.200d.txt"
GLOVE_300D_FILE = "glove.6B/glove.6B.300d.txt"

# LABEL MAPPINGS
# Positive sentiment label
POSITIVE_LABEL = 1

# Negative sentiment label
NEGATIVE_LABEL = 0

# Original string labels in the data
POSITIVE_STRING = "pos"
NEGATIVE_STRING = "neg"

# COLUMN NAMES IN DATA FILES
# Column containing the review text
CONTENT_COLUMN = "Content"

# Column containing the sentiment label
LABEL_COLUMN = "Label"

# Column for cleaned text
CLEAN_TEXT_COLUMN = "clean_text"

# Column for tokenized words
SEQUENCE_WORDS_COLUMN = "seq_words"

# Column for sequence length
SEQUENCE_LENGTH_COLUMN = "seq_len"

# Column for encoded input
INPUT_COLUMN = "input_x"

# DISPLAY SETTINGS
# How often to print training progress (every N batches)
PRINT_FREQUENCY = 50

# Number of decimal places for accuracy
ACCURACY_DECIMAL_PLACES = 2

# Number of decimal places for loss
LOSS_DECIMAL_PLACES = 4
