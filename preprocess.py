"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

Data Preprocessing
This script cleans and prepares the movie review data for training.

What it does:
1. Reads raw CSV files with movie reviews
2. Cleans the text (removes punctuation, converts to lowercase)
3. Filters reviews by length
4. Converts labels from text to numbers
5. Creates a vocabulary (list of all unique words)
6. Converts words to numbers
7. Pads or truncates all reviews to the same length
8. Saves processed data

Run this script: python preprocess.py
"""

import pandas
import re
import json
from collections import Counter
import config


def read_data_from_file(filename):
    """
    Read a CSV file containing movie reviews.
    
    What this does:
    - Opens the CSV file
    - Reads all the data into memory
    - Returns it as a table (DataFrame)
    
    Input: filename (string) - name of the CSV file
    Output: table with reviews and labels
    """
    print(f"Reading data from {filename}...")
    data_table = pandas.read_csv(filename)
    print(f"Found {len(data_table)} reviews")
    return data_table


def clean_text(text):
    """
    Clean a single review text.
    
    What this does:
    - Removes all punctuation marks
    - Converts everything to lowercase
    - Replaces punctuation with spaces
    
    Example:
    Input: "Great movie! I loved it."
    Output: "great movie i loved it"
    
    Input: text (string) - original review text
    Output: cleaned text (string)
    """
    # Remove all characters that are not letters, numbers, or spaces
    cleaned = re.sub(r'[^\w\s]', ' ', text)
    
    # Convert to lowercase
    cleaned = cleaned.lower()
    
    return cleaned


def clean_all_reviews(data_table):
    """
    Clean all review texts in the data table.
    
    What this does:
    - Goes through each review
    - Cleans the text
    - Adds a new column with cleaned text
    
    Input: data_table - table with reviews
    Output: same table with new 'clean_text' column
    """
    print("Cleaning all review texts...")
    
    # Apply the cleaning function to each review
    data_table[config.CLEAN_TEXT_COLUMN] = data_table[config.CONTENT_COLUMN].apply(clean_text)
    
    print("Text cleaning complete")
    return data_table


def split_text_into_words(text):
    """
    Split a text into individual words.
    
    What this does:
    - Breaks text at spaces
    - Returns a list of words
    
    Example:
    Input: "hello world"
    Output: ["hello", "world"]
    
    Input: text (string)
    Output: list of words
    """
    return text.split()


def calculate_sequence_lengths(data_table):
    """
    Calculate how many words are in each review.
    
    What this does:
    - Splits each review into words
    - Counts the words
    - Adds columns for words and word count
    
    Input: data_table - table with cleaned reviews
    Output: same table with word lists and counts
    """
    print("Calculating sequence lengths...")
    
    # Split each review into words
    data_table[config.SEQUENCE_WORDS_COLUMN] = data_table[config.CLEAN_TEXT_COLUMN].apply(split_text_into_words)
    
    # Count words in each review
    data_table[config.SEQUENCE_LENGTH_COLUMN] = data_table[config.SEQUENCE_WORDS_COLUMN].apply(len)
    
    # Show statistics
    print("\nSequence length statistics:")
    print(data_table[config.SEQUENCE_LENGTH_COLUMN].describe())
    
    return data_table


def filter_by_length(data_table):
    """
    Remove reviews that are too short or too long.
    
    What this does:
    - Keeps only reviews with 100-600 words
    - Removes very short reviews (not enough information)
    - Removes very long reviews (unusual cases)
    
    Input: data_table - table with all reviews
    Output: filtered table with reviews in good length range
    """
    print(f"\nFiltering reviews by length...")
    print(f"Keeping reviews with {config.MIN_SEQUENCE_LENGTH}-{config.MAX_SEQUENCE_LENGTH} words")
    
    original_count = len(data_table)
    
    # Keep reviews with at least MIN_SEQUENCE_LENGTH words
    data_table = data_table[data_table[config.SEQUENCE_LENGTH_COLUMN] >= config.MIN_SEQUENCE_LENGTH]
    
    # Keep reviews with at most MAX_SEQUENCE_LENGTH words
    data_table = data_table[data_table[config.SEQUENCE_LENGTH_COLUMN] <= config.MAX_SEQUENCE_LENGTH]
    
    final_count = len(data_table)
    removed_count = original_count - final_count
    
    print(f"Removed {removed_count} reviews")
    print(f"Kept {final_count} reviews")
    
    return data_table


def convert_label_to_number(label_string):
    """
    Convert text label to number.
    
    What this does:
    - Changes "pos" to 1 (positive)
    - Changes "neg" to 0 (negative)
    
    Input: label_string - either "pos" or "neg"
    Output: 1 or 0
    """
    if label_string == config.POSITIVE_STRING:
        return config.POSITIVE_LABEL
    else:
        return config.NEGATIVE_LABEL


def convert_all_labels(data_table):
    """
    Convert all sentiment labels from text to numbers.
    
    What this does:
    - Changes "pos" labels to 1
    - Changes "neg" labels to 0
    - Makes it easier for the computer to understand
    
    Input: data_table - table with text labels
    Output: same table with numeric labels
    """
    print("\nConverting labels to numbers...")
    
    data_table[config.LABEL_COLUMN] = data_table[config.LABEL_COLUMN].apply(convert_label_to_number)
    
    # Count how many of each label
    positive_count = (data_table[config.LABEL_COLUMN] == config.POSITIVE_LABEL).sum()
    negative_count = (data_table[config.LABEL_COLUMN] == config.NEGATIVE_LABEL).sum()
    
    print(f"Positive reviews: {positive_count}")
    print(f"Negative reviews: {negative_count}")
    
    return data_table


def create_vocabulary(data_table):
    """
    Create a vocabulary of the most common words.
    
    What this does:
    - Collects all words from all reviews
    - Counts how often each word appears
    - Keeps only the most common words
    - Creates a dictionary mapping words to numbers
    
    Input: data_table - table with tokenized reviews
    Output: dictionary where keys are words and values are numbers
    """
    print(f"\nCreating vocabulary of top {config.VOCABULARY_SIZE} words...")
    
    # Collect all words from all reviews
    all_words = []
    for word_list in data_table[config.SEQUENCE_WORDS_COLUMN]:
        all_words.extend(word_list)
    
    print(f"Found {len(all_words)} total words")
    
    # Count how often each word appears
    word_counts = Counter(all_words)
    
    # Get the most common words
    most_common_words = word_counts.most_common(config.VOCABULARY_SIZE)
    
    # Create dictionary mapping words to numbers (starting from 2)
    # Number 0 is reserved for padding
    # Number 1 is reserved for unknown words
    vocabulary = {}
    for index, (word, count) in enumerate(most_common_words):
        vocabulary[word] = index + 2
    
    # Add special tokens
    vocabulary['<pad>'] = config.PADDING_TOKEN_INDEX
    vocabulary['<unk>'] = config.UNKNOWN_TOKEN_INDEX
    
    print(f"Vocabulary created with {len(vocabulary)} words")
    
    return vocabulary


def convert_words_to_numbers(word_list, vocabulary):
    """
    Convert a list of words to a list of numbers.
    
    What this does:
    - Looks up each word in the vocabulary
    - If word exists, use its number
    - If word doesn't exist, use the unknown token number (1)
    
    Example:
    Input: ["hello", "world", "xyz"]
    Vocabulary: {"hello": 5, "world": 10}
    Output: [5, 10, 1]  (xyz not in vocabulary, so it becomes 1)
    
    Input: word_list - list of words
           vocabulary - dictionary mapping words to numbers
    Output: list of numbers
    """
    number_list = []
    for word in word_list:
        # Get the number for this word, or use unknown token if not found
        if word in vocabulary:
            number = vocabulary[word]
        else:
            number = config.UNKNOWN_TOKEN_INDEX
        number_list.append(number)
    
    return number_list


def encode_all_reviews(data_table, vocabulary):
    """
    Convert all words in all reviews to numbers.
    
    What this does:
    - Goes through each review
    - Converts each word to a number using the vocabulary
    - Adds a new column with the numeric sequences
    
    Input: data_table - table with word lists
           vocabulary - word-to-number mapping
    Output: same table with encoded sequences
    """
    print("\nEncoding all reviews as numbers...")
    
    data_table[config.INPUT_COLUMN] = data_table[config.SEQUENCE_WORDS_COLUMN].apply(
        lambda words: convert_words_to_numbers(words, vocabulary)
    )
    
    print("Encoding complete")
    return data_table


def pad_or_truncate_sequence(number_list):
    """
    Make all sequences the same length.
    
    What this does:
    - If sequence is too long: cut it to the fixed length
    - If sequence is too short: add padding (zeros) at the end
    
    Example (fixed length = 5):
    Input: [1, 2, 3, 4, 5, 6, 7]
    Output: [1, 2, 3, 4, 5]  (truncated)
    
    Input: [1, 2, 3]
    Output: [1, 2, 3, 0, 0]  (padded)
    
    Input: number_list - list of numbers
    Output: list with exactly FIXED_SEQUENCE_LENGTH numbers
    """
    if len(number_list) >= config.FIXED_SEQUENCE_LENGTH:
        # If too long, keep only the first FIXED_SEQUENCE_LENGTH numbers
        return number_list[:config.FIXED_SEQUENCE_LENGTH]
    else:
        # If too short, add zeros at the end
        padding_length = config.FIXED_SEQUENCE_LENGTH - len(number_list)
        padding = [config.PADDING_TOKEN_INDEX] * padding_length
        return number_list + padding


def pad_all_sequences(data_table):
    """
    Make all review sequences the same length.
    
    What this does:
    - Ensures all reviews have exactly FIXED_SEQUENCE_LENGTH numbers
    - Makes it possible to process multiple reviews at once
    
    Input: data_table - table with encoded sequences
    Output: same table with all sequences the same length
    """
    print(f"\nPadding/truncating all sequences to length {config.FIXED_SEQUENCE_LENGTH}...")
    
    data_table[config.INPUT_COLUMN] = data_table[config.INPUT_COLUMN].apply(pad_or_truncate_sequence)
    
    print("Padding complete")
    return data_table


def save_vocabulary(vocabulary, filename):
    """
    Save the vocabulary to a file.
    
    What this does:
    - Converts the vocabulary dictionary to JSON format
    - Saves it to a file
    - This allows us to use the same vocabulary later for testing
    
    Input: vocabulary - dictionary of words to numbers
           filename - where to save it
    """
    print(f"\nSaving vocabulary to {filename}...")
    
    with open(filename, 'w', encoding='utf-8') as file:
        json.dump(vocabulary, file, indent=4)
    
    print("Vocabulary saved")


def save_processed_data(data_table, filename):
    """
    Save the processed data to a CSV file.
    
    What this does:
    - Saves the cleaned and encoded data
    - Can be loaded later for training or testing
    
    Input: data_table - processed data
           filename - where to save it
    """
    print(f"\nSaving processed data to {filename}...")
    
    data_table.to_csv(filename, index=False)
    
    print(f"Saved {len(data_table)} reviews")


def main():
    """
    Main function that runs all preprocessing steps.
    
    This is what happens when you run: python preprocess.py
    """
    print("DATA PREPROCESSING")
    print()
    
    # Step 1: Read the raw training data
    training_data = read_data_from_file(config.RAW_TRAINING_DATA_FILE)
    
    # Step 2: Read the raw test data
    test_data = read_data_from_file(config.RAW_TEST_DATA_FILE)
    
    # Step 3: Clean the text in both datasets
    training_data = clean_all_reviews(training_data)
    test_data = clean_all_reviews(test_data)
    
    # Step 4: Split text into words and count them
    training_data = calculate_sequence_lengths(training_data)
    test_data = calculate_sequence_lengths(test_data)
    
    # Step 5: Remove reviews that are too short or too long
    training_data = filter_by_length(training_data)
    test_data = filter_by_length(test_data)
    
    # Step 6: Convert text labels to numbers
    training_data = convert_all_labels(training_data)
    test_data = convert_all_labels(test_data)
    
    # Step 7: Create vocabulary from training data only
    vocabulary = create_vocabulary(training_data)
    
    # Step 8: Convert words to numbers using the vocabulary
    training_data = encode_all_reviews(training_data, vocabulary)
    test_data = encode_all_reviews(test_data, vocabulary)
    
    # Step 9: Make all sequences the same length
    training_data = pad_all_sequences(training_data)
    test_data = pad_all_sequences(test_data)
    
    # Step 10: Save the vocabulary
    save_vocabulary(vocabulary, config.VOCABULARY_FILE)
    
    # Step 11: Save the processed data
    save_processed_data(training_data, config.PROCESSED_TRAINING_DATA_FILE)
    save_processed_data(test_data, config.PROCESSED_TEST_DATA_FILE)
    
    print("PREPROCESSING COMPLETE!")
    print(f"\nCreated files:")
    print(f"  - {config.PROCESSED_TRAINING_DATA_FILE}")
    print(f"  - {config.PROCESSED_TEST_DATA_FILE}")
    print(f"  - {config.VOCABULARY_FILE}")
    print(f"\nYou can now run: python train.py")


if __name__ == "__main__":
    main()
