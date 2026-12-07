"""
# NOTE: Code authored by Cepher Onano & Cathy Gao.
# AI (ChatGPT by OpenAI, GPT-5) was used only for generating documentation and improving code comments.

Run All GloVe Experiments
==========================
This script runs the complete pipeline with different GloVe embeddings
and generates a comparison report.

What it does:
1. Trains model without GloVe (baseline)
2. Trains model with GloVe 50d
3. Trains model with GloVe 100d
4. Trains model with GloVe 200d
5. Trains model with GloVe 300d
6. Tests each trained model
7. Creates a comparison report

Run this script: python run_all_experiments.py
"""

import subprocess
import json
import os
import config


# Configuration names for each experiment
EXPERIMENT_CONFIGS = [
    {"name": "Baseline (No GloVe)", "glove_dim": None},
    {"name": "GloVe 50d", "glove_dim": 50},
    {"name": "GloVe 100d", "glove_dim": 100},
    {"name": "GloVe 200d", "glove_dim": 200},
    {"name": "GloVe 300d", "glove_dim": 300}
]


def print_section_header(title):
    """
    Print a nice header for a section.
    
    Input: title (string)
    """
    print(title)


def run_experiment(experiment_name, glove_dimension):
    """
    Run a single experiment (train + test).
    
    What this does:
    1. Train the model with specified configuration
    2. Test the trained model
    3. Read and return the results
    
    Input:
    - experiment_name: name of this experiment
    - glove_dimension: None for baseline, or 50/100/200/300
    
    Output: dictionary with test results
    """
    print_section_header(f"EXPERIMENT: {experiment_name}")
    
    # Step 1: Train the model
    print("Training model...")
    
    if glove_dimension is None:
        # Train without GloVe
        train_command = ["python", "train.py"]
    else:
        # Train with GloVe
        train_command = ["python", "train.py", "--glove-dim", str(glove_dimension)]
    
    # Run training
    result = subprocess.run(train_command, capture_output=False)
    
    if result.returncode != 0:
        print(f"\nERROR: Training failed for {experiment_name}")
        return None
    
    # Step 2: Test the model
    print("Testing model...")
    
    test_command = ["python", "test.py"]
    result = subprocess.run(test_command, capture_output=False)
    
    if result.returncode != 0:
        print(f"\nERROR: Testing failed for {experiment_name}")
        return None
    
    # Step 3: Read the results
    try:
        with open(config.RESULTS_FILE, 'r', encoding='utf-8') as file:
            results_text = file.read()
        
        # Extract accuracy from results file
        for line in results_text.split('\n'):
            if line.startswith('Accuracy:'):
                accuracy_str = line.split(':')[1].strip().replace('%', '')
                accuracy = float(accuracy_str)
                break
        
        # Rename results file to save it
        results_filename = f"results_{experiment_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.txt"
        os.rename(config.RESULTS_FILE, results_filename)
        
        # Rename checkpoint file to save it
        checkpoint_filename = f"checkpoint_{experiment_name.replace(' ', '_').replace('(', '').replace(')', '').lower()}.pt"
        os.rename(config.MODEL_CHECKPOINT_FILE, checkpoint_filename)
        
        return {
            'name': experiment_name,
            'accuracy': accuracy,
            'glove_dim': glove_dimension,
            'results_file': results_filename,
            'checkpoint_file': checkpoint_filename
        }
        
    except Exception as error:
        print(f"\nERROR: Could not read results: {error}")
        return None


def generate_comparison_report(all_results):
    """
    Generate a comprehensive comparison report.
    
    What this does:
    - Creates a text file comparing all experiments
    - Shows accuracy improvements
    - Highlights best configuration
    
    Input: all_results - list of result dictionaries
    """
    print_section_header("GENERATING COMPARISON REPORT")
    
    report_filename = "comparison_report.txt"
    
    with open(report_filename, 'w', encoding='utf-8') as file:

        file.write("GLOVE EMBEDDING COMPARISON REPORT\n")
        file.write("SENTIMENT ANALYSIS EXPERIMENTS\n")
        
        # Summary table
        file.write("SUMMARY TABLE\n")
   
        file.write(f"{'Configuration':<30} {'Embedding Dim':<20} {'Accuracy':<15}\n")
        
        for result in all_results:
            glove_dim_str = str(result['glove_dim']) if result['glove_dim'] is not None else "None"
            accuracy_str = f"{result['accuracy']:.2f}%"
            file.write(f"{result['name']:<30} {glove_dim_str:<20} {accuracy_str:<15}\n")
        
        file.write("\n")
        
        # Find best result
        best_result = max(all_results, key=lambda x: x['accuracy'])
        file.write("BEST CONFIGURATION\n")
        file.write(f"Configuration: {best_result['name']}\n")
        file.write(f"Accuracy: {best_result['accuracy']:.2f}%\n")
        file.write(f"Results file: {best_result['results_file']}\n")
        file.write("\n")
        
        # Calculate improvements
        baseline_accuracy = all_results[0]['accuracy']
        file.write("IMPROVEMENT OVER BASELINE\n")
        file.write(f"Baseline accuracy: {baseline_accuracy:.2f}%\n\n")
        
        for result in all_results[1:]:
            improvement = result['accuracy'] - baseline_accuracy
            improvement_percent = (improvement / baseline_accuracy) * 100
            file.write(f"{result['name']}:\n")
            file.write(f"  Accuracy: {result['accuracy']:.2f}%\n")
            file.write(f"  Improvement: +{improvement:.2f} percentage points ({improvement_percent:+.1f}% relative)\n\n")
        
        file.write("\n")
        file.write("FILES GENERATED\n")
        for result in all_results:
            file.write(f"\n{result['name']}:\n")
            file.write(f"  Results: {result['results_file']}\n")
            file.write(f"  Model: {result['checkpoint_file']}\n")
    
    print(f"Comparison report saved to: {report_filename}")

def main():
    """
    Main function that runs all experiments.
    """
    print("AUTOMATED GLOVE EMBEDDING COMPARISON")
    print()
    print("This will run 5 complete experiments:")
    for exp in EXPERIMENT_CONFIGS:
        print(f"  - {exp['name']}")
    print()
    print()
    input("Press Enter to start...")
    
    # Check if preprocessed data exists
    if not os.path.exists(config.PROCESSED_TRAINING_DATA_FILE):
        print("\nERROR: Preprocessed data not found!")
        print("Please run: python preprocess.py first")
        return
    
    # Run all experiments
    all_results = []
    
    for experiment_config in EXPERIMENT_CONFIGS:
        result = run_experiment(
            experiment_name=experiment_config['name'],
            glove_dimension=experiment_config['glove_dim']
        )
        
        if result is not None:
            all_results.append(result)
        else:
            print(f"\nSkipping {experiment_config['name']} due to errors")
    
    # Generate comparison report
    if len(all_results) > 0:
        generate_comparison_report(all_results)
        
        # Print final summary
        print_section_header("ALL EXPERIMENTS COMPLETE!")
        print("Results Summary:")
        for result in all_results:
            print(f"{result['name']:<30} {result['accuracy']:>6.2f}%")
        
        best_result = max(all_results, key=lambda x: x['accuracy'])
        
        print(f"BEST: {best_result['name']} with {best_result['accuracy']:.2f}% accuracy")
        
    else:
        print("\nERROR: No experiments completed successfully")

if __name__ == "__main__":
    main()
