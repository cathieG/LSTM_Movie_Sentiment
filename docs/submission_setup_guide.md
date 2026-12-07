#  Sentiment Analysis with LSTM + GloVe

This project implements an **LSTM-based sentiment classifier** for **IMDB movie reviews** using **PyTorch**.  
It supports both randomly initialized and **pre-trained GloVe embeddings (50d–300d)** and can automatically train and test all configurations.

---

##  Project Structure

```
Sentiment-LSTM/
│
├── preprocess.py              # Cleans and preprocesses IMDB data
├── train.py                   # Trains the LSTM model (with or without GloVe)
├── test.py                    # Evaluates trained model and prints metrics
├── model.py                   # Defines LSTM model architecture
├── glove_loader.py            # Loads and maps GloVe embeddings
├── config.py                  # Centralized configuration and hyperparameters
├── run_all_experiments.py     # Automates experiments across all GloVe dimensions
│
├── requirements.txt           # Python dependencies
├── .gitignore                 # Files ignored by Git (data, models, logs)
└── README.md                  # This setup guide
```

---

##  1. Environment Setup

###  Create and Activate Conda Environment
```bash
conda create -n nlpenv python=3.9 -y
conda activate nlpenv
```

###  Install Dependencies
```bash
pip install -r requirements.txt
```

This installs:
- `torch`, `torchvision`, `torchaudio`
- `pandas`, `numpy`, `tqdm`, `scikit-learn`, `matplotlib`
- `jupyter` (optional)

---

##  2. Prepare Data and GloVe Embeddings

### (A) Download the IMDB Dataset  
From the official site:  
 [http://ai.stanford.edu/~amaas/data/sentiment/](http://ai.stanford.edu/~amaas/data/sentiment/)

After extracting, rename or convert your data into:
```
training_raw_data.csv
test_raw_data.csv
```
and place them in the project root directory.

---

### (B) Download GloVe Embeddings  
From Stanford NLP:  
 [https://nlp.stanford.edu/data/glove.6B.zip](https://nlp.stanford.edu/data/glove.6B.zip)

Unzip the file and place it in:
```
glove.6B/
```

Make sure the following files exist:
```
glove.6B.50d.txt
glove.6B.100d.txt
glove.6B.200d.txt
glove.6B.300d.txt
```

---

##  3. Run Data Preprocessing

This step:
- Cleans and filters reviews  
- Builds vocabulary (`vocabulary.json`)  
- Converts reviews to numerical sequences  
- Pads/truncates all reviews to fixed length  

```bash
python preprocess.py
```

Generated files:
```
training_data.csv
test_data.csv
vocabulary.json
```

---

##  4. Run All Experiments Automatically

The script trains and tests:
- Baseline (no GloVe)
- GloVe 50d, 100d, 200d, 300d versions  
and creates a performance comparison report.

```bash
python run_all_experiments.py
```

It will:
- Train all models sequentially  
- Save checkpoints (`checkpoint_*.pt`)  
- Save results (`results_*.txt`)  
- Create a summary file `comparison_report.txt`

---

##  5. Run Training or Testing Individually

Train a model manually (for example with 100-dimensional GloVe):
```bash
python train.py --glove-dim 100
```

Test the most recent checkpoint:
```bash
python test.py
```

---

##  6. Clean Up for a Fresh Run

If you need to start over, delete generated data, results, and checkpoints.

### On Windows
```bash
del training_data.csv test_data.csv test_results.txt comparison_report.txt checkpoint_*.pt results_*.txt
```

### On macOS / Linux
```bash
rm training_data.csv test_data.csv test_results.txt comparison_report.txt checkpoint_*.pt results_*.txt
```

Then re-run:
```bash
python preprocess.py
python run_all_experiments.py
```

---

##  7. Outputs

Each experiment produces:
- **`test_results.txt`** → Accuracy, precision, recall, F1-score  
- **`comparison_report.txt`** → Summary of all configurations  
- **`checkpoint_*.pt`** → Trained model weights per configuration  

---

##  8. References

1. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735-1780.  
2. Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.  
3. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL.  
4. PyTorch Team (2023). *Text Sentiment Analysis Using LSTM.* [PyTorch Tutorials](https://pytorch.org/tutorials/beginner/text_sentiment_ngrams_tutorial.html)

---

## Summary of Commands

```bash
# Setup environment
conda create -n nlpenv python=3.9 -y
conda activate nlpenv
pip install -r requirements.txt

# Preprocess data
python preprocess.py

# Run all experiments
python run_all_experiments.py

# Optional: manual training / testing
python train.py --glove-dim 200
python test.py
```

---

##  Notes

- **GPU recommended:** Training is CUDA-optimized (auto-detects GPU).  
- **Reproducibility:** All paths and parameters are centralized in `config.py`.  
- **Storage:** GloVe and dataset files are ignored in `.gitignore` to keep your GitHub repository lightweight.

---

*Author: Cepher Onano & Cathy Gao*  
*Course: Deep Learning (Assignment 2)*  
*Institution: [William & Mary / Computer Science]*

---

## Acknowledgments

All core code (model, training, testing, preprocessing) was written by the authors.  
AI assistance (ChatGPT by OpenAI, GPT-5 model) was used **only** for:
- Generating explanatory comments and Markdown documentation
- Structuring the README.md file
- Improving clarity of function docstrings and code layout

All final implementation logic, experiments, and debugging were conducted independently by the authors.

