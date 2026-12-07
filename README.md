# Movie Review Sentiment Classification with LSTM and GloVe

**CSCI 680: Deep Learning**

**Project Date: November 2025**  

**Contributors: Cathy Gao and Cepher Onano**

## Overview

Can a neural network tell whether a movie review expresses positive or negative sentiment? This project builds a **binary sentiment classifier** for movie reviews using a Long Short-Term Memory (LSTM) model in PyTorch. An LSTM processes a sequence of words and learns patterns that help distinguish positive from negative opinions.

We compared a model that learns word representations from scratch with four models initialized using **GloVe**, a set of pretrained word embeddings. By testing embedding sizes of 50, 100, 200, and 300 dimensions, we examined whether pretrained semantic information improves classification performance and whether larger embeddings necessarily help.

Across five configurations, the best reported result was **83.74% test accuracy and 0.8368 F1** with **100-dimensional GloVe embeddings**, compared with 80.99% accuracy for the randomly initialized baseline.

## Approach

The pipeline follows five stages:

1. **Preprocess reviews** — lowercase and clean the text, retain reviews of 100–600 words, build a vocabulary of the most frequent words, and encode each review into a 150-token sequence.
2. **Represent words** — use trainable random embeddings for the baseline, or initialize the embedding layer with pretrained GloVe vectors (50d, 100d, 200d, or 300d).
3. **Model sentiment** — pass the embeddings through a one-layer LSTM (50 hidden units), max-pool across the token sequence, apply 0.3 dropout, and use a linear layer with sigmoid activation to predict positive sentiment.
4. **Train** — optimize binary cross-entropy with Adam (learning rate 0.002), batch size 300, five epochs, and gradient clipping.
5. **Evaluate** — report test accuracy, precision, recall, F1, and confusion matrices for each configuration.

```mermaid
flowchart LR
  A[Movie review] --> B[Clean and tokenize]
  B --> C[Word embeddings]
  C --> D[LSTM]
  D --> E[Max pooling and dropout]
  E --> F[Positive or negative]
```

## Results

The following are the **recorded test results from the November 2025 submission** (not results from a new training run).

| Model | Test accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random embeddings | 80.99% | 0.7807 | 0.8555 | 0.8164 |
| GloVe 50d | 82.69% | **0.8858** | 0.7457 | 0.8098 |
| **GloVe 100d** | **83.74%** | 0.8297 | 0.8441 | **0.8368** |
| GloVe 200d | 83.49% | 0.8424 | 0.8190 | 0.8305 |
| GloVe 300d | 82.53% | 0.8663 | 0.7644 | 0.8121 |

![Test accuracy of five LSTM configurations](assets/test_accuracy_by_embedding.png)

*Visualization generated from the five original experiment result files; numerical results are unchanged.*

All four GloVe configurations achieved higher **accuracy** than the random-embedding baseline, with improvements ranging from 1.54 to 2.75 percentage points. The 100d setting performed best on accuracy and F1, while 50d had the highest precision. Embedding dimensions beyond 100 did not improve accuracy in these runs, and some configurations traded recall for precision. The test-set comparisons are descriptive: results were not reported across repeated random seeds.

See the [complete report](reports/Movie_Sentiment_LSTM_Nov2025.pdf), the [summary comparison](results/comparison_report.txt), and [individual confusion matrices](results/) for the original evaluation.

## Repository contents

```text
├── config.py                   # Dataset paths and hyperparameters
├── preprocess.py               # Review cleaning, tokenization and vocabulary
├── model.py                    # LSTM sentiment classifier
├── glove_loader.py             # Loading pretrained GloVe vectors
├── train.py                    # Training and checkpointing
├── test.py                     # Evaluation and confusion matrix
├── run_all_experiments.py      # Baseline + four GloVe experiments
├── results/                    # Original 2025 result files and CSV summary
├── assets/                     # Results figure derived from recorded metrics
├── reports/                    # November 2025 final report
└── docs/                       # Submitted setup guide and environment snapshot
```

## Setup and execution

These scripts expect course-provided CSVs. The *Large Movie Review Dataset* is described in [Maas et al. (2011)](https://ai.stanford.edu/~amaas/data/sentiment/), but the two course CSV files used for the experiments are **not included** in this repository. To reproduce the workflow, prepare or obtain `training_raw_data.csv` and `test_raw_data.csv` with columns **`Content`** (review text) and **`Label`** (`pos` or `neg`). Note that using a different dataset split may lead to different results.

1. Create a Python environment and install dependencies:
   ```bash
   python -m venv .venv
   # macOS / Linux
   source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Place `training_raw_data.csv` and `test_raw_data.csv` at the repository root.
3. Download [GloVe 6B](https://nlp.stanford.edu/projects/glove/) and place `glove.6B.50d.txt`, `.100d.txt`, `.200d.txt`, and `.300d.txt` inside `glove.6B/`.
4. Preprocess the review files:
   ```bash
   python preprocess.py
   ```
5. Train and evaluate the five configurations:
   ```bash
   python run_all_experiments.py
   ```

For a single model, run `python train.py --glove-dim 100`, followed by `python test.py`. The baseline uses `python train.py` without `--glove-dim`. Model checkpoints and generated files are ignored by Git.

**Environment note:** The original package included an extensive `pip freeze` snapshot, preserved in [`docs/original_environment_requirements.txt`](docs/original_environment_requirements.txt). `requirements.txt` here lists the direct Python dependencies needed for the main scripts. Because the code was submitted in 2025, exact reproduction may require environment adjustments. The CSV loaders in the submitted scripts use Python `eval`, so only load **trusted local data**; do not pass untrusted CSV content to them.

## Team and acknowledgments

**Cathy Gao and Cepher Onano** developed this project together for CSCI 680 (Deep Learning) at William & Mary in November 2025. The original submitted report and code are included with their original authorship credit. See the [submitted setup guide](docs/submission_setup_guide.md) for the project's original acknowledgments and disclosure of documentation assistance.

## References

- Maas, A. L., et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL.
- Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation*. EMNLP.
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. *Neural Computation*.
