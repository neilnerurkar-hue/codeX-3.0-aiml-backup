# codeX 3.0 — AI/ML Backup Solutions (PS0 – PS2)

Complete, executed backup solutions for **PS0**, **PS1**, and **PS2** from `CSESA-IITI/codeX-3.0`.

## Directory Structure

```text
solutions/
├── requirements.txt
├── .gitignore
├── PS0/
│   ├── PS0_PartA_Solutions.md              # Complete solutions to all 8 pen-and-paper problems
│   ├── cifar100_hyperparameter_tuning.ipynb # Executed CIFAR-100 tuning notebook (6 runs + test eval)
│   ├── experiment_log.csv                  # Logged metrics across all 6 tuning runs
│   ├── best_model.keras                    # Best saved model checkpoint (Run 6)
│   └── PS0_PartB_Report.md                 # Summary table & answers to all 5 reflection questions
├── PS1/
│   ├── PS1_TaskA_Cats_vs_Dogs.ipynb        # Custom CNN vs. MobileNetV2 Transfer Learning
│   ├── ps1_taska_test_predictions.csv      # Per-image test probabilities P(y=1|x) and predictions
│   └── PS1_TaskB_MNIST_Clustering.ipynb    # K-Means (K=10), Elbow/Silhouette, Centroids, PCA & t-SNE, ARI/NMI
└── PS2/
    ├── PS2_SpurAudio_FewShot.ipynb         # 3-way 1-shot SpurAudio recognition & background shift analysis
    ├── PS2_Report.md                       # 1-2 page report answering all 5 required questions
    ├── dataset_revision.txt                # Exact Hugging Face revision SHA
    ├── validation_episodes.csv             # 30 validation episodes (seed=42)
    ├── test_episodes.csv                   # 30 test episodes (seed=2026)
    ├── test_predictions.csv                # Final method query prediction log
    ├── test_results_summary.csv            # Final test comparison table
    ├── inspected_examples.csv              # 3 inspected test query examples
    ├── ps2_waveform_spectrogram.png        # Waveform & log-mel spectrogram
    ├── ps2_accuracy_comparison.png         # Matched vs. changed accuracy bar chart
    └── ps2_changed_confusion_matrix.png    # Changed-background confusion matrix
```

## Key Results Summary

| Problem Statement | Deliverable | Headline Result |
|---|---|---|
| **PS0 Part A** | 8 Theory Problems | All 8 problems solved with step-by-step derivations |
| **PS0 Part B** | CIFAR-100 Tuning (20 classes) | Baseline Val `52.91%` $\to$ Tuned Val **`60.90%`** / Final Test **`61.08%`** |
| **PS1 Task A** | Cats vs. Dogs Classification | Custom CNN: `64.6%` Acc / `0.5855` F1 $\to$ MobileNetV2 TL: **`98.2%` Acc / `0.9819` F1 / `0.9981` ROC-AUC** |
| **PS1 Task B** | MNIST Unsupervised Clustering | $K$-Means ($K=10$): **ARI `0.3817`**, **NMI `0.5028`**, **Purity `59.2%`** (+ 10 centroid images, PCA & $t$-SNE plots) |
| **PS2** | SpurAudio 3-Way 1-Shot | Baseline Test: `56.7%` matched / `45.6%` changed (+11.1 pp gap) $\to$ Validation-Chosen Final (`MFCC mean + Cosine`): **`57.8%` matched / `47.8%` changed (+10.0 pp gap)** |

## Environment Setup

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
