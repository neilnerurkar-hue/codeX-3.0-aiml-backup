# PS0 — Part B: CIFAR-100 Hyperparameter Tuning Report

**Notebook:** `cifar100_hyperparameter_tuning.ipynb`  
**Experiment Log:** `experiment_log.csv`  
**Saved Best Model:** `best_model.keras`  
**Setup:** 20-class CIFAR-100 slice (`NUM_CLASSES=20`, `TRAIN_POOL=20000`, `TEST_POOL=4000`, `VAL_FRACTION=0.15`, `SEED=42`; random guessing = 5.0%).

---

## Experiment Results Table

| Run | Notes | Optimizer | Batch Size | Dropout | Augment | LR Sched | Train Acc | Val Acc | Val Loss | Gap | Best Epoch |
|---:|:---|:---|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|
| 1 | Baseline, nothing tuned | adam | 64 | 0.25 | False | False | 0.6954 | 0.5291 | 1.5684 | 0.1663 | 22 |
| 2 | Enable data augmentation (`augment=True`) | adam | 64 | 0.25 | True | False | 0.4484 | 0.4027 | 1.8623 | 0.0457 | 12 |
| 3 | Baseline + LR schedule (`epochs=30, patience=8`) | adam | 64 | 0.25 | False | True | 0.5751 | 0.5075 | 1.5574 | 0.0676 | 26 |
| 4 | LR schedule + lower dropout (`0.15`) | adam | 64 | 0.15 | False | True | 0.6670 | 0.5258 | 1.5349 | 0.1412 | 25 |
| 5 | Switch optimizer to `adamw` | adamw | 64 | 0.15 | False | True | 0.6693 | 0.5408 | 1.5223 | 0.1285 | 30 |
| **6** | **Smaller batch size (`32`) + AdamW + LR schedule** | **adamw** | **32** | **0.15** | **False** | **True** | **0.8069** | **0.6090** | **1.3162** | **0.1979** | **29** |

---

## Final Test Set Evaluation (Run Once)

- **Best Validation Accuracy (Run 6):** `60.90%` (**+7.99 pp** over Baseline `52.91%`)
- **FINAL TEST ACCURACY:** **`61.08%`** (12.2x better than 5.0% random guessing)
- **Easiest Classes:** `orange` (83%), `skyscraper` (81%), `keyboard` (79%), `forest` (78%), `apple` (74%)
- **Hardest Classes:** `bowl` (34%), `snail` (36%), `clock` (39%), `sweet_pepper` (49%), `elephant` (52%)

---

## Answers to Reflection Questions

1. **Which single change gave the biggest improvement? Why do you think it helped?**
   Reducing `batch_size` from `64` to `32` (Run 5 $\to$ Run 6) produced the largest single jump: **+6.82 percentage points** in validation accuracy (`54.08%` $\to$ `60.90%`) and a major drop in validation loss (`1.5223` $\to$ `1.3162`). On a ~3,400-image training set, halving the batch size doubled the number of gradient updates per epoch and introduced beneficial mini-batch gradient noise that helped AdamW find a flatter, better-generalizing minimum within 30 epochs.

2. **Did any change make results worse? What does that teach you?**
   Yes — turning on `augment=True` (Run 2) dropped validation accuracy sharply from `52.91%` to `40.27%` (and training accuracy from `69.54%` to `44.84%`). Combining three spatial distortions (flip + 10% translation + rotation) with `dropout=0.25` after every block on tiny $32 \times 32$ images was too much regularization for a 25-epoch budget, causing severe **underfitting**. It teaches that regularization must match model capacity and training duration — more regularization is not automatically better.

3. **Look at the `gap` column. When was your model overfitting the most?**
   The largest `train_acc - val_acc` gap occurred in **Run 6 (`0.1979`)**, followed by **Run 1 (`0.1663`)**. Notably, even with a larger gap than Run 3 (`0.0676`), Run 6 achieved by far the best validation accuracy (`60.90%`) and lowest validation loss (`1.3162`), showing that a small gap alone is meaningless if the model is underfitting.

4. **How different were your validation and test accuracy? What would a very large difference mean?**
   They were virtually identical: **`60.90%` validation vs. `61.08%` test** (a difference of only `+0.18 pp`). A very large drop from validation to test would indicate **overfitting to the validation set** (tuning too many hyperparameters against a small validation split) or a distribution shift between validation and test data.

5. **If you had two more hours, what would you try next?**
   (a) Train for **60–80 epochs** with **gentle augmentation** (horizontal flip only, without heavy translation/rotation) so the model gets the anti-overfitting benefits of augmentation without underfitting; (b) increase `base_filters` to `64` with cosine learning-rate decay; and (c) add label smoothing (`0.05`–`0.1`) or mild L2 regularization (`1e-4`) to narrow Run 6's `0.1979` gap.
