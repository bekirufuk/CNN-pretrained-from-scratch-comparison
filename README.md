# From-Scratch vs. Zero-Shot and Fine-Tuned AlexNet in PyTorch

Controlled three-stage comparison of **training a convolutional network from scratch**, **evaluating off-the-shelf ImageNet weights via zero-shot label mapping**, and **fine-tuning the terminal classification head** on a small 4-class wildlife dataset (`N = 1,400`).

---

## Dataset & Experimental Setup

- **Dataset:** 1,400 JPEG images balanced evenly across 4 classes (`bear`, `elephant`, `leopard`, `zebra` — 350 images per class), partitioned `80% / 10% / 10%` (`1,120` train · `140` validation · `140` test).
- **Architecture:** AlexNet (`Conv2d` 5-stage feature extractor + Dropout-regularized classifier) implemented from scratch in PyTorch alongside `torchvision.models.alexnet(pretrained=True)`.

---

## Summary of Results

| Stage | Weight Initialization & Training | Test Accuracy | Key Finding |
| :--- | :--- | :---: | :--- |
| **1. From Scratch (Default)** | Random init · `lr=1e-3`, `dropout=0.5`, `wd=1e-3`, `batch=32` | *Overfit* | Validation loss diverges sharply after epoch 18 on 1,120 training images |
| **2. From Scratch (Tuned)** | 20-trial random search · `lr=1e-4`, `dropout=0.7`, `wd=1e-2`, `batch=4` (50 epochs) | **90.0%** | Aggressive dropout + L2 regularization + small-batch gradient noise stabilize generalization (`99.2%` train / `96.0%` val) |
| **3. Pre-Trained (Zero-Shot)** | Frozen ImageNet AlexNet mapped to synset IDs `{294, 385/386, 288, 340}` | **70.1%** | **313 / 350 `leopard` images are predicted as ImageNet class `290` (`jaguar`)**; accuracy across the other 3 classes is **93.5%** |
| **4. Pre-Trained (Fine-Tuned)** | Frozen feature extractor + re-initialized `classifier[6]` linear head (15 epochs, `batch=8`) | **96.4%** | Reaches `>97%` validation accuracy within 2 epochs and resolves the *leopard / jaguar* class-boundary mismatch |

### Overfitting Diagnosis & Regularization (From Scratch)

| Default Hyperparameters (Diverges After Epoch 18) | Tuned Regularization (`dropout=0.7, wd=1e-2, batch=4`) |
| :---: | :---: |
| ![Default Overfitting Loss](assets/default_overfitting_loss.png) | ![Tuned Scratch Loss](assets/tuned_scratch_loss.png) |

### Why Zero-Shot ImageNet Dropped to 70.1%: Label-Granularity Mismatch

Mapping coarse target classes onto ImageNet's 1,000 fine-grained synsets exposes asymmetric label competition:
- **`elephant`** spans two ImageNet synsets (`386: African elephant`, `385: Indian elephant`), which merge cleanly into a single coarse label.
- **`leopard`** (`288`) competes directly against visually overlapping fine-grained felid synsets in ImageNet—most notably **`290: jaguar`**, which captured **313 of the 350** leopard test images (visible as the sharp density spike at index `290` below). Replacing and fine-tuning only the final `4096 → 4` linear layer eliminates those competing ImageNet logits and lifts test accuracy to **96.4%**.

![Misclassified ImageNet Class ID Density](assets/zero_shot_misclassification_kde.png)

---

## Reproducing the Notebook

```bash
pip install -r requirements.txt
```

Open [`CNN-comparison.ipynb`](CNN-comparison.ipynb) in Jupyter or Google Colab and point the data directory to the 4-class archive ([dataset folder](https://drive.google.com/drive/folders/1VIG6g6iePvAoYtj_XejTmLbH6UpW3i1V)).

## References

1. A. Krizhevsky, I. Sutskever, and G. E. Hinton, *"ImageNet Classification with Deep Convolutional Neural Networks,"* Advances in Neural Information Processing Systems (NeurIPS), 2012.
2. A. Krizhevsky, *"One Weird Trick for Parallelizing Convolutional Neural Networks,"* arXiv:1404.5997, 2014.
