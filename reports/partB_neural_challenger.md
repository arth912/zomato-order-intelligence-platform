# Part B, Stage 3 — Neural-network challenger

## Architecture

`CancelMLP`: input 29 -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (logit, no BN, no ReLU). He (Kaiming) initialisation on the linear layers. Loss: BCE with logits, positive-class weight = negatives/positives. Optimiser: Adam. DataLoader batches of 256 with shuffling; each batch runs zero_grad, forward, loss, backward, optimiser step; evaluation under `torch.no_grad()`. 20% of the training set (stratified, seed 42) is held out for validation; ReduceLROnPlateau scheduler; early stopping on validation PR-AUC with patience 8, cap 60 epochs.

Parameters by formula (linear weights + biases + BatchNorm scale/shift): **4225**; by `sum(p.numel())`: **4225**; equal.

## Training log

| epoch | loss | val_pr_auc | lr |
|---|---|---|---|
| 1.0000 | 1.3019 | 0.2042 | 0.0010 |
| 2.0000 | 1.1676 | 0.2517 | 0.0010 |
| 3.0000 | 1.0972 | 0.2689 | 0.0010 |
| 4.0000 | 1.0660 | 0.2844 | 0.0010 |
| 5.0000 | 1.0281 | 0.2858 | 0.0010 |
| 6.0000 | 1.0089 | 0.2949 | 0.0010 |
| 7.0000 | 0.9884 | 0.2970 | 0.0010 |
| 8.0000 | 0.9681 | 0.2935 | 0.0010 |
| 9.0000 | 0.9490 | 0.2961 | 0.0010 |
| 10.0000 | 0.9396 | 0.2966 | 0.0010 |
| 11.0000 | 0.9323 | 0.2920 | 0.0005 |
| 12.0000 | 0.9121 | 0.2809 | 0.0005 |
| 13.0000 | 0.9025 | 0.2835 | 0.0005 |
| 14.0000 | 0.8953 | 0.2817 | 0.0005 |
| 15.0000 | 0.8926 | 0.2864 | 0.0003 |

Early stopping / training ended at epoch 15; best validation PR-AUC 0.2970. The learning-rate column shows when the scheduler halved the rate.

Checkpoint saved to `models/cancel_mlp.pt`, reloaded into a freshly built model; logits on the validation set match within 1e-6 (assertion passed).

## Test comparison (same test set; threshold chosen by cost on training OOF / validation predictions)

| model | threshold | pr_auc | recall | precision | cost_inr_per_1000 |
|---|---|---|---|---|---|
| Stage 2 best model: a) LR default | 0.1200 | 0.3320 | 0.5605 | 0.2479 | 5135.8696 |
| PyTorch MLP | 0.6800 | 0.2857 | 0.4650 | 0.2433 | 5637.5418 |

## Recommendation (PR-AUC, recall, precision, INR per 1,000 orders)

Serve the Stage 2 model. On the same test orders it has cost INR 5136 per 1,000 orders against INR 5638 for the MLP, and PR-AUC 0.332 against 0.286. The Stage 2 model is simple to explain (coefficients or SHAP), trains in seconds and is cheap to serve, while the MLP needs PyTorch at serving time, is harder to explain and showed no accuracy advantage; with about 600 training positives the data is too small for a network to clearly beat a regularised linear or boosted model. Keep the MLP as a monitored challenger.
