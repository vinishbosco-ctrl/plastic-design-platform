"""
descriptor_nn.py
-----------------
Neural network for molecular descriptor data.
Architecture adapts to input dimension and dataset size.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

if TORCH_AVAILABLE:

    class DescriptorNN(nn.Module):
        """Feedforward NN with adaptive architecture."""

        def __init__(self, input_dim: int, hidden_mult: float = 1.0, dropout: float = 0.3):
            super().__init__()
            n = max(32, int(input_dim * hidden_mult))
            self.net = nn.Sequential(
                nn.Linear(input_dim, n),
                nn.BatchNorm1d(n),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(n, max(16, n // 2)),
                nn.BatchNorm1d(max(16, n // 2)),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(max(16, n // 2), max(8, n // 4)),
                nn.ReLU(),
                nn.Linear(max(8, n // 4), 1),
                nn.Sigmoid(),
            )
            self._input_dim = input_dim

        def forward(self, x):
            return self.net(x).squeeze(-1)

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            self.eval()
            with torch.no_grad():
                t = torch.FloatTensor(X)
                out = self.forward(t).numpy()
            return np.column_stack([1 - out, out])

        def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
            probs = self.predict_proba(X)[:, 1]
            return (probs >= threshold).astype(int)


    class NNTrainer:
        """Trains a DescriptorNN with early stopping and LR scheduling."""

        def __init__(
            self,
            input_dim: int,
            hidden_mult: float = 1.0,
            dropout: float = 0.3,
            lr: float = 0.001,
            weight_decay: float = 1e-5,
            batch_size: int = 32,
            max_epochs: int = 200,
            patience: int = 20,
            random_state: int = 42,
        ):
            torch.manual_seed(random_state)
            np.random.seed(random_state)
            self.input_dim = input_dim
            self.hidden_mult = hidden_mult
            self.dropout = dropout
            self.lr = lr
            self.weight_decay = weight_decay
            self.batch_size = batch_size
            self.max_epochs = max_epochs
            self.patience = patience
            self.model_ = None
            self.history_ = {}

        def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=True):
            self.model_ = DescriptorNN(self.input_dim, hidden_mult=self.hidden_mult, dropout=self.dropout)
            pos_weight = ((1 - y_train).sum() / max(y_train.sum(), 1))
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor([pos_weight]))
            optimizer = optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-6)

            train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

            best_val_loss = float("inf")
            best_epoch = 0
            patience_counter = 0
            history = {"train_loss": [], "val_loss": [], "lr": []}

            for epoch in range(self.max_epochs):
                self.model_.train()
                epoch_loss = 0
                n_batches = 0
                for batch_X, batch_y in train_loader:
                    optimizer.zero_grad()
                    outputs = self.model_(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                    optimizer.step()
                    epoch_loss += loss.item()
                    n_batches += 1

                avg_train_loss = epoch_loss / max(n_batches, 1)
                history["train_loss"].append(avg_train_loss)
                history["lr"].append(optimizer.param_groups[0]["lr"])

                val_loss = avg_train_loss
                if X_val is not None and y_val is not None:
                    self.model_.eval()
                    with torch.no_grad():
                        val_outputs = self.model_(torch.FloatTensor(X_val))
                        val_loss = criterion(val_outputs, torch.FloatTensor(y_val)).item()

                history["val_loss"].append(val_loss)
                scheduler.step(val_loss)

                if (epoch + 1) % 20 == 0 and verbose:
                    print(f"    Epoch {epoch+1:3d}/{self.max_epochs}  "
                          f"train_loss={avg_train_loss:.4f}  val_loss={val_loss:.4f}  "
                          f"lr={optimizer.param_groups[0]['lr']:.6f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    patience_counter = 0
                    self.best_state_ = {k: v.clone() for k, v in self.model_.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        if verbose:
                            print(f"    Early stopping at epoch {epoch+1} (best at {best_epoch+1})")
                        self.model_.load_state_dict(self.best_state_)
                        break

            self.history_ = history
            return self

        def save(self, path: Path):
            if self.model_ is None:
                raise RuntimeError("No model to save. Call fit() first.")
            torch.save(self.model_.state_dict(), path)
            meta = {"input_dim": self.input_dim, "hidden_mult": self.hidden_mult, "dropout": self.dropout}
            with open(path.with_suffix(".json"), "w") as f:
                json.dump(meta, f, indent=2)

        def load(self, path: Path):
            meta_path = path.with_suffix(".json")
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
                self.input_dim = meta["input_dim"]
                self.hidden_mult = meta["hidden_mult"]
                self.dropout = meta["dropout"]
            self.model_ = DescriptorNN(self.input_dim, self.hidden_mult, self.dropout)
            self.model_.load_state_dict(torch.load(path, map_location="cpu"))
            self.model_.eval()
            return self


    def train_nn_pipeline(
        X_train, y_train, X_test, y_test,
        input_dim=None, hidden_mult=1.0, dropout=0.3,
        max_epochs=200, patience=20, verbose=True,
    ):
        if input_dim is None:
            input_dim = X_train.shape[1]
        from sklearn.model_selection import train_test_split
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        trainer = NNTrainer(input_dim=input_dim, hidden_mult=hidden_mult, dropout=dropout,
                            max_epochs=max_epochs, patience=patience)
        trainer.fit(X_tr, y_tr, X_val, y_val, verbose=verbose)
        y_prob = trainer.model_.predict_proba(X_test)[:, 1]
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "auc": round(roc_auc_score(y_test, y_prob), 4),
        }
        return trainer, metrics

else:
    # Stub classes when PyTorch is not installed
    class DescriptorNN:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required. Install with: pip install torch")

    class NNTrainer:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required. Install with: pip install torch")

        def fit(self, *args, **kwargs):
            raise ImportError("PyTorch is required. Install with: pip install torch")

    def train_nn_pipeline(*args, **kwargs):
        return None, {}
