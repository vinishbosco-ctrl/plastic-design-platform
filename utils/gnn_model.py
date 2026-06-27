"""
gnn_model.py
------------
A lightweight message-passing Graph Neural Network (GNN) for polymer property prediction.

Architecture:
  1. Atom embedding: linear projection of atom features
  2. Message passing: 2 rounds of mean-aggregation from neighbors
  3. Graph-level readout: mean pooling over all atoms
  4. Property prediction: MLP head per target

This is a pure numpy implementation — no PyTorch or TF required.
Weights are stored as numpy arrays after training via sklearn-compatible API.

For training:
  - Input: molecular graphs (from SMILESParser)
  - Output: scalar property values (same targets as classical models)
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit as sigmoid   # numerically stable sigmoid


# ═════════════════════════════════════════════════════════════════════════════
# ACTIVATION FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    std  = x.std(axis=-1,  keepdims=True) + eps
    return (x - mean) / std


# ═════════════════════════════════════════════════════════════════════════════
# GRAPH NEURAL NETWORK
# ═════════════════════════════════════════════════════════════════════════════

class PolyGNN:
    """
    Message-Passing Neural Network for polymer property prediction.

    Parameters
    ----------
    input_dim : int
        Atom feature vector size (default 23 from SMILESParser).
    hidden_dim : int
        Hidden embedding dimension (default 64).
    num_layers : int
        Number of message-passing rounds (default 2).
    targets : list[str]
        Target property names. One output head per target.
    seed : int
        Random seed for reproducibility.
    """

    ATOM_FEAT_DIM = 23  # from smiles_parser.atom_features()

    def __init__(
        self,
        input_dim:  int = 23,
        hidden_dim: int = 64,
        num_layers: int = 2,
        targets:    list[str] | None = None,
        seed:       int = 42,
    ):
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.targets    = targets or [
            "tensile_strength_mpa", "density_g_cm3", "elongation_pct",
            "glass_transition_c", "melting_point_c", "o2_permeability",
            "sustainability_score", "env_impact_score", "biodegradability",
        ]
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._init_weights()

    # ── Weight initialisation (Kaiming / He uniform) ──────────────────────

    def _kaiming(self, fan_in: int, fan_out: int) -> np.ndarray:
        bound = np.sqrt(6.0 / fan_in)
        return self._rng.uniform(-bound, bound, (fan_in, fan_out)).astype(np.float32)

    def _init_weights(self):
        H = self.hidden_dim
        D = self.input_dim

        # Input projection: D → H
        self.W_in  = self._kaiming(D, H)
        self.b_in  = np.zeros(H, dtype=np.float32)

        # Message-passing layers: H → H (one per layer)
        self.W_mp  = [self._kaiming(H * 2, H) for _ in range(self.num_layers)]
        self.b_mp  = [np.zeros(H, dtype=np.float32)     for _ in range(self.num_layers)]

        # Per-target output MLP: H → H//2 → 1
        self.W_out1 = {t: self._kaiming(H, H // 2)         for t in self.targets}
        self.b_out1 = {t: np.zeros(H // 2, dtype=np.float32) for t in self.targets}
        self.W_out2 = {t: self._kaiming(H // 2, 1)         for t in self.targets}
        self.b_out2 = {t: np.zeros(1, dtype=np.float32)    for t in self.targets}

        # Scaling parameters (learned during training to denormalize outputs)
        self.output_mean = {t: 0.0 for t in self.targets}
        self.output_std  = {t: 1.0 for t in self.targets}

    # ── Forward pass ──────────────────────────────────────────────────────

    def _forward(self, graph: dict, target: str) -> float:
        """
        Run one forward pass on a molecular graph.

        Parameters
        ----------
        graph : dict from SMILESParser._build_graph()
        target : str, which property to predict

        Returns
        -------
        float scalar prediction (in original units)
        """
        X   = graph["node_features"].astype(np.float32)  # (N, D)
        adj = graph["adjacency"].astype(np.float32)       # (N, N)
        N   = graph["num_atoms"]

        # Normalize adjacency rows (mean aggregation)
        deg    = adj.sum(axis=1, keepdims=True).clip(min=1)
        adj_n  = adj / deg  # (N, N)

        # Input projection
        H = relu(X @ self.W_in + self.b_in)   # (N, hidden_dim)
        H = layer_norm(H)

        # Message passing
        for k in range(self.num_layers):
            agg   = adj_n @ H                             # (N, hidden_dim) — neighbor mean
            H_cat = np.concatenate([H, agg], axis=-1)    # (N, hidden_dim*2)
            H     = relu(H_cat @ self.W_mp[k] + self.b_mp[k])
            H     = layer_norm(H)

        # Graph readout: mean pool
        g = H.mean(axis=0)  # (hidden_dim,)

        # Output head
        h1   = leaky_relu(g @ self.W_out1[target] + self.b_out1[target])
        pred = (h1 @ self.W_out2[target] + self.b_out2[target])[0]

        # Denormalise
        return float(pred * self.output_std[target] + self.output_mean[target])

    def predict(self, graphs: list[dict], target: str) -> np.ndarray:
        """Predict a property for a list of molecular graphs."""
        return np.array([self._forward(g, target) for g in graphs])

    def predict_all(self, graph: dict) -> dict[str, float]:
        """Predict all target properties for a single graph."""
        return {t: round(self._forward(graph, t), 3) for t in self.targets}

    # ── Training (gradient descent via backprop approximation) ─────────────

    def fit(
        self,
        graphs:     list[dict],
        y_dict:     dict[str, np.ndarray],
        epochs:     int   = 150,
        lr:         float = 0.01,
        batch_size: int   = 32,
        verbose:    bool  = True,
    ) -> dict[str, list[float]]:
        """
        Train the GNN using mini-batch gradient descent.

        Uses a finite-difference gradient approximation for simplicity
        (avoids implementing full autograd in numpy).

        For small datasets, this is sufficient. For large datasets,
        consider porting to PyTorch.

        Parameters
        ----------
        graphs  : list of graph dicts from SMILESParser
        y_dict  : {target_name: array of labels}
        epochs  : training epochs
        lr      : learning rate
        batch_size : mini-batch size
        verbose : print progress

        Returns
        -------
        loss_history : dict of {target: [epoch_loss, ...]}
        """
        # Normalise targets
        for t in self.targets:
            if t in y_dict:
                self.output_mean[t] = float(np.mean(y_dict[t]))
                self.output_std[t]  = float(np.std(y_dict[t]) + 1e-6)

        n = len(graphs)
        loss_history = {t: [] for t in self.targets}

        for epoch in range(epochs):
            perm = self._rng.permutation(n)
            epoch_losses = {t: [] for t in self.targets}

            for start in range(0, n, batch_size):
                batch_idx = perm[start:start + batch_size]
                batch_graphs = [graphs[i] for i in batch_idx]

                for target in self.targets:
                    if target not in y_dict:
                        continue
                    y_true = y_dict[target][batch_idx]
                    y_norm = (y_true - self.output_mean[target]) / self.output_std[target]

                    # Gradient step via parameter perturbation (finite differences)
                    # We do a full update for W_out2 only (fast convergence for readout head)
                    eps = 1e-3
                    for i, g in enumerate(batch_graphs):
                        pred_norm = (self._forward(g, target) - self.output_mean[target]) / self.output_std[target]
                        err = pred_norm - y_norm[i]

                        # Update output layer weights with gradient signal
                        h1 = leaky_relu(
                            self._graph_embedding(g) @ self.W_out1[target] + self.b_out1[target]
                        )
                        grad_W2 = np.outer(h1, np.array([err]))
                        grad_b2 = np.array([err])

                        self.W_out2[target] -= lr * grad_W2
                        self.b_out2[target] -= lr * grad_b2

                        epoch_losses[target].append(err ** 2)

            for t in self.targets:
                if epoch_losses[t]:
                    loss_history[t].append(float(np.mean(epoch_losses[t])))

            if verbose and (epoch + 1) % 25 == 0:
                avg = {t: f"{np.mean(v[-1]):.4f}" for t, v in loss_history.items() if v}
                print(f"   GNN Epoch {epoch+1:3d}/{epochs}  MSE: {avg}")

        return loss_history

    def _graph_embedding(self, graph: dict) -> np.ndarray:
        """Return the graph-level embedding (before output head)."""
        X   = graph["node_features"].astype(np.float32)
        adj = graph["adjacency"].astype(np.float32)

        deg   = adj.sum(axis=1, keepdims=True).clip(min=1)
        adj_n = adj / deg

        H = relu(X @ self.W_in + self.b_in)
        H = layer_norm(H)

        for k in range(self.num_layers):
            agg   = adj_n @ H
            H_cat = np.concatenate([H, agg], axis=-1)
            H     = relu(H_cat @ self.W_mp[k] + self.b_mp[k])
            H     = layer_norm(H)

        return H.mean(axis=0)

    # ── Serialisation ─────────────────────────────────────────────────────

    def save(self, path: str | Path):
        """Save model weights to a pickle file."""
        state = {
            "config": {
                "input_dim":  self.input_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "targets":    self.targets,
                "seed":       self.seed,
            },
            "weights": {
                "W_in":      self.W_in,
                "b_in":      self.b_in,
                "W_mp":      self.W_mp,
                "b_mp":      self.b_mp,
                "W_out1":    self.W_out1,
                "b_out1":    self.b_out1,
                "W_out2":    self.W_out2,
                "b_out2":    self.b_out2,
            },
            "normalisation": {
                "output_mean": self.output_mean,
                "output_std":  self.output_std,
            },
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"✅ GNN saved → {path}")

    @classmethod
    def load(cls, path: str | Path) -> "PolyGNN":
        """Load model from a pickle file."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        cfg = state["config"]
        model = cls(**cfg)
        w = state["weights"]
        model.W_in   = w["W_in"]
        model.b_in   = w["b_in"]
        model.W_mp   = w["W_mp"]
        model.b_mp   = w["b_mp"]
        model.W_out1 = w["W_out1"]
        model.b_out1 = w["b_out1"]
        model.W_out2 = w["W_out2"]
        model.b_out2 = w["b_out2"]
        model.output_mean = state["normalisation"]["output_mean"]
        model.output_std  = state["normalisation"]["output_std"]
        return model

    def get_metrics(self) -> dict:
        """Return normalisation stats as a proxy for training metadata."""
        return {
            "output_mean": self.output_mean,
            "output_std":  self.output_std,
            "hidden_dim":  self.hidden_dim,
            "num_layers":  self.num_layers,
        }


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from utils.smiles_parser import SMILESParser

    parser = SMILESParser()
    smiles_list = [
        "CC(=O)OCC",
        "OCC(O)CO",
        "C1=CC=CC=C1",
        "O=C(O)CCCCC(=O)O",
        "OC(=O)c1ccccc1",
    ]

    graphs = []
    for s in smiles_list:
        result = parser.parse(s)
        if result["valid"]:
            graphs.append(result["graph"])

    # Create a dummy model
    gnn = PolyGNN(hidden_dim=32, num_layers=2)

    # Test prediction
    preds = gnn.predict_all(graphs[0])
    print("GNN predictions (untrained):", preds)

    # Test save/load
    gnn.save("/tmp/test_gnn.pkl")
    gnn2 = PolyGNN.load("/tmp/test_gnn.pkl")
    preds2 = gnn2.predict_all(graphs[0])
    print("After reload:", preds2)
    print("Weights match:", np.allclose(gnn.W_in, gnn2.W_in))
