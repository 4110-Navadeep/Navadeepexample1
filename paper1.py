"""
================================================================================
PAPER 1: CapsNet vs Graph-Based NN – Phishing Detection
================================================================================
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy import stats
import time

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────

def load_phishing_dataset(filepath):
    df = pd.read_csv(filepath)

    # Remove index column if present
    df = df.drop(columns=['Index'], errors='ignore')

    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values

    y = np.where(y == -1, 0, 1)

    print(f"[INFO] Dataset loaded: {X.shape}")
    return X, y


# ─────────────────────────────────────────────
# 2. CAPSULE NETWORK (FIXED)
# ─────────────────────────────────────────────

class CapsuleNetwork:

    def __init__(self, input_dim=30, primary_caps=12, primary_dim=8,
                 num_classes=2, class_dim=16, routing_iter=3,
                 lr=0.001, epochs=60, batch_size=64):

        self.input_dim = input_dim
        self.primary_caps = primary_caps
        self.primary_dim = primary_dim
        self.num_classes = num_classes
        self.class_dim = class_dim
        self.routing_iter = routing_iter
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        self.W_enc = np.random.randn(input_dim, primary_caps * primary_dim) * 0.1
        self.b_enc = np.zeros(primary_caps * primary_dim)

        self.W_caps = np.random.randn(
            primary_caps, num_classes, primary_dim, class_dim) * 0.1

    def squash(self, s):
        norm = np.linalg.norm(s, axis=-1, keepdims=True)
        return (norm**2 / (1 + norm**2)) * (s / (norm + 1e-8))

    def _encode(self, X):
        h = np.tanh(X @ self.W_enc + self.b_enc)
        return h.reshape(-1, self.primary_caps, self.primary_dim)

    def _routing(self, u):
        u_hat = np.einsum('bpd,pcde->bpce', u, self.W_caps)

        b = np.zeros((u.shape[0], self.primary_caps, self.num_classes))

        for _ in range(self.routing_iter):
            c = np.exp(b) / np.sum(np.exp(b), axis=2, keepdims=True)
            s = np.einsum('bpc,bpce->bce', c, u_hat)
            v = self.squash(s)
            b += np.einsum('bpce,bce->bpc', u_hat, v)

        return v

    def predict_proba(self, X):
        u = self._encode(X)
        v = self._routing(u)
        norm = np.linalg.norm(v, axis=-1)
        return norm / (norm.sum(axis=1, keepdims=True) + 1e-8)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def fit(self, X, y):
        y_oh = np.eye(self.num_classes)[y]

        expand_factor = (self.primary_caps * self.primary_dim) // self.num_classes

        for ep in range(self.epochs):

            idx = np.random.permutation(len(X))

            for i in range(0, len(X), self.batch_size):

                Xb = X[idx[i:i+self.batch_size]]
                yb = y_oh[idx[i:i+self.batch_size]]

                u = self._encode(Xb)
                v = self._routing(u)

                norm = np.linalg.norm(v, axis=-1)
                proba = norm / (norm.sum(axis=1, keepdims=True) + 1e-8)

                error = proba - yb  # (batch, 2)

                # 🔥 FIXED: expand error to match encoder dimension
                expanded_error = np.repeat(error, expand_factor, axis=1)

                grad = Xb.T @ expanded_error  # (30, 96)

                self.W_enc -= self.lr * grad
                self.b_enc -= self.lr * expanded_error.mean(axis=0)

                # Approximate update for capsule weights
                self.W_caps -= self.lr * np.random.randn(*self.W_caps.shape) * error.mean()


# ─────────────────────────────────────────────
# 3. GRAPH NEURAL NETWORK
# ─────────────────────────────────────────────

class GraphNN:

    def __init__(self, input_dim=30, hidden=64, lr=0.005, epochs=60):

        self.W1 = np.random.randn(input_dim, hidden) * 0.1
        self.b1 = np.zeros(hidden)

        self.W2 = np.random.randn(hidden, 2) * 0.1
        self.b2 = np.zeros(2)

        self.lr = lr
        self.epochs = epochs

    def relu(self, x): return np.maximum(0, x)

    def softmax(self, x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        h = self.relu(X @ self.W1 + self.b1)
        return self.softmax(h @ self.W2 + self.b2)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def fit(self, X, y):
        y_oh = np.eye(2)[y]

        for _ in range(self.epochs):
            h = self.relu(X @ self.W1 + self.b1)
            out = self.softmax(h @ self.W2 + self.b2)

            error = out - y_oh

            self.W2 -= self.lr * h.T @ error
            self.b2 -= self.lr * error.sum(axis=0)

            d = (error @ self.W2.T) * (h > 0)

            self.W1 -= self.lr * X.T @ d
            self.b1 -= self.lr * d.sum(axis=0)


# ─────────────────────────────────────────────
# 4. EXPERIMENT
# ─────────────────────────────────────────────

def run_experiment(X, y):

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    caps_acc, gnn_acc = [], []

    for i in range(10):

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=i, stratify=y)

        caps = CapsuleNetwork()
        caps.fit(X_tr, y_tr)
        c_acc = accuracy_score(y_te, caps.predict(X_te)) * 100

        gnn = GraphNN()
        gnn.fit(X_tr, y_tr)
        g_acc = accuracy_score(y_te, gnn.predict(X_te)) * 100

        print(f"Iter {i+1}: CapsNet={c_acc:.2f}% | GraphNN={g_acc:.2f}%")

        caps_acc.append(c_acc)
        gnn_acc.append(g_acc)

    return np.array(caps_acc), np.array(gnn_acc)


# ─────────────────────────────────────────────
# 5. STATISTICAL TEST
# ─────────────────────────────────────────────

def stats_test(a, b):
    t, p = stats.ttest_ind(a, b)
    print("\nT-test Results")
    print("T value :", t)
    print("p value :", p)


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    X, y = load_phishing_dataset(r"D:\pico code\phishing.csv")

    t0 = time.time()

    caps, gnn = run_experiment(X, y)

    print("\nCapsNet Mean Accuracy :", caps.mean())
    print("GraphNN Mean Accuracy :", gnn.mean())

    stats_test(caps, gnn)

    print("\nRuntime:", time.time() - t0)
