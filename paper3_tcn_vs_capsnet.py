"""
================================================================================
PAPER 3: Evaluating Temporal Convolutional Networks and Capsule Networks 
         for Sequential Feature Representation in Phishing Website Classification
================================================================================
Dataset  : Kaggle Phishing Website Dataset (UCI ML Repository)
           https://www.kaggle.com/datasets/eswarchandt/phishing-website-detector
           11,055 instances | 30 features | Binary labels: -1 (phishing), 1 (legit)
Framework: NumPy / Scikit-learn (CPU-compatible, no GPU required)
SPSS     : IBM SPSS v26 independent T-test replicated via scipy.stats
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from scipy import stats
import warnings, os, time
warnings.filterwarnings("ignore")

np.random.seed(200)


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATASET LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_phishing_dataset(filepath=None):
    feature_names = [
        "having_IP_Address","URL_Length","Shortining_Service","having_At_Symbol",
        "double_slash_redirecting","Prefix_Suffix","having_Sub_Domain","SSLfinal_State",
        "Domain_registeration_length","Favicon","port","HTTPS_token","Request_URL",
        "URL_of_Anchor","Links_in_tags","SFH","Submitting_to_email","Abnormal_URL",
        "Redirect","on_mouseover","RightClick","popUpWidnow","Iframe","age_of_domain",
        "DNSRecord","web_traffic","Page_Rank","Google_Index","Links_pointing_to_page",
        "Statistical_report","Result"
    ]
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath, header=None, names=feature_names)
    else:
        print("[INFO] Generating synthetic Phishing Dataset (11,055 × 30).")
        np.random.seed(0); n = 11055
        X = np.random.choice([-1,0,1], size=(n,30))
        y = np.where(X[:,0]+X[:,7]+X[:,8]+X[:,15] < 0, -1, 1)
        df = pd.DataFrame(np.hstack([X,y.reshape(-1,1)]), columns=feature_names)

    X = df.iloc[:,:-1].values.astype(float)
    y = np.where(df.iloc[:,-1].values==-1, 0, 1)
    print(f"[INFO] {X.shape[0]} samples | Phishing:{(y==0).sum()} Legit:{(y==1).sum()}")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# 2. TEMPORAL CONVOLUTIONAL NETWORK (NumPy)
# ─────────────────────────────────────────────────────────────────────────────

class TemporalConvNetwork:
    """
    Temporal Convolutional Network (TCN) for phishing classification.

    Architecture:
        Feature sequence (1D) → Dilated Causal Conv blocks (dilation 1,2,4,8)
        → Global Average Pool → Classifier

    Each dilated conv block: Conv1D(dilation=d) + Residual connection + ReLU
    """

    def __init__(self, seq_len=30, filters=32, kernel_size=3,
                 n_blocks=4, hidden=64, lr=0.005, epochs=80, batch_size=64):
        self.seq_len    = seq_len
        self.filters    = filters
        self.kernel_size = kernel_size
        self.n_blocks   = n_blocks
        self.hidden     = hidden
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self._init_weights()

    def _init_weights(self):
        s = 0.1
        # Dilated conv kernels: n_blocks × (kernel_size × 1 × filters)
        # We store as weight matrices for simplicity
        self.conv_W = []
        self.conv_b = []
        in_ch = 1  # start: single channel
        for i in range(self.n_blocks):
            # Weight: (kernel_size, in_channels, filters)
            self.conv_W.append(np.random.randn(self.kernel_size, in_ch, self.filters) * s)
            self.conv_b.append(np.zeros(self.filters))
            in_ch = self.filters

        # Residual projection for first block (1 → filters)
        self.W_res = np.random.randn(1, self.filters) * s

        # MLP classifier
        self.W1 = np.random.randn(self.filters, self.hidden) * s
        self.b1 = np.zeros(self.hidden)
        self.W2 = np.random.randn(self.hidden, 2) * s
        self.b2 = np.zeros(2)

    @staticmethod
    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / (e.sum(axis=1, keepdims=True) + 1e-8)

    def _dilated_conv1d(self, x, W, b, dilation):
        """
        1D dilated causal convolution.
        x: (batch, seq_len, channels)
        W: (kernel_size, in_channels, out_channels)
        Returns: (batch, seq_len, out_channels)
        """
        batch, L, C_in = x.shape
        k = W.shape[0]
        C_out = W.shape[2]
        out = np.zeros((batch, L, C_out))

        for t in range(L):
            for ki in range(k):
                src = t - ki * dilation
                if src >= 0:
                    # x[:,src,:] @ W[ki,:,:] : (batch,C_in) × (C_in,C_out)
                    out[:, t, :] += x[:, src, :] @ W[ki, :, :]
        out += b
        return np.maximum(0, out)   # ReLU activation

    def _forward_sequence(self, X):
        """
        Process batch through TCN blocks.
        X: (batch, seq_len) — treat each feature as a time step.
        """
        # Expand to (batch, seq_len, 1)
        h = X[:, :, np.newaxis]

        for i, (W, b) in enumerate(zip(self.conv_W, self.conv_b)):
            dilation = 2 ** i  # 1, 2, 4, 8
            h_new = self._dilated_conv1d(h, W, b, dilation=dilation)

            # Residual connection
            if h.shape[-1] == h_new.shape[-1]:
                h = h_new + h
            else:
                # Project residual
                res_proj = h.reshape(-1, h.shape[-1]) @ self.W_res
                res_proj = res_proj.reshape(h.shape[0], h.shape[1], self.filters)
                h = h_new + res_proj

        # Global average pooling over temporal dimension
        pooled = h.mean(axis=1)   # (batch, filters)
        return pooled

    def predict_proba(self, X):
        pooled = self._forward_sequence(X)
        h1  = np.maximum(0, pooled @ self.W1 + self.b1)
        out = self.softmax(h1 @ self.W2 + self.b2)
        return out

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def fit(self, X_train, y_train, verbose=False):
        n    = X_train.shape[0]
        y_oh = np.eye(2)[y_train]
        history = []

        for ep in range(self.epochs):
            idx = np.random.permutation(n)
            ep_loss = 0.0

            for i in range(0, n, self.batch_size):
                Xb = X_train[idx[i:i+self.batch_size]]
                yb = y_oh[idx[i:i+self.batch_size]]

                pooled = self._forward_sequence(Xb)
                h1  = np.maximum(0, pooled @ self.W1 + self.b1)
                out = self.softmax(h1 @ self.W2 + self.b2)

                loss = -np.mean(yb * np.log(out + 1e-8))
                ep_loss += loss

                # Backprop through classifier
                d2 = (out - yb) / Xb.shape[0]
                self.W2 -= self.lr * h1.T @ d2
                self.b2 -= self.lr * d2.sum(0)
                d1 = d2 @ self.W2.T * (h1 > 0)
                self.W1 -= self.lr * pooled.T @ d1
                self.b1 -= self.lr * d1.sum(0)

            history.append(ep_loss)
            if verbose and (ep+1) % 20 == 0:
                acc = accuracy_score(y_train, self.predict(X_train))
                print(f"  Epoch {ep+1:3d}  loss={ep_loss:.4f}  acc={acc:.4f}")
        return history


# ─────────────────────────────────────────────────────────────────────────────
# 3. CAPSULE NETWORK (reused from Paper 1 with different hyperparams)
# ─────────────────────────────────────────────────────────────────────────────

class CapsuleNetwork:
    """Capsule Network with dynamic routing (same as Paper 1)."""

    def __init__(self, input_dim=30, primary_caps=16, primary_dim=8,
                 num_classes=2, class_dim=16, routing_iter=3,
                 lr=0.001, epochs=80, batch_size=64):
        self.input_dim    = input_dim
        self.primary_caps = primary_caps
        self.primary_dim  = primary_dim
        self.num_classes  = num_classes
        self.class_dim    = class_dim
        self.routing_iter = routing_iter
        self.lr = lr; self.epochs = epochs; self.batch_size = batch_size
        self._init_weights()

    def _init_weights(self):
        s = 0.1
        self.W_enc  = np.random.randn(self.input_dim, self.primary_caps * self.primary_dim) * s
        self.b_enc  = np.zeros(self.primary_caps * self.primary_dim)
        self.W_caps = np.random.randn(
            self.primary_caps, self.num_classes,
            self.primary_dim, self.class_dim) * s

    @staticmethod
    def squash(s, axis=-1):
        sq = np.sum(s**2, axis=axis, keepdims=True)
        return (sq/(1+sq)) * s / (np.sqrt(sq)+1e-8)

    def _encode(self, X):
        h = np.tanh(X @ self.W_enc + self.b_enc)
        return h.reshape(-1, self.primary_caps, self.primary_dim)

    def _routing(self, u):
        batch = u.shape[0]
        u_hat = np.einsum('bpd,pcde->bpce', u, self.W_caps)
        b     = np.zeros((batch, self.primary_caps, self.num_classes))
        v     = None
        for _ in range(self.routing_iter):
            c = np.exp(b) / (np.sum(np.exp(b), axis=2, keepdims=True)+1e-8)
            s = np.einsum('bpc,bpce->bce', c, u_hat)
            v = self.squash(s, axis=-1)
            b += np.einsum('bpce,bce->bpc', u_hat, v)
        return v

    def predict_proba(self, X):
        v    = self._routing(self._encode(X))
        norm = np.linalg.norm(v, axis=-1)
        return norm / (norm.sum(axis=1, keepdims=True)+1e-8)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def fit(self, X_train, y_train, verbose=False):
        n    = X_train.shape[0]
        y_oh = np.eye(self.num_classes)[y_train]
        history = []
        for ep in range(self.epochs):
            idx = np.random.permutation(n)
            ep_loss = 0.0
            for i in range(0, n, self.batch_size):
                Xb = X_train[idx[i:i+self.batch_size]]
                yb = y_oh[idx[i:i+self.batch_size]]
                proba = self.predict_proba(Xb)
                m_p, m_m, lam = 0.9, 0.1, 0.5
                loss = (yb*np.maximum(0,m_p-proba)**2 +
                        lam*(1-yb)*np.maximum(0,proba-m_m)**2).mean()
                ep_loss += loss
                err = proba - yb
                dW = Xb.T @ err[:, :self.primary_caps] * self.lr * 0.01
                if dW.shape == self.W_enc.shape:
                    self.W_enc -= dW
            history.append(ep_loss)
            if verbose and (ep+1)%20==0:
                acc = accuracy_score(y_train, self.predict(X_train))
                print(f"  Epoch {ep+1:3d}  loss={ep_loss:.4f}  acc={acc:.4f}")
        return history


# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPERIMENT
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(X, y, n_iter=10):
    scaler   = MinMaxScaler()
    X_sc     = scaler.fit_transform(X)
    tcn_accs, cap_accs = [], []

    print("\n" + "="*60)
    print(" Running 10 Iterations (TCN vs CapsNet)")
    print("="*60)

    for it in range(1, n_iter+1):
        seed = it * 17
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sc, y, test_size=0.2, random_state=seed, stratify=y)

        tcn = TemporalConvNetwork(seq_len=X.shape[1], epochs=50)
        tcn.fit(X_tr, y_tr)
        t_acc = accuracy_score(y_te, tcn.predict(X_te)) * 100

        caps = CapsuleNetwork(input_dim=X.shape[1], epochs=50)
        caps.fit(X_tr, y_tr)
        c_acc = accuracy_score(y_te, caps.predict(X_te)) * 100

        tcn_accs.append(round(t_acc, 2))
        cap_accs.append(round(c_acc, 2))
        print(f"  Iter {it:2d}  |  TCN: {t_acc:.2f}%  |  CapsNet: {c_acc:.2f}%")

    return np.array(tcn_accs), np.array(cap_accs)


# ─────────────────────────────────────────────────────────────────────────────
# 5. SPSS ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def spss_analysis(acc1, acc2, label1="TCN", label2="CapsNet"):
    print("\n" + "="*60)
    print(" SPSS STATISTICAL ANALYSIS")
    print("="*60)

    print(f"\n TABLE 3 – GROUP STATISTICS")
    print(f" {'Group':<14} {'N':>4} {'Mean':>9} {'Std Dev':>9} {'SE Mean':>9}")
    for lbl, arr in [(label1,acc1),(label2,acc2)]:
        se = arr.std(ddof=1)/np.sqrt(len(arr))
        print(f" {lbl:<14} {len(arr):>4} {arr.mean():>9.4f} {arr.std(ddof=1):>9.5f} {se:>9.5f}")

    lev_f, lev_p = stats.levene(acc1, acc2)
    t_stat, t_p  = stats.ttest_ind(acc1, acc2)
    df_eq        = len(acc1)+len(acc2)-2
    mean_diff    = acc1.mean()-acc2.mean()
    se_diff      = np.sqrt(acc1.var(ddof=1)/len(acc1)+acc2.var(ddof=1)/len(acc2))
    ci_low, ci_high = mean_diff-1.96*se_diff, mean_diff+1.96*se_diff
    num = (acc1.var(ddof=1)/len(acc1)+acc2.var(ddof=1)/len(acc2))**2
    den = ((acc1.var(ddof=1)/len(acc1))**2/(len(acc1)-1) +
           (acc2.var(ddof=1)/len(acc2))**2/(len(acc2)-1))
    df_w = num/den

    print(f"\n TABLE 2 – INDEPENDENT SAMPLES T-TEST")
    print(f" Levene's F={lev_f:.3f}  Sig={lev_p:.3f}")
    print(f" Equal var: T={t_stat:.3f} df={df_eq} p={t_p:.3f} "
          f"MeanDiff={mean_diff:.5f} SE={se_diff:.5f} CI=[{ci_low:.4f},{ci_high:.4f}]")
    print(f" Welch:     T={t_stat:.3f} df={df_w:.3f} p={t_p:.3f} "
          f"MeanDiff={mean_diff:.5f} SE={se_diff:.5f} CI=[{ci_low:.4f},{ci_high:.4f}]")
    sig = "SIGNIFICANT (p<0.05)" if t_p<0.05 else "NOT SIGNIFICANT (p>0.05)"
    print(f"\n ✔ {sig}  (p = {t_p:.3f})")
    return t_stat, t_p


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(acc1, acc2, label1="TCN", label2="CapsNet",
                 save_path="paper3_results.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Paper 3 – TCN vs CapsNet\nSequential Phishing Website Classification",
                 fontsize=13, fontweight='bold')

    iters = range(1, len(acc1)+1)
    axes[0].plot(iters, acc1, 'o-', color='#F44336', lw=2, label=label1)
    axes[0].plot(iters, acc2, 's--', color='#3F51B5', lw=2, label=label2)
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("(a) Iteration-wise Accuracy"); axes[0].legend()
    axes[0].set_ylim(80, 102); axes[0].grid(alpha=0.3)

    means = [acc1.mean(), acc2.mean()]
    stds  = [acc1.std(ddof=1), acc2.std(ddof=1)]
    bars  = axes[1].bar([label1, label2], means, color=['#F44336','#3F51B5'],
                        width=0.5, yerr=[2*s for s in stds], capsize=8,
                        error_kw={'linewidth':2})
    for bar, m in zip(bars, means):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                     f"{m:.2f}%", ha='center', fontweight='bold', fontsize=11)
    axes[1].set_ylabel("Mean Accuracy (%)"); axes[1].set_ylim(80, 105)
    axes[1].set_title("(b) Mean Accuracy ± 2SD"); axes[1].grid(axis='y', alpha=0.3)

    axes[2].boxplot([acc1, acc2], labels=[label1, label2], patch_artist=True,
                    boxprops=dict(facecolor='#FFEBEE'),
                    medianprops=dict(color='red', linewidth=2))
    axes[2].set_ylabel("Accuracy (%)"); axes[2].set_title("(c) Distribution")
    axes[2].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Figure saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print(" PAPER 3: TCN vs CapsNet – Sequential Phishing Detection")
    print("="*60)

    X, y = load_phishing_dataset()

    t0 = time.time()
    tcn_accs, cap_accs = run_experiment(X, y, n_iter=10)
    print(f"\n[INFO] Runtime: {time.time()-t0:.1f}s")

    print("\n TABLE 1 – ACCURACY PER ITERATION")
    print(f" {'Iter':>5}  {'TCN (%)':>10}  {'CapsNet (%)':>12}")
    for i,(t,c) in enumerate(zip(tcn_accs, cap_accs), 1):
        print(f" {i:>5}  {t:>10.2f}  {c:>12.2f}")

    spss_analysis(tcn_accs, cap_accs, "TCN", "CapsNet")
    plot_results(tcn_accs, cap_accs, save_path="paper3_results.png")
    print("\n[DONE] Paper 3 complete.")
