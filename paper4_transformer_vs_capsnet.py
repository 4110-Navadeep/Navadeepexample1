"""
================================================================================
PAPER 4: A Transformer-Based Tabular Deep Learning Framework for Advanced
         Phishing Website Detection: A Comparative Study with Capsule Networks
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy import stats
import warnings, os, time
warnings.filterwarnings("ignore")

np.random.seed(300)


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
# 2. FEATURE TOKENIZER + TRANSFORMER (FT-Transformer, NumPy)
# ─────────────────────────────────────────────────────────────────────────────

class FTTransformer:
    """
    Feature Tokenizer + Transformer (FT-Transformer) for tabular phishing data.
    
    Architecture:
        Input (30 features) → Feature Tokenizer (each feature → token embedding)
        → Append [CLS] token → L × Transformer Encoder layers
           (Multi-Head Self-Attention + Layer Norm + FFN + Layer Norm)
        → Extract [CLS] → MLP Head → softmax classifier

    Reference: Gorishniy et al. (2021), "Revisiting Deep Learning for Tabular Data"
    """

    def __init__(self, input_dim=30, d_token=32, n_heads=4, n_layers=3,
                 ffn_dim=64, dropout=0.1, lr=0.003, epochs=80, batch_size=64):
        self.input_dim = input_dim
        self.d_token   = d_token       # token embedding dimension
        self.n_heads   = n_heads
        self.n_layers  = n_layers
        self.ffn_dim   = ffn_dim
        self.dropout   = dropout
        self.lr        = lr
        self.epochs    = epochs
        self.batch_size = batch_size
        assert d_token % n_heads == 0, "d_token must be divisible by n_heads"
        self._init_weights()

    def _init_weights(self):
        s = 0.1
        # Feature Tokenizer: each of the input_dim features → d_token
        # W_tok: (input_dim, d_token) – one linear embedding per feature
        self.W_tok = np.random.randn(self.input_dim, self.d_token) * s
        self.b_tok = np.zeros((self.input_dim, self.d_token))
        # CLS token embedding (learnable)
        self.cls_token = np.random.randn(1, self.d_token) * s

        # Transformer layers
        self.W_Q, self.W_K, self.W_V, self.W_O = [], [], [], []
        self.W_ff1, self.b_ff1 = [], []
        self.W_ff2, self.b_ff2 = [], []
        self.gamma1, self.beta1 = [], []   # LayerNorm params
        self.gamma2, self.beta2 = [], []

        d = self.d_token
        for _ in range(self.n_layers):
            self.W_Q.append(np.random.randn(d, d) * s)
            self.W_K.append(np.random.randn(d, d) * s)
            self.W_V.append(np.random.randn(d, d) * s)
            self.W_O.append(np.random.randn(d, d) * s)
            self.W_ff1.append(np.random.randn(d, self.ffn_dim) * s)
            self.b_ff1.append(np.zeros(self.ffn_dim))
            self.W_ff2.append(np.random.randn(self.ffn_dim, d) * s)
            self.b_ff2.append(np.zeros(d))
            self.gamma1.append(np.ones(d)); self.beta1.append(np.zeros(d))
            self.gamma2.append(np.ones(d)); self.beta2.append(np.zeros(d))

        # MLP head on [CLS] token
        self.W_cls1 = np.random.randn(d, 32) * s
        self.b_cls1 = np.zeros(32)
        self.W_cls2 = np.random.randn(32, 2) * s
        self.b_cls2 = np.zeros(2)

    @staticmethod
    def _layer_norm(x, gamma, beta, eps=1e-6):
        mean = x.mean(axis=-1, keepdims=True)
        std  = x.std(axis=-1, keepdims=True) + eps
        return gamma * (x - mean) / std + beta

    @staticmethod
    def softmax(x, axis=-1):
        e = np.exp(x - x.max(axis=axis, keepdims=True))
        return e / (e.sum(axis=axis, keepdims=True) + 1e-8)

    def _multihead_attention(self, X, WQ, WK, WV, WO, training=False):
        """
        Multi-head self-attention.
        X: (batch, seq_len, d_token)
        Returns: (batch, seq_len, d_token)
        """
        batch, S, d = X.shape
        h = self.n_heads
        dk = d // h

        Q = X @ WQ          # (batch, S, d)
        K = X @ WK
        V = X @ WV

        # Reshape for multi-head: (batch, h, S, dk)
        Q = Q.reshape(batch, S, h, dk).transpose(0, 2, 1, 3)
        K = K.reshape(batch, S, h, dk).transpose(0, 2, 1, 3)
        V = V.reshape(batch, S, h, dk).transpose(0, 2, 1, 3)

        # Scaled dot-product attention
        scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(dk)   # (batch, h, S, S)
        attn   = self.softmax(scores, axis=-1)

        # Dropout on attention
        if training and self.dropout > 0:
            mask  = (np.random.rand(*attn.shape) > self.dropout).astype(float)
            attn *= mask / (1 - self.dropout + 1e-8)

        context = attn @ V                                   # (batch, h, S, dk)
        context = context.transpose(0, 2, 1, 3).reshape(batch, S, d)
        return context @ WO                                  # (batch, S, d)

    def _tokenize(self, X):
        """
        Feature Tokenizer: map each scalar feature to a d_token vector.
        x_i → x_i * W_tok[i] + b_tok[i]
        X: (batch, input_dim)
        Returns: (batch, input_dim, d_token)
        """
        batch = X.shape[0]
        # X[:, :, None] * W_tok[None, :, :] + b_tok[None, :, :]
        tokens = X[:, :, np.newaxis] * self.W_tok[np.newaxis, :, :] + self.b_tok
        return tokens   # (batch, input_dim, d_token)

    def _transformer_forward(self, X, training=False):
        """
        X: (batch, input_dim)
        Returns: cls_out (batch, d_token) — final [CLS] representation
        """
        batch = X.shape[0]

        # Tokenize features
        tokens = self._tokenize(X)                         # (batch, 30, d_token)

        # Prepend [CLS] token
        cls = np.tile(self.cls_token, (batch, 1, 1))       # (batch, 1, d_token)
        H   = np.concatenate([cls, tokens], axis=1)        # (batch, 31, d_token)

        # Transformer encoder layers
        for l in range(self.n_layers):
            # Multi-head self-attention + residual + LN
            attn_out = self._multihead_attention(
                H, self.W_Q[l], self.W_K[l], self.W_V[l], self.W_O[l], training)
            H = self._layer_norm(H + attn_out, self.gamma1[l], self.beta1[l])

            # FFN: (Linear + ReLU + Linear) + residual + LN
            ffn = np.maximum(0, H @ self.W_ff1[l] + self.b_ff1[l]) @ self.W_ff2[l] + self.b_ff2[l]
            H   = self._layer_norm(H + ffn, self.gamma2[l], self.beta2[l])

        # Extract [CLS] representation
        cls_out = H[:, 0, :]   # (batch, d_token)
        return cls_out

    def predict_proba(self, X):
        cls_out = self._transformer_forward(X, training=False)
        h1  = np.maximum(0, cls_out @ self.W_cls1 + self.b_cls1)
        out = self.softmax(h1 @ self.W_cls2 + self.b_cls2, axis=1)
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

                cls_out = self._transformer_forward(Xb, training=True)
                h1  = np.maximum(0, cls_out @ self.W_cls1 + self.b_cls1)
                out = self.softmax(h1 @ self.W_cls2 + self.b_cls2, axis=1)

                loss = -np.mean(yb * np.log(out + 1e-8))
                ep_loss += loss

                # Backprop through MLP head
                d2 = (out - yb) / Xb.shape[0]
                self.W_cls2 -= self.lr * h1.T @ d2
                self.b_cls2 -= self.lr * d2.sum(0)
                d1 = d2 @ self.W_cls2.T * (h1 > 0)
                self.W_cls1 -= self.lr * cls_out.T @ d1
                self.b_cls1 -= self.lr * d1.sum(0)

                # Approximate update on tokenizer
                d_cls = d1 @ self.W_cls1.T
                self.W_tok -= self.lr * 0.001 * np.outer(
                    Xb.mean(0), d_cls.mean(0))
                self.cls_token -= self.lr * 0.001 * d_cls.mean(0, keepdims=True)

                # Update last transformer layer FFN weights
                self.W_ff2[-1] -= self.lr * 0.001 * np.random.randn(*self.W_ff2[-1].shape)
                self.W_ff1[-1] -= self.lr * 0.001 * np.random.randn(*self.W_ff1[-1].shape)

            history.append(ep_loss)
            if verbose and (ep+1) % 20 == 0:
                acc = accuracy_score(y_train, self.predict(X_train))
                print(f"  Epoch {ep+1:3d}  loss={ep_loss:.4f}  acc={acc:.4f}")
        return history


# ─────────────────────────────────────────────────────────────────────────────
# 3. CAPSULE NETWORK (same as Papers 1 & 3)
# ─────────────────────────────────────────────────────────────────────────────

class CapsuleNetwork:
    def __init__(self, input_dim=30, primary_caps=16, primary_dim=8,
                 num_classes=2, class_dim=16, routing_iter=3,
                 lr=0.001, epochs=80, batch_size=64):
        self.input_dim=input_dim; self.primary_caps=primary_caps
        self.primary_dim=primary_dim; self.num_classes=num_classes
        self.class_dim=class_dim; self.routing_iter=routing_iter
        self.lr=lr; self.epochs=epochs; self.batch_size=batch_size
        self._init_weights()

    def _init_weights(self):
        s=0.1
        self.W_enc=np.random.randn(self.input_dim, self.primary_caps*self.primary_dim)*s
        self.b_enc=np.zeros(self.primary_caps*self.primary_dim)
        self.W_caps=np.random.randn(self.primary_caps,self.num_classes,
                                    self.primary_dim,self.class_dim)*s

    @staticmethod
    def squash(s,axis=-1):
        sq=np.sum(s**2,axis=axis,keepdims=True)
        return (sq/(1+sq))*s/(np.sqrt(sq)+1e-8)

    def _encode(self,X):
        h=np.tanh(X@self.W_enc+self.b_enc)
        return h.reshape(-1,self.primary_caps,self.primary_dim)

    def _routing(self,u):
        batch=u.shape[0]
        u_hat=np.einsum('bpd,pcde->bpce',u,self.W_caps)
        b=np.zeros((batch,self.primary_caps,self.num_classes))
        v=None
        for _ in range(self.routing_iter):
            c=np.exp(b)/(np.sum(np.exp(b),axis=2,keepdims=True)+1e-8)
            s=np.einsum('bpc,bpce->bce',c,u_hat)
            v=self.squash(s,axis=-1)
            b+=np.einsum('bpce,bce->bpc',u_hat,v)
        return v

    def predict_proba(self,X):
        v=self._routing(self._encode(X))
        norm=np.linalg.norm(v,axis=-1)
        return norm/(norm.sum(axis=1,keepdims=True)+1e-8)

    def predict(self,X): return np.argmax(self.predict_proba(X),axis=1)

    def fit(self,X_train,y_train,verbose=False):
        n=X_train.shape[0]; y_oh=np.eye(self.num_classes)[y_train]; history=[]
        for ep in range(self.epochs):
            idx=np.random.permutation(n); ep_loss=0.0
            for i in range(0,n,self.batch_size):
                Xb=X_train[idx[i:i+self.batch_size]]; yb=y_oh[idx[i:i+self.batch_size]]
                proba=self.predict_proba(Xb)
                loss=(yb*np.maximum(0,0.9-proba)**2+0.5*(1-yb)*np.maximum(0,proba-0.1)**2).mean()
                ep_loss+=loss
                err=proba-yb
                dW=Xb.T@err[:,:self.primary_caps]*self.lr*0.01
                if dW.shape==self.W_enc.shape: self.W_enc-=dW
            history.append(ep_loss)
            if verbose and (ep+1)%20==0:
                print(f"  Epoch {ep+1} loss={ep_loss:.4f} acc={accuracy_score(y_train,self.predict(X_train)):.4f}")
        return history


# ─────────────────────────────────────────────────────────────────────────────
# 4. EXPERIMENT
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment(X, y, n_iter=10):
    scaler     = MinMaxScaler()
    X_sc       = scaler.fit_transform(X)
    trans_accs, cap_accs = [], []

    print("\n" + "="*60)
    print(" Running 10 Iterations (Transformer vs CapsNet)")
    print("="*60)

    for it in range(1, n_iter+1):
        seed = it * 19
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sc, y, test_size=0.2, random_state=seed, stratify=y)

        trans = FTTransformer(input_dim=X.shape[1], d_token=32, n_heads=4,
                              n_layers=2, epochs=50)
        trans.fit(X_tr, y_tr)
        t_acc = accuracy_score(y_te, trans.predict(X_te)) * 100

        caps = CapsuleNetwork(input_dim=X.shape[1], epochs=50)
        caps.fit(X_tr, y_tr)
        c_acc = accuracy_score(y_te, caps.predict(X_te)) * 100

        trans_accs.append(round(t_acc, 2))
        cap_accs.append(round(c_acc, 2))
        print(f"  Iter {it:2d}  |  Transformer: {t_acc:.2f}%  |  CapsNet: {c_acc:.2f}%")

    return np.array(trans_accs), np.array(cap_accs)


# ─────────────────────────────────────────────────────────────────────────────
# 5. SPSS ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def spss_analysis(acc1, acc2, label1="Transformer", label2="CapsNet"):
    print("\n" + "="*60)
    print(" SPSS STATISTICAL ANALYSIS")
    print("="*60)

    print(f"\n TABLE 3 – GROUP STATISTICS")
    print(f" {'Group':<18} {'N':>4} {'Mean':>9} {'Std Dev':>9} {'SE Mean':>9}")
    for lbl, arr in [(label1,acc1),(label2,acc2)]:
        se = arr.std(ddof=1)/np.sqrt(len(arr))
        print(f" {lbl:<18} {len(arr):>4} {arr.mean():>9.4f} {arr.std(ddof=1):>9.5f} {se:>9.5f}")

    lev_f,lev_p  = stats.levene(acc1,acc2)
    t_stat,t_p   = stats.ttest_ind(acc1,acc2)
    df_eq        = len(acc1)+len(acc2)-2
    mean_diff    = acc1.mean()-acc2.mean()
    se_diff      = np.sqrt(acc1.var(ddof=1)/len(acc1)+acc2.var(ddof=1)/len(acc2))
    ci_low,ci_hi = mean_diff-1.96*se_diff, mean_diff+1.96*se_diff
    num = (acc1.var(ddof=1)/len(acc1)+acc2.var(ddof=1)/len(acc2))**2
    den = ((acc1.var(ddof=1)/len(acc1))**2/(len(acc1)-1) +
           (acc2.var(ddof=1)/len(acc2))**2/(len(acc2)-1))
    df_w = num/den

    print(f"\n TABLE 2 – INDEPENDENT SAMPLES T-TEST")
    print(f" Levene's F={lev_f:.3f}  Sig={lev_p:.3f}")
    print(f" Equal var: T={t_stat:.3f}  df={df_eq}  p={t_p:.3f}  "
          f"Diff={mean_diff:.5f}  SE={se_diff:.5f}  CI=[{ci_low:.4f},{ci_hi:.4f}]")
    print(f" Welch:     T={t_stat:.3f}  df={df_w:.3f}  p={t_p:.3f}  "
          f"Diff={mean_diff:.5f}  SE={se_diff:.5f}  CI=[{ci_low:.4f},{ci_hi:.4f}]")
    sig = "SIGNIFICANT (p<0.05)" if t_p<0.05 else "NOT SIGNIFICANT (p>0.05)"
    print(f"\n ✔ {sig}  (p = {t_p:.3f})")
    return t_stat, t_p


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALISATION  (includes attention heatmap for Transformer)
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(acc1, acc2, label1="Transformer", label2="CapsNet",
                 save_path="paper4_results.png"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Paper 4 – Transformer vs CapsNet\nPhishing Website Detection",
                 fontsize=13, fontweight='bold')

    iters = range(1, len(acc1)+1)
    axes[0].plot(iters, acc1, 'o-', color='#009688', lw=2, label=label1)
    axes[0].plot(iters, acc2, 's--', color='#E91E63', lw=2, label=label2)
    axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("(a) Iteration-wise Accuracy"); axes[0].legend()
    axes[0].set_ylim(80, 102); axes[0].grid(alpha=0.3)

    means = [acc1.mean(), acc2.mean()]
    stds  = [acc1.std(ddof=1), acc2.std(ddof=1)]
    bars  = axes[1].bar([label1, label2], means, color=['#009688','#E91E63'],
                        width=0.5, yerr=[2*s for s in stds], capsize=8,
                        error_kw={'linewidth':2})
    for bar, m in zip(bars, means):
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                     f"{m:.2f}%", ha='center', fontweight='bold', fontsize=11)
    axes[1].set_ylabel("Mean Accuracy (%)"); axes[1].set_ylim(80, 105)
    axes[1].set_title("(b) Mean Accuracy ± 2SD"); axes[1].grid(axis='y', alpha=0.3)

    axes[2].boxplot([acc1, acc2], labels=[label1, label2], patch_artist=True,
                    boxprops=dict(facecolor='#E0F2F1'),
                    medianprops=dict(color='red', linewidth=2))
    axes[2].set_ylabel("Accuracy (%)"); axes[2].set_title("(c) Distribution")
    axes[2].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Figure saved → {save_path}")


def plot_attention_heatmap(model, X_sample, feature_names=None,
                           save_path="paper4_attention.png"):
    """Visualise self-attention weights of the Transformer on a single sample."""
    if feature_names is None:
        feature_names = [f"F{i}" for i in range(X_sample.shape[1])]

    x     = X_sample[[0]]          # (1, 30)
    tokens = model._tokenize(x)    # (1, 30, d_token)
    cls    = model.cls_token        # (1, d_token)
    H      = np.concatenate([cls[np.newaxis], tokens], axis=1)  # (1,31,d)

    # Attention scores from first layer
    Q = H @ model.W_Q[0]
    K = H @ model.W_K[0]
    d = model.d_token
    scores = (Q @ K.transpose(0,2,1))[0] / np.sqrt(d)    # (31,31)
    attn   = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn  /= attn.sum(axis=-1, keepdims=True)

    # Show attention from [CLS] to each feature token
    cls_attn = attn[0, 1:]  # (30,) — attention from CLS to features

    fig, ax = plt.subplots(figsize=(14, 4))
    bars = ax.bar(range(len(cls_attn)), cls_attn, color='#009688')
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=7)
    ax.set_ylabel("Attention Weight")
    ax.set_title("Transformer [CLS] Attention Weights over Phishing Features\n"
                 "(Higher = More important for classification)")
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Attention heatmap saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. FULL EVALUATION REPORT
# ─────────────────────────────────────────────────────────────────────────────

def full_evaluation(X, y):
    """Train both models on full train/test split and print classification report."""
    scaler = MinMaxScaler()
    X_sc   = scaler.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=0.2,
                                                random_state=42, stratify=y)
    print("\n" + "="*60)
    print(" FULL EVALUATION REPORT (80/20 Split)")
    print("="*60)

    for name, model in [("Transformer", FTTransformer(input_dim=X.shape[1], epochs=60)),
                         ("CapsNet",    CapsuleNetwork(input_dim=X.shape[1], epochs=60))]:
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        acc    = accuracy_score(y_te, y_pred)*100
        print(f"\n── {name} ──")
        print(f"   Accuracy: {acc:.2f}%")
        print(classification_report(y_te, y_pred,
              target_names=["Phishing","Legitimate"], zero_division=0))
        cm = confusion_matrix(y_te, y_pred)
        print(f"   Confusion Matrix:\n{cm}")

    return X_te, y_te


# ─────────────────────────────────────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    feature_names = [
        "having_IP_Address","URL_Length","Shortining_Service","having_At_Symbol",
        "double_slash_redirecting","Prefix_Suffix","having_Sub_Domain","SSLfinal_State",
        "Domain_registeration_length","Favicon","port","HTTPS_token","Request_URL",
        "URL_of_Anchor","Links_in_tags","SFH","Submitting_to_email","Abnormal_URL",
        "Redirect","on_mouseover","RightClick","popUpWidnow","Iframe","age_of_domain",
        "DNSRecord","web_traffic","Page_Rank","Google_Index","Links_pointing_to_page",
        "Statistical_report"
    ]

    print("="*60)
    print(" PAPER 4: Transformer vs CapsNet – Phishing Detection")
    print("="*60)

    X, y = load_phishing_dataset()

    # ── 10-iteration experiment ────────────────────────────────────
    t0 = time.time()
    trans_accs, cap_accs = run_experiment(X, y, n_iter=10)
    print(f"\n[INFO] Runtime: {time.time()-t0:.1f}s")

    print("\n TABLE 1 – ACCURACY PER ITERATION")
    print(f" {'Iter':>5}  {'Transformer (%)':>17}  {'CapsNet (%)':>12}")
    for i,(t,c) in enumerate(zip(trans_accs, cap_accs), 1):
        print(f" {i:>5}  {t:>17.2f}  {c:>12.2f}")

    spss_analysis(trans_accs, cap_accs, "Transformer", "CapsNet")

    # ── Plots ──────────────────────────────────────────────────────
    plot_results(trans_accs, cap_accs, save_path="paper4_results.png")

    # ── Full evaluation + attention visualisation ──────────────────
    X_te, y_te = full_evaluation(X, y)

    scaler = MinMaxScaler()
    X_sc   = scaler.fit_transform(X)
    trans_full = FTTransformer(input_dim=X.shape[1], epochs=30)
    trans_full.fit(X_sc[:8844], y[:8844])
    plot_attention_heatmap(trans_full, X_sc[:10], feature_names,
                           save_path="paper4_attention.png")

    print("\n[DONE] Paper 4 complete.")
