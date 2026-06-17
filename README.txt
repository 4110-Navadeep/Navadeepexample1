================================================================================
  IMPLEMENTATION CODE – 4 Research Papers on Phishing Website Detection
  Saveetha School of Engineering | SIMATS University
================================================================================

PAPER TITLES
─────────────────────────────────────────────────────────────────────────────
Paper 1: A Comparative Performance Analysis of Capsule Networks and
         Graph-Based Neural Architectures for Phishing Website Detection
         → paper1_capsnet_vs_graphnn.py

Paper 2: A Deep Structural Learning Framework for Phishing Website Detection
         Using Graph Attention Networks and Feature Interaction Modeling
         → paper2_gat_vs_fim.py

Paper 3: Evaluating Temporal Convolutional Networks and Capsule Networks for
         Sequential Feature Representation in Phishing Website Classification
         → paper3_tcn_vs_capsnet.py

Paper 4: A Transformer-Based Tabular Deep Learning Framework for Advanced
         Phishing Website Detection: A Comparative Study with Capsule Networks
         → paper4_transformer_vs_capsnet.py

DATASET
─────────────────────────────────────────────────────────────────────────────
All 4 papers share the SAME Kaggle dataset:

  Name    : Phishing Website Dataset
  Source  : https://www.kaggle.com/datasets/eswarchandt/phishing-website-detector
  Samples : 11,055
  Features: 30 (binary/ordinal: -1, 0, 1)
  Labels  : -1 = phishing,  1 = legitimate
  Format  : CSV (no header row)

  Download steps:
    1. Go to the Kaggle link above
    2. Click "Download" → save as  phishing.csv
    3. Place phishing.csv in the same folder as these .py files

  ⚠ If phishing.csv is not found, all scripts automatically generate a
    synthetic dataset of the same shape so you can test the code immediately.

INSTALLATION
─────────────────────────────────────────────────────────────────────────────
  pip install -r requirements.txt

  Required packages:
    numpy>=1.24    pandas>=1.5    scikit-learn>=1.2
    scipy>=1.10    matplotlib>=3.7

  No GPU required — all implementations use pure NumPy.

RUNNING
─────────────────────────────────────────────────────────────────────────────
  # With real dataset:
  python paper1_capsnet_vs_graphnn.py   --  (edit filepath in load_phishing_dataset)

  # Without dataset (auto-synthetic):
  python paper1_capsnet_vs_graphnn.py
  python paper2_gat_vs_fim.py
  python paper3_tcn_vs_capsnet.py
  python paper4_transformer_vs_capsnet.py

  Each script outputs:
    ✔  Table 1  – Accuracy per iteration (10 rows)
    ✔  Table 2  – Independent T-test (Levene + T + CI)
    ✔  Table 3  – Group statistics (N, Mean, SD, SE Mean)
    ✔  Figure 1 – Bar chart with ±2SD error bars (PNG)
    ✔  Iteration-wise line plot + Box plot (PNG)

USING THE REAL KAGGLE DATASET
─────────────────────────────────────────────────────────────────────────────
  In any script, change:
    X, y = load_phishing_dataset()
  to:
    X, y = load_phishing_dataset("phishing.csv")

ARCHITECTURE OVERVIEW
─────────────────────────────────────────────────────────────────────────────
  Paper 1 – CapsuleNetwork vs GraphBasedNN
    CapsNet : Input(30) → Encoder → PrimaryCapsules(12×8) → ClassCaps(2×16)
              Dynamic routing (3 iterations) → Margin loss
    GraphNN : Input(30) → FC(64) → FC(32) → Softmax(2)
              Feature-correlation adjacency + GCN-style propagation

  Paper 2 – GraphAttentionNetwork vs FeatureInteractionModel
    GAT     : Input(30) → Multi-head attention (2 heads, 16-dim)
              → Aggregate → FC(64) → Softmax(2)
    FIM     : Input(30) → Cross Network (3 layers, explicit interactions)
              + Deep Network (64→32) → Concat → Softmax(2)
              [Deep & Cross Network style]

  Paper 3 – TemporalConvNetwork vs CapsuleNetwork
    TCN     : Input(30 as seq) → Dilated Conv blocks (dilation 1,2,4,8)
              + Residual connections → Global AvgPool → FC(64) → Softmax(2)
    CapsNet : Same as Paper 1

  Paper 4 – FTTransformer vs CapsuleNetwork
    FT-Transformer:
              Input(30) → Feature Tokenizer (each feature → 32-dim token)
              → Prepend [CLS] → 2× Transformer Encoder
                (MultiHead Self-Attention (4 heads) + LayerNorm + FFN)
              → Extract [CLS] → FC(32) → Softmax(2)
    CapsNet : Same as Paper 1

STATISTICAL ANALYSIS (SPSS-equivalent)
─────────────────────────────────────────────────────────────────────────────
  Each script runs scipy.stats equivalents of IBM SPSS v26:
    • Levene's Test for Equality of Variances  (F, Sig)
    • Independent Samples T-test               (T, df, Sig 2-tailed)
    • Mean Difference + Std Error Difference
    • 95% Confidence Interval (Lower, Upper)
    • Both "Equal variance assumed" and "Welch" (unequal variance) variants

OUTPUT FILES GENERATED
─────────────────────────────────────────────────────────────────────────────
  paper1_results.png    – Paper 1 figures (line + bar + box)
  paper2_results.png    – Paper 2 figures
  paper3_results.png    – Paper 3 figures
  paper4_results.png    – Paper 4 figures
  paper4_attention.png  – Transformer attention weight heatmap (Paper 4 only)

================================================================================
