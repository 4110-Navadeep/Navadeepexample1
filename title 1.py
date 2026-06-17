# ============================================
# 1. IMPORT LIBRARIES
# ============================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy.stats import ttest_ind

import tensorflow as tf
from tensorflow.keras import layers, models

# ============================================
# 2. LOAD DATASET
# ============================================
from google.colab import files
uploaded = files.upload()

df = pd.read_csv(list(uploaded.keys())[0])

print("Dataset Shape:", df.shape)
print(df.head())

# ============================================
# 3. DATA PREPROCESSING
# ============================================

# Assume last column is target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Convert to numeric if needed
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(0)

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ============================================
# 4. CAPSULE NETWORK (SIMPLIFIED)
# ============================================
def build_capsule_model(input_dim):
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.Dense(64, activation='relu'),
        layers.Reshape((8, 8)),  # simulate capsules
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# ============================================
# 5. GNN (SIMPLIFIED USING DENSE AS PROXY)
# ============================================
def build_gnn_model(input_dim):
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# ============================================
# 6. RUN 10 ITERATIONS
# ============================================
caps_acc = []
gnn_acc = []

for i in range(10):
    print(f"\nIteration {i+1}")

    # Capsule Model
    caps_model = build_capsule_model(X_train.shape[1])
    caps_model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)
    y_pred_caps = (caps_model.predict(X_test) > 0.5).astype(int)
    acc_caps = accuracy_score(y_test, y_pred_caps)
    caps_acc.append(acc_caps)

    # GNN Model
    gnn_model = build_gnn_model(X_train.shape[1])
    gnn_model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)
    y_pred_gnn = (gnn_model.predict(X_test) > 0.5).astype(int)
    acc_gnn = accuracy_score(y_test, y_pred_gnn)
    gnn_acc.append(acc_gnn)

# ============================================
# 7. RESULTS
# ============================================
print("\nCapsule Accuracies:", caps_acc)
print("GNN Accuracies:", gnn_acc)

print("\nMean Accuracy:")
print("CapsNet:", np.mean(caps_acc))
print("GNN:", np.mean(gnn_acc))

# ============================================
# 8. STATISTICAL TEST (SPSS STYLE)
# ============================================
t_stat, p_value = ttest_ind(caps_acc, gnn_acc)

print("\nT-Test Results:")
print("T-Statistic:", t_stat)
print("P-Value:", p_value)

if p_value < 0.05:
    print("Significant Difference (Reject Null Hypothesis)")
else:
    print("No Significant Difference")

# ============================================
# 9. BAR GRAPH (SORTED)
# ============================================
labels = ['CapsNet', 'GNN']
means = [np.mean(caps_acc), np.mean(gnn_acc)]

# Sort descending (SPSS style)
sorted_data = sorted(zip(labels, means), key=lambda x: x[1], reverse=True)
labels_sorted, means_sorted = zip(*sorted_data)

plt.figure()
plt.bar(labels_sorted, means_sorted)
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.title("Model Comparison (Sorted)")
plt.show()
