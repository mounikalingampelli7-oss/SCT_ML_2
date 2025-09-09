# kmeans_customer_segmentation.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Load customer purchase data
# -----------------------------
# Example dataset: each row is a customer
# Replace this with your actual dataset (CSV, database, etc.)
data = {
    'CustomerID': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Annual_Income': [15000, 18000, 35000, 40000, 80000, 90000, 120000, 125000, 30000, 50000],
    'Spending_Score': [39, 81, 6, 77, 40, 76, 94, 3, 72, 14]  # hypothetical score
}
df = pd.DataFrame(data)

print("Sample Data:")
print(df)

# -----------------------------
# 2. Select features for clustering
# -----------------------------
X = df[['Annual_Income', 'Spending_Score']]

# Standardize the data (important for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 3. Find optimal number of clusters using Elbow Method
# -----------------------------
inertia = []
K = range(1, 11)  # test 1 to 10 clusters
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(K, inertia, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia (WCSS)')
plt.title('Elbow Method to find optimal k')
plt.show()

# -----------------------------
# 4. Apply K-Means with chosen number of clusters
# -----------------------------
# Let’s assume k=4 (choose based on the elbow curve)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print("\nClustered Data:")
print(df)

# -----------------------------
# 5. Visualize clusters
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(df['Annual_Income'], df['Spending_Score'], 
            c=df['Cluster'], cmap='viridis', s=100, alpha=0.6, edgecolors='k')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments (K-Means)')
plt.colorbar(label='Cluster')
plt.show()
