import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

def calculate_elbow(df_scaled, max_k=10):
    """
    Computes the Within-Cluster Sum of Squares (Inertia) for K-Means
    with different number of clusters.
    """
    inertias = []
    k_values = range(1, max_k + 1)
    
    for k in k_values:
        # Use random_state for reproducibility
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(df_scaled)
        inertias.append(kmeans.inertia_)
        
    return list(k_values), inertias

def calculate_silhouette_scores(df_scaled, max_k=10):
    """
    Computes silhouette scores for K-Means with different number of clusters.
    Silhouette score requires at least 2 clusters.
    """
    scores = {}
    k_values = range(2, max_k + 1)
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(df_scaled)
        score = silhouette_score(df_scaled, labels)
        scores[k] = score
        
    return scores

def train_kmeans(df_scaled, n_clusters=4):
    """
    Trains the final K-Means model with the chosen number of clusters.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=15)
    labels = kmeans.fit_predict(df_scaled)
    return kmeans, labels

def run_pca(df_scaled, n_components=2):
    """
    Performs PCA to reduce the scaled dataset dimensions.
    Returns a DataFrame containing the PCA components.
    """
    pca = PCA(n_components=n_components, random_state=42)
    pca_result = pca.fit_transform(df_scaled)
    
    cols = [f'PC{i+1}' for i in range(n_components)]
    df_pca = pd.DataFrame(data=pca_result, columns=cols)
    
    # Print variance explained
    explained_var = pca.explained_variance_ratio_
    print(f"PCA explained variance ratio: {explained_var} (Total: {sum(explained_var):.2%})")
    
    return df_pca, pca

def save_model(model, output_path='outputs'):
    """Saves the trained model to the output directory."""
    os.makedirs(output_path, exist_ok=True)
    file_path = os.path.join(output_path, 'trained_model.pkl')
    joblib.dump(model, file_path)
    print(f"Trained K-Means model saved to: {file_path}")
    return file_path
