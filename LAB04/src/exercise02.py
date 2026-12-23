
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def fit_kmeans(X, k, random_state=42):
    """Tra doi tuong KMeans da fit, n_init=10."""
    model = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10
    )
    model.fit(X)
    return model


def evaluate_clusters(X, labels):
    """Tra diem silhouette trung binh."""
    X = np.asarray(X)
    labels = np.asarray(labels)

    if len(np.unique(labels)) < 2:
        return 0.0

    return float(silhouette_score(X, labels))


def summarize_clusters(data, labels):
    """DataFrame trung binh theo Cluster, loai Customer_ID."""
    df = data.copy()

    df['Cluster'] = np.asarray(labels)

    df = df.drop(
        columns=['Customer_ID'],
        errors='ignore'
    )

    result = df.groupby('Cluster').mean(numeric_only=True)

    return result
