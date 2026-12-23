import numpy as np

def assign_clusters(X, centroids):
    """Vector chỉ số tâm gần nhất, hòa chọn tâm đầu."""
    raise NotImplementedError('TODO assign_clusters')

def update_centroids(X, labels, old_centroids):
    """Trung bình từng nhóm. Giữ tâm cũ khi rỗng."""
    raise NotImplementedError('TODO update_centroids')

def compute_wcss(X, labels, centroids):
    """Tổng bình phương khoảng cách tới tâm được gán."""
    raise NotImplementedError('TODO compute_wcss')

def kmeans_manual(X, initial_centroids, max_iter=100):
    if max_iter < 1:
        raise ValueError
    c = np.asarray(initial_centroids, float)
    for _ in range(max_iter):
        y = assign_clusters(X, c)
        new = update_centroids(X, y, c)
        if np.allclose(new, c):
            break
        c = new
    return (assign_clusters(X, c), c)