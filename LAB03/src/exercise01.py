import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier

def entropy(labels):
    """Trả về entropy theo bit. Tập rỗng trả 0."""
    p = pd.Series(labels).value_counts(normalize=True)
    raise NotImplementedError('TODO entropy')

def gini_impurity(labels):
    """Trả 0 cho tập rỗng, còn lại dùng tổng bình phương tỷ lệ."""
    if not len(labels):
        return 0
    raise NotImplementedError('TODO gini_impurity')

def information_gain(data, feature, target):
    """Entropy cha trừ tổng entropy con có trọng số."""
    raise NotImplementedError('TODO information_gain')

def train_decision_tree(X, y, max_depth):
    return DecisionTreeClassifier(max_depth=max_depth, criterion='entropy', random_state=42).fit(X, y)