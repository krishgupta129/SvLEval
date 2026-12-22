"""The built-in classification algorithms supported by SvLEval v1.0.0."""

from collections import OrderedDict
from typing import Optional

from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


# The dense flag identifies estimators that require dense feature matrices.
MODEL_NAMES = (
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Extra Trees",
    "K-Nearest Neighbors",
    "Support Vector Machine",
    "Linear SVM",
    "Gaussian Naive Bayes",
    "Bernoulli Naive Bayes",
    "AdaBoost",
    "Gradient Boosting",
    "Hist Gradient Boosting",
    "Linear Discriminant Analysis",
    "Quadratic Discriminant Analysis",
    "Multi-layer Perceptron",
)


def build_classifier_registry(random_state: Optional[int] = 42):
    """Return a fresh, ordered registry of all 15 classifier estimators.

    Each call returns new estimator instances so models never share fitted state.
    """
    return OrderedDict([
        ("Logistic Regression", (LogisticRegression(max_iter=2000, random_state=random_state), False)),
        ("Decision Tree", (DecisionTreeClassifier(random_state=random_state), False)),
        ("Random Forest", (RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1), False)),
        ("Extra Trees", (ExtraTreesClassifier(n_estimators=200, random_state=random_state, n_jobs=-1), False)),
        ("K-Nearest Neighbors", (KNeighborsClassifier(n_neighbors=5), False)),
        ("Support Vector Machine", (SVC(probability=True, random_state=random_state), False)),
        ("Linear SVM", (LinearSVC(random_state=random_state, max_iter=5000), False)),
        ("Gaussian Naive Bayes", (GaussianNB(), True)),
        ("Bernoulli Naive Bayes", (BernoulliNB(), False)),
        ("AdaBoost", (AdaBoostClassifier(random_state=random_state), True)),
        ("Gradient Boosting", (GradientBoostingClassifier(random_state=random_state), True)),
        ("Hist Gradient Boosting", (HistGradientBoostingClassifier(random_state=random_state), True)),
        ("Linear Discriminant Analysis", (LinearDiscriminantAnalysis(), True)),
        ("Quadratic Discriminant Analysis", (QuadraticDiscriminantAnalysis(reg_param=0.1), True)),
        ("Multi-layer Perceptron", (MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=random_state), False)),
    ])
