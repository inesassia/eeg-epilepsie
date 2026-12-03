"""Modèles comparés.

Les trois modèles de 2022 (SVM linéaire, K-NN, K-means) sont repris, avec deux corrections :
- K-NN : le nombre de voisins est choisi par validation croisée interne (en 2022, k variait avec la graine).
- K-means : les clusters n'ont pas d'étiquette ; on associe chaque cluster à la classe majoritaire de
  l'apprentissage (en 2022, l'association était laissée au hasard, d'où des scores proches de 50 %).
On ajoute des modèles plus récents : SVM à noyau RBF, forêt aléatoire et gradient boosting.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class KMeansEtiquete(ClassifierMixin, BaseEstimator):
    """K-means non supervisé, dont chaque cluster reçoit la classe majoritaire observée à l'apprentissage."""

    def __init__(self, n_clusters: int = 2, random_state: int = 0):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, x, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.kmeans_ = KMeans(self.n_clusters, n_init=10, random_state=self.random_state).fit(x)
        self.etiquettes_ = np.array(
            [np.bincount(np.searchsorted(self.classes_, y[self.kmeans_.labels_ == k]),
                         minlength=len(self.classes_)).argmax()
             if np.any(self.kmeans_.labels_ == k) else 0
             for k in range(self.n_clusters)]
        )
        return self

    def predict(self, x):
        return self.classes_[self.etiquettes_[self.kmeans_.predict(x)]]

    def predict_proba(self, x):
        # Score continu pour la courbe ROC : distance relative aux centres associés à chaque classe.
        d = self.kmeans_.transform(x)
        proba = np.zeros((len(x), len(self.classes_)))
        for c in range(len(self.classes_)):
            centres = self.etiquettes_ == c
            proba[:, c] = 1 / (d[:, centres].min(1) + 1e-9) if centres.any() else 0
        return proba / proba.sum(1, keepdims=True)


def _knn():
    return GridSearchCV(
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15]},
        cv=StratifiedKFold(3, shuffle=True, random_state=0),
    )


MODELES = {
    "svm_lineaire": lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", random_state=0)),
    "knn": _knn,
    "kmeans": lambda: make_pipeline(StandardScaler(), KMeansEtiquete()),
    "svm_rbf": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, random_state=0)),
    "foret_aleatoire": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=0),
}

MODELES_2022 = ("svm_lineaire", "knn", "kmeans")
