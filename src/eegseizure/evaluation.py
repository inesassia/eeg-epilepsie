"""Protocoles d'évaluation.

- `protocole_2022` reproduit fidèlement l'évaluation du rapport de 2022 : signaux concaténés, fenêtres de
  1000 échantillons, découpage aléatoire 67/33 répété 100 fois. Les fenêtres d'un même enregistrement
  peuvent se retrouver à la fois en apprentissage et en test, ce qui rend les scores optimistes.
- `protocole_2026` découpe chaque enregistrement en fenêtres sans chevauchement et sépare les
  enregistrements entre apprentissage et test (validation croisée stratifiée par groupes, 5 plis,
  répétée 3 fois). Aucun enregistrement n'est vu à la fois en apprentissage et en test.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import fenetres
from .features import JEUX, attributs_2022
from .models import MODELES

TACHES = {
    "A-E": ("A", "E"),
    "B-E": ("B", "E"),
    "C-E": ("C", "E"),
    "D-E": ("D", "E"),
    "ABCD-E": ("ABCD", "E"),
}
"""Tâches binaires : (ensembles « sans crise », ensembles « crise »)."""

# Résultats publiés dans le rapport de 2022 (tableaux 3.1 à 3.3, moyenne sur 100 itérations).
RAPPORT_2022 = {
    ("svm_lineaire", "A-E"): (0.999, 0.998, 1.0),
    ("svm_lineaire", "B-E"): (0.978, 0.958, 0.998),
    ("svm_lineaire", "C-E"): (0.983, 0.981, 0.985),
    ("svm_lineaire", "D-E"): (0.952, 0.944, 0.959),
    ("knn", "A-E"): (0.929, 0.862, 0.997),
    ("knn", "B-E"): (0.912, 0.826, 0.998),
    ("knn", "C-E"): (0.910, 0.822, 0.998),
    ("knn", "D-E"): (0.911, 0.861, 0.961),
    ("kmeans", "A-E"): (0.563, 0.487, 0.64),
    ("kmeans", "B-E"): (0.573, 0.487, 0.66),
    ("kmeans", "C-E"): (0.552, 0.495, 0.61),
    ("kmeans", "D-E"): (0.557, 0.488, 0.625),
}


def metriques(y_vrai, y_pred, score=None) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred, labels=[0, 1]).ravel()
    m = {
        "exactitude": (tp + tn) / (tp + tn + fp + fn),
        "exactitude_equilibree": balanced_accuracy_score(y_vrai, y_pred),
        "sensibilite": tp / (tp + fn) if tp + fn else np.nan,
        "specificite": tn / (tn + fp) if tn + fp else np.nan,
    }
    m["auc"] = roc_auc_score(y_vrai, score) if score is not None and len(np.unique(y_vrai)) == 2 else np.nan
    return m


def _score(modele, x):
    if hasattr(modele, "predict_proba"):
        return modele.predict_proba(x)[:, 1]
    return modele.decision_function(x)


# --- Protocole 2022 ------------------------------------------------------------------------------

def _segmentation_2022(signal: np.ndarray) -> list[np.ndarray]:
    """Copie de la fonction `segmentation` de 2022.

    Particularité conservée : la première fenêtre fait 1000 échantillons, les suivantes 999
    (un échantillon est sauté entre deux fenêtres).
    """
    x, y, out = 0, 1000, []
    while y < len(signal):
        out.append(signal[x:y])
        x, y = y + 1, y + 1000
    return out


def _attributs_fenetres_2022(fen: list[np.ndarray]) -> np.ndarray:
    return np.vstack([attributs_2022(f[None, :]) for f in fen])


def protocole_2022(donnees: dict[str, np.ndarray], iterations: int = 100) -> pd.DataFrame:
    """Reproduit l'évaluation de 2022 pour SVM linéaire, K-NN et K-means sur A-E, B-E, C-E, D-E."""
    feats = {e: _attributs_fenetres_2022(_segmentation_2022(donnees[e].reshape(-1))) for e in "ABCDE"}
    lignes = []
    for tache in ("A-E", "B-E", "C-E", "D-E"):
        neg = tache[0]
        x = np.vstack([feats[neg], feats["E"]])
        y = np.r_[np.zeros(len(feats[neg]), int), np.ones(len(feats["E"]), int)]
        res = {"svm_lineaire": [], "knn": [], "kmeans": []}
        for i in range(iterations):
            xa, xt, ya, yt = train_test_split(x, y, test_size=0.33, random_state=i, stratify=y)
            sc = StandardScaler().fit(xa)
            xa, xt = sc.transform(xa), sc.transform(xt)
            svm = SVC(kernel="linear", random_state=0).fit(xa, ya)
            res["svm_lineaire"].append(metriques(yt, svm.predict(xt)))
            # 2022 : k = i + 1 (le nombre de voisins changeait à chaque itération)
            res["knn"].append(metriques(yt, KNeighborsClassifier(n_neighbors=i + 1).fit(xa, ya).predict(xt)))
            # 2022 : étiquettes des clusters non associées aux classes
            res["kmeans"].append(metriques(yt, KMeans(2, n_init=10, random_state=i).fit(xa).predict(xt)))
        for nom, r in res.items():
            moy = pd.DataFrame(r).mean()
            publie = RAPPORT_2022.get((nom, tache), (np.nan,) * 3)
            lignes.append({"tache": tache, "modele": nom, "exactitude": moy["exactitude"],
                           "sensibilite": moy["sensibilite"], "specificite": moy["specificite"],
                           "exactitude_rapport_2022": publie[0]})
    return pd.DataFrame(lignes)


# --- Protocole 2026 ------------------------------------------------------------------------------

def preparer(donnees: dict[str, np.ndarray], jeu: str, taille: int = 1024):
    """Fenêtres + attributs + groupes (numéro d'enregistrement unique par ensemble) pour chaque ensemble."""
    out = {}
    for i, (ens, signaux) in enumerate(sorted(donnees.items())):
        x, g = fenetres(signaux, taille)
        out[ens] = (JEUX[jeu](x), g + 1000 * i)
    return out


def jeu_tache(prep, tache: str):
    negatifs, positifs = TACHES[tache]
    xs, ys, gs = [], [], []
    for ens in negatifs + positifs:
        x, g = prep[ens]
        xs.append(x)
        gs.append(g)
        ys.append(np.full(len(x), int(ens in positifs)))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)


def protocole_2026(
    donnees: dict[str, np.ndarray],
    modeles: Iterable[str] = tuple(MODELES),
    jeux: Iterable[str] = ("2022", "2026"),
    taches: Iterable[str] = tuple(TACHES),
    repetitions: int = 3,
    plis: int = 5,
) -> pd.DataFrame:
    lignes = []
    for jeu in jeux:
        prep = preparer(donnees, jeu)
        for tache in taches:
            x, y, g = jeu_tache(prep, tache)
            for nom in modeles:
                for rep in range(repetitions):
                    cv = StratifiedGroupKFold(plis, shuffle=True, random_state=rep)
                    for pli, (a, t) in enumerate(cv.split(x, y, g)):
                        if set(g[a]) & set(g[t]):
                            raise RuntimeError("Fuite : un enregistrement en apprentissage et en test")
                        modele = clone(MODELES[nom]())
                        debut = time.perf_counter()
                        modele.fit(x[a], y[a])
                        duree = time.perf_counter() - debut
                        m = metriques(y[t], modele.predict(x[t]), _score(modele, x[t]))
                        lignes.append({"attributs": jeu, "tache": tache, "modele": nom, "repetition": rep,
                                       "pli": pli, "duree_apprentissage_s": duree, **m})
    return pd.DataFrame(lignes)


def synthese(resultats: pd.DataFrame) -> pd.DataFrame:
    """Moyenne et écart-type par (attributs, tâche, modèle)."""
    cols = ["exactitude", "exactitude_equilibree", "sensibilite", "specificite", "auc"]
    agg = resultats.groupby(["attributs", "tache", "modele"])[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.reset_index()
