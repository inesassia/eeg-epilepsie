"""Logique de la démonstration interactive (sans dépendance à Gradio, pour pouvoir la tester).

Le modèle est entraîné sur 80 % des enregistrements de chaque ensemble. La démo ne propose que les 20 %
restants : le modèle ne les a jamais vus, comme un nouveau patient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import DESCRIPTION, ENSEMBLES, FS, fenetres
from .features import attributs_2026

TAILLE = 1024
"""Fenêtre d'analyse : 1024 échantillons, soit environ 5,9 s."""

SEUIL = 0.5


@dataclass
class Demo:
    modele: HistGradientBoostingClassifier
    test: dict[str, np.ndarray]
    """Pour chaque ensemble, les signaux jamais vus à l'entraînement."""
    indices_test: dict[str, np.ndarray]
    """Numéros d'origine (0-99) de ces enregistrements."""


def construire(donnees: dict[str, np.ndarray], part_test: float = 0.2, graine: int = 0) -> Demo:
    rng = np.random.default_rng(graine)
    xs, ys, test, indices = [], [], {}, {}
    for ens in ENSEMBLES:
        sig = donnees[ens]
        ordre = rng.permutation(len(sig))
        n_test = int(round(part_test * len(sig)))
        idx_test, idx_app = np.sort(ordre[:n_test]), ordre[n_test:]
        test[ens], indices[ens] = sig[idx_test], idx_test
        x, _ = fenetres(sig[idx_app], TAILLE)
        xs.append(attributs_2026(x))
        ys.append(np.full(len(x), int(ens == "E")))
    modele = HistGradientBoostingClassifier(random_state=0).fit(np.vstack(xs), np.concatenate(ys))
    return Demo(modele, test, indices)


@dataclass
class Prediction:
    probabilites: np.ndarray
    """Probabilité de crise pour chaque fenêtre."""
    debuts_s: np.ndarray
    """Début de chaque fenêtre, en secondes."""

    @property
    def crise(self) -> bool:
        return bool((self.probabilites >= SEUIL).mean() >= 0.5)

    @property
    def confiance(self) -> float:
        p = float(self.probabilites.mean())
        return p if self.crise else 1 - p


def predire(modele, signal: np.ndarray, fs: float = FS) -> Prediction:
    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < TAILLE:
        raise ValueError(f"Signal trop court : il faut au moins {TAILLE} échantillons ({TAILLE / fs:.1f} s).")
    x, _ = fenetres(signal[None, :], TAILLE)
    proba = modele.predict_proba(attributs_2026(x, fs))[:, 1]
    return Prediction(proba, np.arange(len(x)) * TAILLE / fs)


def libelle(ens: str, numero: int) -> str:
    return f"{ens} · {DESCRIPTION[ens]} · enregistrement {numero + 1:03d}"
