"""Extraction d'attributs sur des fenêtres EEG.

- `attributs_2022` : les 5 attributs statistiques du projet de 2022 (moyenne, écart-type, variance,
  kurtosis, 75e percentile).
- `attributs_2026` : ces 5 attributs, plus des attributs temporels (Hjorth, longueur de ligne,
  passages par zéro), fréquentiels (puissances relatives par bande, entropie spectrale) et
  temps-fréquence (ondelettes). C'était la perspective annoncée en conclusion du rapport de 2022.
"""

from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from .data import FS

NOMS_2022 = ["moyenne", "ecart_type", "variance", "kurtosis", "percentile_75"]

BANDES = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 60)}
ONDELETTE, NIVEAU = "db4", 5


def attributs_2022(x: np.ndarray) -> np.ndarray:
    """(n, taille) -> (n, 5). Identique au calcul de 2022 (écart-type et variance de population)."""
    return np.column_stack(
        [x.mean(1), x.std(1), x.var(1), kurtosis(x, axis=1), np.percentile(x, 75, axis=1)]
    )


def _hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    v0, v1, v2 = x.var(1), d1.var(1), d2.var(1)
    mobilite = np.sqrt(v1 / v0)
    complexite = np.sqrt(v2 / v1) / mobilite
    return mobilite, complexite


def attributs_temporels(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    centre = x - x.mean(1, keepdims=True)
    mob, comp = _hjorth(x)
    cols = [
        skew(x, axis=1),
        np.abs(np.diff(x, axis=1)).sum(1) / x.shape[1],
        (np.diff(np.signbit(centre).astype(np.int8), axis=1) != 0).mean(1),
        mob,
        comp,
    ]
    return np.column_stack(cols), ["asymetrie", "longueur_ligne", "passages_zero", "hjorth_mobilite",
                                   "hjorth_complexite"]


def attributs_frequentiels(x: np.ndarray, fs: float = FS) -> tuple[np.ndarray, list[str]]:
    f, psd = welch(x, fs=fs, nperseg=min(256, x.shape[1]), axis=1)
    totale = psd[:, (f >= 0.5) & (f <= 60)].sum(1)
    cols, noms = [], []
    for nom, (lo, hi) in BANDES.items():
        cols.append(psd[:, (f >= lo) & (f < hi)].sum(1) / totale)
        noms.append(f"puissance_{nom}")
    p = psd / psd.sum(1, keepdims=True)
    cols.append(-(p * np.log2(p + 1e-12)).sum(1) / np.log2(p.shape[1]))
    noms.append("entropie_spectrale")
    cols.append(f[np.argmax(psd, axis=1)])
    noms.append("frequence_dominante")
    return np.column_stack(cols), noms


def attributs_ondelettes(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    coeffs = pywt.wavedec(x, ONDELETTE, level=NIVEAU, axis=1)
    cols, noms = [], []
    etiquettes = [f"A{NIVEAU}"] + [f"D{n}" for n in range(NIVEAU, 0, -1)]
    for c, nom in zip(coeffs, etiquettes, strict=True):
        cols += [np.log(np.mean(c**2, axis=1) + 1e-12), c.std(1)]
        noms += [f"ondelette_{nom}_log_energie", f"ondelette_{nom}_ecart_type"]
    return np.column_stack(cols), noms


def attributs_2026(x: np.ndarray, fs: float = FS) -> np.ndarray:
    return np.column_stack(
        [attributs_2022(x), attributs_temporels(x)[0], attributs_frequentiels(x, fs)[0],
         attributs_ondelettes(x)[0]]
    )


def noms_2026() -> list[str]:
    x = np.random.default_rng(0).normal(size=(2, 1024))
    return NOMS_2022 + attributs_temporels(x)[1] + attributs_frequentiels(x)[1] + attributs_ondelettes(x)[1]


JEUX = {"2022": attributs_2022, "2026": attributs_2026}
