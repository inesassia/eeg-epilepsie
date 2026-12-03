"""Chargement de la base EEG de l'Université de Bonn (Andrzejak et al., 2001).

La base comporte 5 ensembles de 100 enregistrements mono-canal de 23,6 s (4097 échantillons à 173,61 Hz) :

- A (Z) : sujets sains, électrodes de surface, yeux ouverts
- B (O) : sujets sains, électrodes de surface, yeux fermés
- C (N) : patients, hors crise, formation hippocampique de l'hémisphère opposé
- D (F) : patients, hors crise, zone épileptogène
- E (S) : patients, pendant une crise

Les données ne sont pas redistribuées dans ce dépôt : `telecharger()` les récupère depuis le site officiel.
Toute publication utilisant ces données doit citer :
Andrzejak RG, Lehnertz K, Rieke C, Mormann F, David P, Elger CE (2001), Phys. Rev. E, 64, 061907.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

FS = 173.61
"""Fréquence d'échantillonnage (Hz)."""

ENSEMBLES = ("A", "B", "C", "D", "E")

DESCRIPTION = {
    "A": "Sain, yeux ouverts",
    "B": "Sain, yeux fermés",
    "C": "Hors crise, hémisphère opposé",
    "D": "Hors crise, zone épileptogène",
    "E": "Crise",
}

# Pages officielles : https://www.ukbonn.de/epileptologie/arbeitsgruppen/ag-lehnertz-neurophysik/downloads/
URLS = {
    "A": "https://www.ukbonn.de/site/assets/files/21874/z.zip",
    "B": "https://www.ukbonn.de/site/assets/files/21872/o.zip",
    "C": "https://www.ukbonn.de/site/assets/files/21871/n.zip",
    "D": "https://www.ukbonn.de/site/assets/files/21870/f.zip",
    "E": "https://www.ukbonn.de/site/assets/files/21875/s.zip",
}

LONGUEUR = 4097
"""Nombre d'échantillons par enregistrement."""


def telecharger(dossier: str | Path = "data/bonn") -> Path:
    """Télécharge les 5 ensembles depuis le site officiel et les décompresse dans `dossier/<ensemble>/`."""
    dossier = Path(dossier)
    for ens, url in URLS.items():
        cible = dossier / ens
        if cible.exists() and _fichiers_txt(cible):
            continue
        cible.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as rep:  # noqa: S310 (URL fixe et officielle)
            contenu = rep.read()
        with zipfile.ZipFile(io.BytesIO(contenu)) as z:
            for nom in z.namelist():
                if _est_signal(Path(nom)) and "__MACOSX" not in nom:
                    (cible / Path(nom).name).write_bytes(z.read(nom))
    return dossier


def _est_signal(p: Path) -> bool:
    """Fichier de signal : extension .txt quelle que soit la casse (l'ensemble C est en .TXT),
    en ignorant les fichiers cachés de macOS (« ._Z001.txt ») présents dans les archives."""
    return p.suffix.lower() == ".txt" and not p.name.startswith(".")


def _fichiers_txt(dossier: Path) -> list[Path]:
    if not dossier.is_dir():
        return []
    return sorted((p for p in dossier.iterdir() if _est_signal(p)), key=lambda p: p.name.lower())


def charger_txt(dossier: str | Path = "data/bonn") -> dict[str, np.ndarray]:
    """Charge les fichiers texte officiels : {ensemble: tableau (enregistrements, échantillons)}."""
    dossier = Path(dossier)
    donnees = {}
    for ens in ENSEMBLES:
        fichiers = _fichiers_txt(dossier / ens)
        if not fichiers:
            raise FileNotFoundError(f"Aucun fichier pour l'ensemble {ens} dans {dossier / ens}")
        signaux = [np.loadtxt(f) for f in fichiers]
        n = min(len(s) for s in signaux)
        donnees[ens] = np.stack([s[:n] for s in signaux]).astype(float)
    return donnees


def charger_mat(dossier: str | Path) -> dict[str, np.ndarray]:
    """Charge les fichiers .mat utilisés en 2022 (A.mat ... E.mat, variable `dataX` concaténée)."""
    from scipy.io import loadmat

    dossier = Path(dossier)
    donnees = {}
    for ens in ENSEMBLES:
        brut = loadmat(dossier / f"{ens}.mat")[f"data{ens}"].reshape(-1).astype(float)
        if brut.size % LONGUEUR:
            raise ValueError(f"{ens}.mat : {brut.size} échantillons, pas un multiple de {LONGUEUR}")
        donnees[ens] = brut.reshape(-1, LONGUEUR)
    return donnees


def charger(source: str | Path = "data/bonn") -> dict[str, np.ndarray]:
    """Charge la base depuis un dossier de fichiers texte officiels ou de fichiers .mat."""
    source = Path(source)
    if (source / "A.mat").exists():
        return charger_mat(source)
    return charger_txt(source)


def fenetres(signaux: np.ndarray, taille: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Découpe chaque enregistrement en fenêtres disjointes, sans jamais chevaucher deux enregistrements.

    Retourne les fenêtres (n_fenetres, taille) et le numéro d'enregistrement de chacune (pour les groupes).
    """
    n_par_enr = signaux.shape[1] // taille
    if n_par_enr == 0:
        raise ValueError("Fenêtre plus longue que l'enregistrement")
    coupe = signaux[:, : n_par_enr * taille]
    x = coupe.reshape(signaux.shape[0] * n_par_enr, taille)
    groupes = np.repeat(np.arange(signaux.shape[0]), n_par_enr)
    return x, groupes
