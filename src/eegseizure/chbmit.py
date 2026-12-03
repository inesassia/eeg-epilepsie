"""Base CHB-MIT Scalp EEG (PhysioNet) : EEG de surface continus d'enfants, Children's Hospital Boston.

24 cas (23 patients), 686 fichiers EDF à 256 Hz, 198 crises annotées, 45,7 Go au total.
Licence : Open Data Commons Attribution v1.0 (https://physionet.org/content/chbmit/view-license/1.0.0/).
Les données ne sont pas redistribuées dans ce dépôt : `telecharger()` les récupère patient par patient.

Toute utilisation doit citer :
- Guttag J. (2010). CHB-MIT Scalp EEG Database (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R
- Shoeb A. (2009). Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment.
  Thèse de doctorat, MIT. http://hdl.handle.net/1721.1/54669
- la citation standard de PhysioNet (voir la page de la base).

Ce module couvre la chaîne jusqu'aux fenêtres étiquetées :
téléchargement → annotations (`chbXX-summary.txt`) → lecture EDF → harmonisation des voies → filtrage
→ fenêtres de 4 s (pas de 2 s) → attributs par voie, mis en cache.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 256
"""Fréquence d'échantillonnage de tous les enregistrements (Hz)."""

URL = "https://physionet.org/files/chbmit/1.0.0"

PATIENTS = tuple(f"chb{n:02d}" for n in range(1, 25))

VOIES = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
)
"""Les 18 voies bipolaires du montage « double banane » (système 10-20), communes à tous les patients."""

DUREE_FENETRE = 4.0
PAS = 2.0
BANDE = (0.5, 50.0)
"""Filtre passe-bande (Hz) : retire la dérive lente et le secteur à 60 Hz (enregistrements américains)."""


# ---------------------------------------------------------------------------------------------------------
# Annotations
# ---------------------------------------------------------------------------------------------------------

@dataclass
class Enregistrement:
    """Un fichier EDF et ses crises, en secondes depuis le début du fichier."""

    patient: str
    fichier: str
    crises: list[tuple[float, float]] = field(default_factory=list)


_FICHIER = re.compile(r"File Name:\s*(\S+\.edf)", re.IGNORECASE)
_DEBUT = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+(?:\.\d+)?)\s*seconds", re.IGNORECASE)
_FIN = re.compile(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+(?:\.\d+)?)\s*seconds", re.IGNORECASE)


def lire_resume(texte: str, patient: str) -> dict[str, Enregistrement]:
    """Analyse un fichier `chbXX-summary.txt` : {nom du fichier EDF: Enregistrement}.

    Trois écritures coexistent selon les patients (« Seizure Start Time », « Seizure 1 Start Time »,
    espaces multiples) ; on les accepte toutes. Un fichier absent du résumé n'a pas de crise
    (le résumé de chb24, par exemple, ne liste que les fichiers avec crises).
    """
    enregistrements: dict[str, Enregistrement] = {}
    courant: Enregistrement | None = None
    debut: float | None = None
    for ligne in texte.splitlines():
        if m := _FICHIER.search(ligne):
            courant = enregistrements.setdefault(m.group(1), Enregistrement(patient, m.group(1)))
            debut = None
        elif (m := _DEBUT.search(ligne)) and courant is not None:
            debut = float(m.group(1))
        elif (m := _FIN.search(ligne)) and courant is not None:
            if debut is None:
                raise ValueError(f"{patient} : fin de crise sans début dans {courant.fichier}")
            courant.crises.append((debut, float(m.group(1))))
            debut = None
    return enregistrements


# ---------------------------------------------------------------------------------------------------------
# Téléchargement
# ---------------------------------------------------------------------------------------------------------

def _telecharger_fichier(url: str, cible: Path) -> None:
    cible.parent.mkdir(parents=True, exist_ok=True)
    partiel = cible.with_name(cible.name + ".partiel")
    with urllib.request.urlopen(url, timeout=120) as rep, partiel.open("wb") as f:  # noqa: S310 (URL fixe)
        while bloc := rep.read(1 << 20):
            f.write(bloc)
    partiel.replace(cible)


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        while bloc := f.read(1 << 20):
            h.update(bloc)
    return h.hexdigest()


def telecharger(patients: list[str], dossier: str | Path = "data/chbmit", verifier: bool = True) -> Path:
    """Télécharge les patients demandés depuis PhysioNet, fichier par fichier.

    Un fichier déjà présent et dont la somme SHA-256 est correcte n'est pas retéléchargé : on peut donc
    relancer la commande après une coupure.
    """
    dossier = Path(dossier)
    for meta in ("RECORDS", "SHA256SUMS.txt"):
        if not (dossier / meta).exists():
            _telecharger_fichier(f"{URL}/{meta}", dossier / meta)
    fichiers = (dossier / "RECORDS").read_text().split()
    sommes = dict(
        reversed(ligne.split(maxsplit=1)) for ligne in (dossier / "SHA256SUMS.txt").read_text().splitlines()
        if ligne.strip()
    )
    for patient in patients:
        if patient not in PATIENTS:
            raise ValueError(f"Patient inconnu : {patient}")
        noms = [f"{patient}/{patient}-summary.txt"] + [f for f in fichiers if f.startswith(f"{patient}/")]
        for nom in noms:
            cible = dossier / nom
            attendu = sommes.get(nom)
            if cible.exists() and (not verifier or attendu is None or _sha256(cible) == attendu):
                continue
            print(f"  {nom}")
            _telecharger_fichier(f"{URL}/{nom}", cible)
            if verifier and attendu is not None and _sha256(cible) != attendu:
                cible.unlink()
                raise OSError(f"Somme de contrôle incorrecte pour {nom}")
    return dossier


def enregistrements(patient: str, dossier: str | Path = "data/chbmit") -> list[Enregistrement]:
    """Les enregistrements EDF présents sur le disque pour un patient, avec leurs crises."""
    dossier = Path(dossier) / patient
    resume = lire_resume((dossier / f"{patient}-summary.txt").read_text(errors="replace"), patient)
    return [resume.get(p.name, Enregistrement(patient, p.name)) for p in sorted(dossier.glob("*.edf"))]


# ---------------------------------------------------------------------------------------------------------
# Lecture EDF et harmonisation des voies
# ---------------------------------------------------------------------------------------------------------

def _normaliser(etiquette: str) -> str:
    e = etiquette.strip().upper().replace(" ", "")
    e = re.sub(r"-\d+$", "", e) if e.count("-") > 1 else e  # doublons renommés « T8-P8-0 »
    return "-".join("O" + p[1:] if p.startswith("0") else p for p in e.split("-"))  # « 01 » écrit pour O1


def harmoniser(signaux: dict[str, np.ndarray]) -> np.ndarray:
    """Construit les 18 voies de `VOIES` à partir des voies disponibles : (18, n_echantillons).

    - une voie bipolaire présente est prise telle quelle (première occurrence si elle est en double) ;
    - sinon, si les deux électrodes existent en montage référentiel (« F7-CS2 » ou « F7 »), on reconstruit
      la voie par soustraction : (F7 - réf) - (T7 - réf) = F7 - T7.
    """
    normes: dict[str, np.ndarray] = {}
    for etiquette, x in signaux.items():
        normes.setdefault(_normaliser(etiquette), x)
    referentiel: dict[str, np.ndarray] = {}
    for nom, x in normes.items():
        parties = nom.split("-")
        if len(parties) == 1 or (len(parties) == 2 and parties[1].startswith("CS")):
            referentiel.setdefault(parties[0], x)
    sortie = []
    for voie in VOIES:
        if voie in normes:
            sortie.append(normes[voie])
            continue
        a, b = voie.split("-")
        if a in referentiel and b in referentiel:
            sortie.append(referentiel[a] - referentiel[b])
            continue
        raise KeyError(f"Voie {voie} introuvable (voies disponibles : {sorted(normes)})")
    return np.vstack(sortie)


def lire_edf(chemin: str | Path) -> np.ndarray:
    """Lit un fichier EDF et renvoie les 18 voies harmonisées, en µV : (18, n_echantillons)."""
    import pyedflib

    with pyedflib.EdfReader(str(chemin)) as edf:
        signaux = {}
        for i, etiquette in enumerate(edf.getSignalLabels()):
            if etiquette.strip() in ("", "-", "."):
                continue  # voies factices « - » présentes chez certains patients
            if edf.getSampleFrequency(i) != FS:
                continue
            signaux.setdefault(etiquette, edf.readSignal(i))
    return harmoniser(signaux)


def filtrer(x: np.ndarray, fs: float = FS, bande: tuple[float, float] = BANDE) -> np.ndarray:
    sos = butter(4, bande, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


# ---------------------------------------------------------------------------------------------------------
# Fenêtres et étiquettes
# ---------------------------------------------------------------------------------------------------------

def fenetres(
    x: np.ndarray, crises: list[tuple[float, float]], fs: float = FS,
    duree: float = DUREE_FENETRE, pas: float = PAS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Découpe un enregistrement continu (voies, échantillons) en fenêtres glissantes.

    Retourne :
    - les fenêtres (n, voies, taille), sous forme de vue (aucune copie du signal) ;
    - l'étiquette de chaque fenêtre : 1 si elle recouvre une crise annotée, sinon 0 ;
    - l'instant de début de chaque fenêtre, en secondes.
    """
    taille, saut = int(round(duree * fs)), int(round(pas * fs))
    n = 0 if x.shape[-1] < taille else 1 + (x.shape[-1] - taille) // saut
    debuts = np.arange(n) * saut
    vues = np.lib.stride_tricks.sliding_window_view(x, taille, axis=-1)[:, debuts]  # (voies, n, taille)
    t0 = debuts / fs
    return vues.transpose(1, 0, 2), etiqueter(t0, crises, duree), t0


def etiqueter(t0: np.ndarray, crises: list[tuple[float, float]], duree: float = DUREE_FENETRE) -> np.ndarray:
    """1 pour chaque fenêtre [t0, t0 + duree) qui recouvre au moins une crise [début, fin), sinon 0."""
    y = np.zeros(len(t0), dtype=np.int8)
    for d, f in crises:
        y[(t0 < f) & (t0 + duree > d)] = 1
    return y


# ---------------------------------------------------------------------------------------------------------
# Attributs par voie, mis en cache
# ---------------------------------------------------------------------------------------------------------

def attributs_par_voie(fen: np.ndarray, fs: float = FS, lot: int = 256) -> np.ndarray:
    """Les 29 attributs V2 calculés sur chaque voie, mis bout à bout : (n, voies × 29).

    Calcul par lots de fenêtres pour limiter la mémoire. Une voie plate (électrode débranchée) donne des
    attributs indéfinis : ils sont mis à NaN, que le gradient boosting sait traiter.
    """
    from .features import attributs_2026, noms_2026

    n, v, t = fen.shape
    sortie = np.empty((n, v * len(noms_2026())), dtype=np.float32)
    with np.errstate(all="ignore"):
        for i in range(0, n, lot):
            bloc = np.asarray(fen[i:i + lot]).reshape(-1, t)
            a = attributs_2026(bloc, fs=fs)
            sortie[i:i + lot] = a.reshape(-1, sortie.shape[1])
    sortie[~np.isfinite(sortie)] = np.nan
    return sortie


def noms_attributs() -> list[str]:
    from .features import noms_2026

    return [f"{voie}:{nom}" for voie in VOIES for nom in noms_2026()]


@dataclass
class Donnees:
    """Fenêtres d'un patient, toutes ses heures d'enregistrement mises bout à bout."""

    x: np.ndarray            # attributs (n, d)
    y: np.ndarray            # étiquette par fenêtre
    t0: np.ndarray           # début de la fenêtre (s), dans son fichier
    fichier: np.ndarray      # indice du fichier d'origine (pour le post-traitement, fichier par fichier)
    noms_fichiers: list[str]
    durees: np.ndarray       # durée de chaque fichier (s)
    crises: list[list[tuple[float, float]]]  # crises de chaque fichier


VERSION_CACHE = 1


def preparer_patient(patient: str, dossier: str | Path = "data/chbmit",
                     cache: str | Path = "data/cache_chbmit", verbeux: bool = True) -> Donnees:
    """Calcule (ou relit en cache) les attributs de toutes les fenêtres d'un patient."""
    cache = Path(cache) / patient
    cache.mkdir(parents=True, exist_ok=True)
    xs, ys, ts, fs_, noms, durees, crises = [], [], [], [], [], [], []
    for i, enr in enumerate(enregistrements(patient, dossier)):
        fichier_cache = cache / f"{Path(enr.fichier).stem}_v{VERSION_CACHE}.npz"
        if fichier_cache.exists():
            z = np.load(fichier_cache)
            a, t0, duree = z["x"], z["t0"], float(z["duree"])
        else:
            if verbeux:
                print(f"  attributs {enr.fichier}")
            sig = filtrer(lire_edf(Path(dossier) / patient / enr.fichier))
            fen, _, t0 = fenetres(sig, [])
            a, duree = attributs_par_voie(fen), sig.shape[-1] / FS
            np.savez(fichier_cache, x=a, t0=t0, duree=duree)
        # Les étiquettes sont recalculées à partir des annotations : le cache ne dépend que du signal.
        xs.append(a)
        ys.append(etiqueter(t0, enr.crises))
        ts.append(t0)
        fs_.append(np.full(len(t0), i))
        noms.append(enr.fichier)
        durees.append(duree)
        crises.append(enr.crises)
    return Donnees(np.concatenate(xs), np.concatenate(ys), np.concatenate(ts), np.concatenate(fs_),
                   noms, np.array(durees), crises)
