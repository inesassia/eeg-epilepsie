"""Évaluation sur CHB-MIT : patients jamais vus, et métriques qui comptent pour un médecin.

Protocole *leave-one-patient-out* : pour chaque patient, le modèle est entraîné sur tous les autres
patients, puis appliqué à tous les enregistrements continus du patient mis de côté. Aucune fenêtre du
patient testé ne sert à l'apprentissage.

Deux niveaux de mesure :

1. **Fenêtre** : sensibilité, spécificité, AUC et AUPRC (l'AUPRC est plus parlante que l'exactitude
   quand les crises occupent moins de 1 % du temps).
2. **Événement**, après post-traitement des probabilités :
   - une fenêtre est positive si sa probabilité dépasse `seuil` ;
   - une alarme est levée à la fin d'une fenêtre si au moins `k` des `n` dernières fenêtres sont
     positives (règle causale : elle n'utilise que le passé) ;
   - les alarmes séparées de moins de `fusion` secondes forment un seul événement ;
   - une crise est **détectée** si un événement d'alarme recouvre l'intervalle
     [début − `avant`, fin + `apres`] ; la **latence** est le délai entre le début de la crise et la
     première alarme de cet intervalle (elle peut être négative si l'alarme précède le début annoté) ;
   - un événement qui ne recouvre aucune crise est une **fausse alarme** ; on les rapporte par heure
     d'enregistrement.

Les paramètres sont fixés à l'avance (pas réglés sur les patients testés) ; un balayage du seuil est
fourni à titre indicatif, pour montrer le compromis entre détection et fausses alarmes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .chbmit import DUREE_FENETRE, Donnees


@dataclass(frozen=True)
class PostTraitement:
    seuil: float = 0.5
    k: int = 3
    n: int = 4
    fusion: float = 60.0
    avant: float = 30.0
    apres: float = 60.0


# ---------------------------------------------------------------------------------------------------------
# Des probabilités aux alarmes
# ---------------------------------------------------------------------------------------------------------

def alarmes(proba: np.ndarray, seuil: float = 0.5, k: int = 3, n: int = 4) -> np.ndarray:
    """Règle « k fenêtres positives parmi les n dernières », causale : (fenêtres,) booléen."""
    pos = (np.asarray(proba) >= seuil).astype(int)
    cumul = np.concatenate([[0], np.cumsum(pos)])
    i = np.arange(len(pos))
    return (cumul[i + 1] - cumul[np.maximum(i + 1 - n, 0)]) >= k


def evenements(alarme: np.ndarray, t_decision: np.ndarray, fusion: float) -> list[tuple[float, float]]:
    """Regroupe les instants d'alarme en événements [premier, dernier] ; fusionne ceux trop rapprochés."""
    instants = np.asarray(t_decision)[np.asarray(alarme, bool)]
    if instants.size == 0:
        return []
    coupures = np.flatnonzero(np.diff(instants) > fusion)
    debuts = np.r_[instants[0], instants[coupures + 1]]
    fins = np.r_[instants[coupures], instants[-1]]
    return list(zip(debuts.tolist(), fins.tolist(), strict=True))


@dataclass
class ScoreEvenements:
    crises: int
    detectees: int
    fausses_alarmes: int
    heures: float
    latences: list[float]


def scorer_fichier(
    proba: np.ndarray, t0: np.ndarray, crises: list[tuple[float, float]], duree_s: float,
    pt: PostTraitement = PostTraitement(), duree_fenetre: float = DUREE_FENETRE,
) -> ScoreEvenements:
    """Métriques par événement sur un enregistrement continu."""
    t_decision = np.asarray(t0) + duree_fenetre  # la décision n'est connue qu'à la fin de la fenêtre
    evts = evenements(alarmes(proba, pt.seuil, pt.k, pt.n), t_decision, pt.fusion)
    zones = [(d - pt.avant, f + pt.apres) for d, f in crises]
    latences, detectees = [], 0
    for (d, _), (zd, zf) in zip(crises, zones, strict=True):
        dans = [max(ed, zd) for ed, ef in evts if ed <= zf and ef >= zd]
        if dans:
            detectees += 1
            latences.append(min(dans) - d)
    fausses = sum(not any(ed <= zf and ef >= zd for zd, zf in zones) for ed, ef in evts)
    return ScoreEvenements(len(crises), detectees, fausses, duree_s / 3600, latences)


def scorer_patient(proba: np.ndarray, donnees: Donnees,
                   pt: PostTraitement = PostTraitement()) -> ScoreEvenements:
    """Additionne les scores de chaque fichier (le post-traitement ne franchit pas les coupures)."""
    total = ScoreEvenements(0, 0, 0, 0.0, [])
    for i, crises in enumerate(donnees.crises):
        m = donnees.fichier == i
        s = scorer_fichier(proba[m], donnees.t0[m], crises, float(donnees.durees[i]), pt)
        total.crises += s.crises
        total.detectees += s.detectees
        total.fausses_alarmes += s.fausses_alarmes
        total.heures += s.heures
        total.latences += s.latences
    return total


def metriques_fenetres(y: np.ndarray, proba: np.ndarray, seuil: float = 0.5) -> dict[str, float]:
    pred = proba >= seuil
    deux_classes = 0 < y.sum() < len(y)
    return {
        "sensibilite_fenetre": float(pred[y == 1].mean()) if y.any() else np.nan,
        "specificite_fenetre": float((~pred[y == 0]).mean()) if (y == 0).any() else np.nan,
        "auc": float(roc_auc_score(y, proba)) if deux_classes else np.nan,
        "auprc": float(average_precision_score(y, proba)) if deux_classes else np.nan,
    }


# ---------------------------------------------------------------------------------------------------------
# Leave-one-patient-out
# ---------------------------------------------------------------------------------------------------------

def gradient_boosting() -> HistGradientBoostingClassifier:
    """Modèle de référence : le meilleur modèle de la V2, avec pondération des classes (crises < 1 %)."""
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=300, random_state=0)


def _jeu_apprentissage(donnees: dict[str, Donnees], patients: list[str], negatifs_max: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Toutes les fenêtres de crise, et au plus `negatifs_max` fenêtres hors crise tirées au hasard par
    patient : chaque patient pèse à peu près autant dans l'apprentissage, et la mémoire reste maîtrisée."""
    xs, ys = [], []
    for p in patients:
        d = donnees[p]
        pos = np.flatnonzero(d.y == 1)
        neg = np.flatnonzero(d.y == 0)
        if len(neg) > negatifs_max:
            neg = np.sort(rng.choice(neg, negatifs_max, replace=False))
        idx = np.r_[pos, neg]
        xs.append(d.x[idx])
        ys.append(d.y[idx])
    return np.concatenate(xs), np.concatenate(ys)


def leave_one_patient_out(
    donnees: dict[str, Donnees], fabrique: Callable = gradient_boosting, negatifs_max: int = 20_000,
    graine: int = 0, verbeux: bool = True,
) -> dict[str, np.ndarray]:
    """Probabilité de crise pour chaque fenêtre de chaque patient, prédite par un modèle qui n'a jamais vu
    ce patient."""
    patients = sorted(donnees)
    if len(patients) < 2:
        raise ValueError("Il faut au moins deux patients")
    probas = {}
    for test in patients:
        rng = np.random.default_rng(graine)
        x, y = _jeu_apprentissage(donnees, [p for p in patients if p != test], negatifs_max, rng)
        if verbeux:
            print(f"  {test} : apprentissage sur {len(y)} fenêtres ({int(y.sum())} de crise)")
        modele = fabrique().fit(x, y)
        probas[test] = modele.predict_proba(donnees[test].x)[:, 1]
    return probas


def tableau(donnees: dict[str, Donnees], probas: dict[str, np.ndarray],
            pt: PostTraitement = PostTraitement()) -> pd.DataFrame:
    """Une ligne par patient testé, plus une ligne « ensemble »."""
    lignes, toutes_latences = [], []
    total = ScoreEvenements(0, 0, 0, 0.0, [])
    for p in sorted(probas):
        s = scorer_patient(probas[p], donnees[p], pt)
        toutes_latences += s.latences
        for attr in ("crises", "detectees", "fausses_alarmes", "heures"):
            setattr(total, attr, getattr(total, attr) + getattr(s, attr))
        lignes.append({"patient": p, **_ligne(s), **metriques_fenetres(donnees[p].y, probas[p], pt.seuil)})
    total.latences = toutes_latences
    tab = pd.DataFrame(lignes)
    moyennes = tab[["sensibilite_fenetre", "specificite_fenetre", "auc", "auprc"]].mean()
    tab.loc[len(tab)] = {"patient": "ensemble", **_ligne(total), **moyennes.to_dict()}
    return tab


def _ligne(s: ScoreEvenements) -> dict[str, float]:
    return {
        "heures": round(s.heures, 1),
        "crises": s.crises,
        "crises_detectees": s.detectees,
        "sensibilite_evenement": s.detectees / s.crises if s.crises else np.nan,
        "fausses_alarmes": s.fausses_alarmes,
        "fausses_alarmes_par_heure": s.fausses_alarmes / s.heures if s.heures else np.nan,
        "latence_mediane_s": float(np.median(s.latences)) if s.latences else np.nan,
    }


def balayage_seuil(donnees: dict[str, Donnees], probas: dict[str, np.ndarray],
                   seuils=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), pt: PostTraitement = PostTraitement(),
                   ) -> pd.DataFrame:
    """Compromis détection / fausses alarmes selon le seuil (indicatif : le seuil retenu reste 0,5)."""
    lignes = []
    for seuil in seuils:
        ligne = tableau(donnees, probas, PostTraitement(**{**pt.__dict__, "seuil": seuil})).iloc[-1]
        lignes.append({"seuil": seuil, **ligne[["sensibilite_evenement", "fausses_alarmes_par_heure",
                                                "latence_mediane_s"]].to_dict()})
    return pd.DataFrame(lignes)
