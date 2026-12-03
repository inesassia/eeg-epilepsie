"""Référence CHB-MIT : attributs V2 par voie + gradient boosting, évalués patient par patient."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import chbmit
from .evaluation_chbmit import PostTraitement, balayage_seuil, leave_one_patient_out, tableau

COLONNES = {
    "patient": "Patient",
    "heures": "Heures",
    "crises": "Crises",
    "crises_detectees": "Détectées",
    "fausses_alarmes_par_heure": "Fausses alarmes / h",
    "latence_mediane_s": "Latence médiane (s)",
    "auc": "AUC",
    "auprc": "AUPRC",
}


def patients_disponibles(dossier: str | Path) -> list[str]:
    dossier = Path(dossier)
    return [p for p in chbmit.PATIENTS if (dossier / p / f"{p}-summary.txt").exists()
            and any((dossier / p).glob("*.edf"))]


def _preparer(args):
    return chbmit.preparer_patient(*args)


def evaluer_chbmit(patients: list[str], dossier: str | Path, cache: str | Path, sortie: Path,
                   processus: int = 4) -> pd.DataFrame:
    patients = patients or patients_disponibles(dossier)
    print(f"Attributs de {len(patients)} patients (mis en cache dans {cache})…")
    with ProcessPoolExecutor(processus) as pool:
        preparees = list(pool.map(_preparer, [(p, dossier, cache) for p in patients]))
    donnees = dict(zip(patients, preparees, strict=True))

    print("Leave-one-patient-out…")
    probas = leave_one_patient_out(donnees)
    pt = PostTraitement()
    tab = tableau(donnees, probas, pt)
    balayage = balayage_seuil(donnees, probas, pt=pt)

    sortie.mkdir(parents=True, exist_ok=True)
    tab.to_csv(sortie / "reference_lopo.csv", index=False)
    balayage.to_csv(sortie / "reference_balayage_seuil.csv", index=False)
    (sortie / "reference_lopo.md").write_text(_markdown(tab, balayage, pt, patients))
    print(_tableau_md(tab))
    print(f"Résultats écrits dans {sortie}/")
    return tab


def _fr(v: float, decimales: int | None = None) -> str:
    """Nombre au format français (virgule décimale)."""
    if pd.isna(v):
        return "–"
    texte = f"{v:g}" if decimales is None else f"{v:.{decimales}f}"
    return texte.replace(".", ",")


def _tableau_md(tab: pd.DataFrame) -> str:
    t = tab[list(COLONNES)].rename(columns=COLONNES)
    lignes = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    for _, r in t.iterrows():
        cellules = []
        for c, v in r.items():
            if c in ("AUC", "AUPRC"):
                cellules.append(f"{v:.3f}".replace(".", ","))
            elif c in ("Fausses alarmes / h", "Latence médiane (s)"):
                cellules.append("–" if pd.isna(v) else f"{v:.1f}".replace(".", ","))
            elif c == "Heures":
                cellules.append(f"{v:.1f}".replace(".", ","))
            else:
                cellules.append(str(v))
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


def _markdown(tab, balayage, pt: PostTraitement, patients) -> str:
    lignes_b = ["| Seuil | Crises détectées (%) | Fausses alarmes / h | Latence médiane (s) |",
                "|---|---|---|---|"]
    lignes_b += [f"| {_fr(r.seuil)} | {_fr(100 * r.sensibilite_evenement, 1)} | "
                 f"{_fr(r.fausses_alarmes_par_heure, 2)} | {_fr(r.latence_mediane_s, 1)} |"
                 for r in balayage.itertuples()]
    return f"""# CHB-MIT : référence (attributs V2 par voie + gradient boosting)

Patients : {", ".join(patients)}. Protocole *leave-one-patient-out* : chaque patient est testé par un
modèle entraîné uniquement sur les autres.

- Fenêtres de {chbmit.DUREE_FENETRE:g} s, pas de {chbmit.PAS:g} s, 18 voies bipolaires, filtre
  {_fr(chbmit.BANDE[0])}–{_fr(chbmit.BANDE[1])} Hz ; 29 attributs par voie (522 au total).
- Alarme : probabilité ≥ {_fr(pt.seuil)}, au moins {pt.k} fenêtres positives sur les {pt.n} dernières ;
  alarmes à moins de {pt.fusion:g} s fusionnées. Une crise est détectée si une alarme tombe entre
  {pt.avant:g} s avant son début et {pt.apres:g} s après sa fin.
- AUC et AUPRC : au niveau de la fenêtre ; la ligne « ensemble » en donne la moyenne par patient.

{_tableau_md(tab)}

Lecture : une latence négative signifie que l'alarme était déjà levée avant le début annoté de la
crise. Associée à beaucoup de fausses alarmes, elle indique une détection due au hasard plutôt qu'au
modèle : il faut lire « crises détectées » et « fausses alarmes / h » ensemble.

Compromis selon le seuil (indicatif, tous patients réunis) :

{chr(10).join(lignes_b)}
"""
