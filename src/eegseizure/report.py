"""Écrit le comparatif 2022 / 2026 en Markdown et en figure."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

NOMS = {
    "svm_lineaire": "SVM linéaire",
    "knn": "K-NN",
    "kmeans": "K-means",
    "svm_rbf": "SVM RBF",
    "foret_aleatoire": "Forêt aléatoire",
    "gradient_boosting": "Gradient boosting",
}


def _pct(v: float) -> str:
    return "–" if pd.isna(v) else f"{100 * v:.1f} %"


def tableau_2022(r2022: pd.DataFrame) -> str:
    lignes = ["| Tâche | Modèle | Rapport 2022 | Reproduit | Sensibilité | Spécificité |",
              "|---|---|---|---|---|---|"]
    for _, r in r2022.iterrows():
        lignes.append(f"| {r.tache} | {NOMS[r.modele]} | {_pct(r.exactitude_rapport_2022)} | "
                      f"{_pct(r.exactitude)} | {_pct(r.sensibilite)} | {_pct(r.specificite)} |")
    return "\n".join(lignes)


def tableau_2026(r2026: pd.DataFrame, metrique: str = "exactitude_equilibree") -> str:
    moy = r2026.groupby(["attributs", "tache", "modele"])[metrique].mean().unstack("tache")
    taches = [t for t in ("A-E", "B-E", "C-E", "D-E", "ABCD-E") if t in moy.columns]
    lignes = ["| Attributs | Modèle | " + " | ".join(taches) + " |", "|---|---|" + "---|" * len(taches)]
    for (jeu, modele), r in moy.iterrows():
        lignes.append(f"| {jeu} | {NOMS[modele]} | " + " | ".join(_pct(r[t]) for t in taches) + " |")
    return "\n".join(lignes)


def figure(r2026: pd.DataFrame, chemin: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = r2026[r2026.tache == "ABCD-E"].groupby(["modele", "attributs"])["exactitude_equilibree"].mean()
    d = d.unstack("attributs").rename(index=NOMS).sort_values("2026")
    fig, ax = plt.subplots(figsize=(7, 4))
    y = range(len(d))
    ax.barh([i + 0.2 for i in y], 100 * d["2022"], height=0.38, label="Attributs 2022 (5)", color="#9aa5b1")
    ax.barh([i - 0.2 for i in y], 100 * d["2026"], height=0.38, label="Attributs 2026", color="#0f766e")
    ax.set_yticks(list(y), d.index)
    ax.set_xlim(40, 100)
    ax.set_xlabel("Exactitude équilibrée (%) · tâche ABCD contre E")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(chemin, dpi=160)
    plt.close(fig)


def ecrire_rapport(r2022: pd.DataFrame, r2026: pd.DataFrame, sortie: Path) -> None:
    sortie = Path(sortie)
    r2026 = r2026.astype({"attributs": str})  # "2022"/"2026" relus comme entiers depuis un CSV
    figure(r2026, sortie / "comparatif_abcd_e.png")
    texte = [
        "# Résultats",
        "",
        "## Protocole 2022 (reproduction du rapport)",
        "",
        "Fenêtres d'environ 1000 échantillons sur signaux concaténés, découpage aléatoire 67/33 "
        "répété 100 fois.",
        "",
        tableau_2022(r2022),
        "",
        "## Protocole 2026 (validation croisée par enregistrement)",
        "",
        "Exactitude équilibrée moyenne (5 plis × répétitions). Aucun enregistrement n'est à la fois en "
        "apprentissage et en test.",
        "",
        tableau_2026(r2026),
        "",
        "![Comparatif ABCD contre E](comparatif_abcd_e.png)",
        "",
    ]
    (sortie / "RESULTATS.md").write_text("\n".join(texte), encoding="utf-8")
