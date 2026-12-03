"""Démonstration interactive : détection de crises épileptiques sur un signal EEG.

Lancer en local :  uv run --extra demo python app.py
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eegseizure import data  # noqa: E402
from eegseizure.demo import SEUIL, Demo, construire, libelle, predire  # noqa: E402

RACINE = Path(__file__).parent
ROUGE, VERT, ENCRE = "#c2410c", "#0f766e", "#1c1f24"


def charger_donnees() -> dict[str, np.ndarray]:
    for dossier in (RACINE / "data/bonn", RACINE / "data/mat_2022"):
        try:
            return data.charger(dossier)
        except (FileNotFoundError, OSError):
            continue
    return data.charger(data.telecharger(RACINE / "data/bonn"))


DEMO: Demo = construire(charger_donnees())

CHOIX_ENSEMBLES = [(f"{e} · {data.DESCRIPTION[e]}", e) for e in data.ENSEMBLES]


def choix_enregistrements(ens: str):
    return [(libelle(ens, int(n)), i) for i, n in enumerate(DEMO.indices_test[ens])]


def figure(signal: np.ndarray, pred) -> plt.Figure:
    t = np.arange(len(signal)) / data.FS
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), height_ratios=[3, 1.3], sharex=True)
    for debut, p in zip(pred.debuts_s, pred.probabilites, strict=True):
        fin = debut + 1024 / data.FS
        couleur = ROUGE if p >= SEUIL else VERT
        ax1.axvspan(debut, fin, color=couleur, alpha=0.08 + 0.17 * (p if p >= SEUIL else 1 - p), lw=0)
        ax2.bar(debut + (fin - debut) / 2, 100 * p, width=(fin - debut) * 0.9, color=couleur)
    ax1.plot(t, signal, color=ENCRE, lw=0.6)
    ax1.set_ylabel("Amplitude (µV)")
    ax1.set_title("Signal EEG, découpé en fenêtres de 5,9 s", loc="left", fontsize=10)
    ax2.axhline(100 * SEUIL, color="#9aa5b1", ls="--", lw=0.8)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Crise (%)")
    ax2.set_xlabel("Temps (s)")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def resultat(signal: np.ndarray, verite: str | None = None):
    pred = predire(DEMO.modele, signal)
    titre = "Crise détectée" if pred.crise else "Pas de crise détectée"
    n_crise = int((pred.probabilites >= SEUIL).sum())
    texte = (f"## {titre}\n\n{n_crise} fenêtre(s) sur {len(pred.probabilites)} classée(s) « crise » · "
             f"confiance {100 * pred.confiance:.0f} %")
    if verite is not None:
        juste = (verite == "E") == pred.crise
        texte += (f"\n\n**Réalité :** ensemble {verite} ({data.DESCRIPTION[verite].lower()}) · "
                  + ("prédiction correcte ✓" if juste else "prédiction erronée ✗"))
    proba = float(pred.probabilites.mean())
    return texte, {"Crise": proba, "Pas de crise": 1 - proba}, figure(signal, pred)


def analyser(ens: str, i: int):
    return resultat(DEMO.test[ens][int(i)], ens)


def au_hasard():
    rng = np.random.default_rng()
    ens = str(rng.choice(list(data.ENSEMBLES)))
    i = int(rng.integers(len(DEMO.test[ens])))
    return (gr.update(value=ens), gr.update(choices=choix_enregistrements(ens), value=i),
            *analyser(ens, i))


def changer_ensemble(ens: str):
    return gr.update(choices=choix_enregistrements(ens), value=0)


def analyser_fichier(chemin: str | None):
    if not chemin:
        raise gr.Error("Ajoutez d'abord un fichier texte : une valeur par ligne, échantillonnée à 173,61 Hz.")
    try:
        signal = np.loadtxt(chemin, dtype=float).reshape(-1)
    except ValueError as e:
        raise gr.Error("Fichier illisible : il doit contenir uniquement des nombres, un par ligne.") from e
    try:
        return resultat(signal)
    except ValueError as e:
        raise gr.Error(str(e)) from e


def lire_resultats() -> str:
    md = RACINE / "results/RESULTATS.md"
    if not md.exists():
        return "Les résultats n'ont pas encore été calculés (`uv run eegseizure evaluer`)."
    return md.read_text(encoding="utf-8").replace("# Résultats\n", "").replace(
        "![Comparatif ABCD contre E](comparatif_abcd_e.png)", "")


INTRO = """# Détection de crises épileptiques sur EEG

Projet de fin d'études **soutenu le 4 juin 2022** (Faculté des Sciences de Gabès), **modernisé en 2026**.
Choisissez un enregistrement : le modèle (gradient boosting, 29 attributs) analyse le signal fenêtre par
fenêtre et indique s'il contient une crise.
Les enregistrements proposés **n'ont jamais été vus pendant l'entraînement**.
"""

AVERTISSEMENT = ("*Démonstration de recherche sur la base publique de l'Université de Bonn "
                 "(Andrzejak et al., 2001). Ce n'est pas un dispositif médical.*")

with gr.Blocks(title="Détection de crises épileptiques · EEG") as app:
    gr.Markdown(INTRO)
    with gr.Tab("Analyser un signal"):
        with gr.Row():
            with gr.Column(scale=1):
                ensemble = gr.Dropdown(CHOIX_ENSEMBLES, value="E", label="Ensemble")
                enregistrement = gr.Dropdown(choix_enregistrements("E"), value=0, label="Enregistrement")
                with gr.Row():
                    bouton = gr.Button("Analyser", variant="primary")
                    hasard = gr.Button("Au hasard")
                with gr.Accordion("Ou analyser votre propre signal", open=False):
                    fichier = gr.File(label="Fichier texte, une valeur par ligne (173,61 Hz)",
                                      file_types=[".txt"], type="filepath")
                    bouton_fichier = gr.Button("Analyser ce fichier")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                confiance = gr.Label(label="Probabilité moyenne", num_top_classes=2)
        graphique = gr.Plot(label="Analyse fenêtre par fenêtre")
        gr.Markdown(AVERTISSEMENT)

    with gr.Tab("Résultats 2022 → 2026"):
        gr.Image(str(RACINE / "results/comparatif_abcd_e.png"), show_label=False, container=False)
        gr.Markdown(lire_resultats())

    with gr.Tab("À propos"):
        gr.Markdown("""
### Les données
Base de l'Université de Bonn : 5 ensembles de 100 enregistrements EEG mono-canal de 23,6 s.
A et B : sujets sains (yeux ouverts, fermés). C et D : patients épileptiques hors crise.
E : patients pendant une crise.

### Ce qui a changé depuis 2022
Évaluation par enregistrement (aucune fuite entre apprentissage et test), 29 attributs au lieu de 5
(Hjorth, bandes de fréquence, ondelettes), modèles corrigés et modèles récents.

### Limites
Segments courts, mono-canal et sans artefacts : les performances sur des EEG cliniques continus seraient
plus basses. Prochaine étape : la base CHB-MIT (EEG continus multi-canaux).

Code : [github.com/inesassia/eeg-epilepsie](https://github.com/inesassia/eeg-epilepsie) ·
Autrice : Ines Assia HOUNKPONOU
""")

    sorties = [verdict, confiance, graphique]
    ensemble.change(changer_ensemble, ensemble, enregistrement)
    bouton.click(analyser, [ensemble, enregistrement], sorties)
    hasard.click(au_hasard, None, [ensemble, enregistrement, *sorties])
    bouton_fichier.click(analyser_fichier, fichier, sorties)
    app.load(analyser, [ensemble, enregistrement], sorties)

if __name__ == "__main__":
    app.launch(theme=gr.themes.Soft(primary_hue="teal"))
