"""Démonstration interactive : détection de crises épileptiques sur un signal EEG.

Lancer en local :  uv run --extra demo python app.py
"""

from __future__ import annotations

import sys
import tempfile
from fractions import Fraction
from pathlib import Path

# Sur Hugging Face Spaces, le paquet n'est pas installé : on l'importe depuis src/.
sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
import matplotlib
import numpy as np
from scipy.signal import resample_poly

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


def lire_signal(chemin: str) -> np.ndarray:
    """Fichier texte ou CSV : une valeur par ligne (si plusieurs colonnes, la première est utilisée)."""
    for sep in (None, ",", ";"):
        try:
            valeurs = np.loadtxt(chemin, dtype=float, delimiter=sep, ndmin=2)
            return valeurs[:, 0]
        except ValueError:
            continue
    raise gr.Error("Fichier illisible : il doit contenir uniquement des nombres, une valeur par ligne.")


def reechantillonner(signal: np.ndarray, fs: float) -> np.ndarray:
    if abs(fs - data.FS) < 0.01:
        return signal
    ratio = Fraction(data.FS / fs).limit_denominator(1000)
    return resample_poly(signal, ratio.numerator, ratio.denominator)


def analyser_fichier(chemin: str | None, fs: float):
    if not chemin:
        raise gr.Error("Ajoutez d'abord un fichier, ou cliquez sur un exemple.")
    if not fs or fs <= 0:
        raise gr.Error("Indiquez la fréquence d'échantillonnage de votre signal (en Hz).")
    signal = reechantillonner(lire_signal(chemin), float(fs))
    try:
        return resultat(signal)
    except ValueError as e:
        raise gr.Error(str(e)) from e


def creer_exemples() -> list[str]:
    """Deux enregistrements jamais vus à l'entraînement, à télécharger ou à tester d'un clic."""
    dossier = Path(tempfile.mkdtemp(prefix="eeg-exemples-"))
    chemins = []
    for ens, nom in (("E", "exemple_avec_crise.txt"), ("A", "exemple_sans_crise.txt")):
        chemin = dossier / nom
        np.savetxt(chemin, DEMO.test[ens][0], fmt="%g")
        chemins.append(str(chemin))
    return chemins


EXEMPLES = creer_exemples()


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
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                confiance = gr.Label(label="Probabilité moyenne", num_top_classes=2)
        graphique = gr.Plot(label="Analyse fenêtre par fenêtre")
        gr.Markdown(AVERTISSEMENT)

    with gr.Tab("Tester mon propre EEG"):
        gr.Markdown(
            "Déposez un signal EEG **mono-canal** au format texte ou CSV : une valeur par ligne "
            "(en µV). Il faut au moins 6 secondes de signal. S'il n'est pas échantillonné à 173,61 Hz, "
            "indiquez sa fréquence : il sera rééchantillonné automatiquement.\n\n"
            "Pas de fichier sous la main ? Cliquez sur un des deux exemples ci-dessous, ou téléchargez-le "
            "pour voir le format attendu."
        )
        with gr.Row():
            with gr.Column(scale=1):
                fichier = gr.File(label="Votre fichier EEG (.txt ou .csv)", file_types=[".txt", ".csv"],
                                  type="filepath")
                frequence = gr.Number(value=data.FS, label="Fréquence d'échantillonnage (Hz)", minimum=1)
                bouton_fichier = gr.Button("Analyser mon fichier", variant="primary")
                gr.Examples([[c] for c in EXEMPLES], inputs=fichier,
                            label="Exemples (cliquez pour les charger)")
                gr.File(EXEMPLES, label="Télécharger les exemples", interactive=False)
            with gr.Column(scale=2):
                verdict_f = gr.Markdown()
                confiance_f = gr.Label(label="Probabilité moyenne", num_top_classes=2)
        graphique_f = gr.Plot(label="Analyse fenêtre par fenêtre")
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
    sorties_f = [verdict_f, confiance_f, graphique_f]
    bouton_fichier.click(analyser_fichier, [fichier, frequence], sorties_f)
    fichier.upload(analyser_fichier, [fichier, frequence], sorties_f)
    app.load(analyser, [ensemble, enregistrement], sorties)

if __name__ == "__main__":
    app.launch(theme=gr.themes.Soft(primary_hue="teal"))
