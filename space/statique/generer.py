"""Génère la démo statique (gratuite sur Hugging Face Spaces) dans space/statique/build.

Le modèle de `eegseizure.demo` analyse à l'avance les 100 enregistrements qu'il n'a jamais vus
(20 % de chaque ensemble). La page web n'a plus qu'à afficher ces résultats.

    uv run python space/statique/generer.py --donnees data/bonn
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from eegseizure import data
from eegseizure.demo import SEUIL, TAILLE, construire, predire
from eegseizure.report import NOMS

ICI = Path(__file__).parent
RACINE = ICI.parents[1]
DECIMATION = 2  # affichage uniquement : 1 point sur 2 suffit à l'œil


def resultats_2026() -> list[dict]:
    r = pd.read_csv(RACINE / "results/protocole_2026_detail.csv").astype({"attributs": str})
    m = r.groupby(["attributs", "tache", "modele"])["exactitude_equilibree"].mean().unstack("tache")
    return [{"attributs": a, "modele": NOMS[mod], **{t: round(float(v), 4) for t, v in row.items()}}
            for (a, mod), row in m.iterrows()]


def resultats_2022() -> list[dict]:
    r = pd.read_csv(RACINE / "results/protocole_2022.csv")
    return [{"tache": x.tache, "modele": NOMS[x.modele], "rapport": x.exactitude_rapport_2022,
             "reproduit": round(float(x.exactitude), 4)} for x in r.itertuples()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--donnees", default=str(RACINE / "data/bonn"))
    args = p.parse_args()

    demo = construire(data.charger(args.donnees))
    ensembles = {}
    for ens in data.ENSEMBLES:
        enr = []
        for sig, num in zip(demo.test[ens], demo.indices_test[ens], strict=True):
            pred = predire(demo.modele, sig)
            enr.append({"numero": int(num) + 1,
                        "signal": np.round(sig[::DECIMATION]).astype(int).tolist(),
                        "probas": [round(float(x), 4) for x in pred.probabilites]})
        ensembles[ens] = {"description": data.DESCRIPTION[ens], "enregistrements": enr}

    sortie = ICI / "build"
    shutil.rmtree(sortie, ignore_errors=True)
    sortie.mkdir(parents=True)
    contenu = {"fs": data.FS / DECIMATION, "taille_fenetre_s": TAILLE / data.FS, "seuil": SEUIL,
               "ensembles": ensembles, "resultats_2026": resultats_2026(), "resultats_2022": resultats_2022()}
    (sortie / "donnees.json").write_text(json.dumps(contenu, separators=(",", ":")), encoding="utf-8")
    for f in ("index.html", "README.md"):
        shutil.copy(ICI / f, sortie / f)
    shutil.copy(RACINE / "results/comparatif_abcd_e.png", sortie / "comparatif.png")
    justes = sum((np.mean(np.array(e["probas"]) >= SEUIL) >= 0.5) == (ens == "E")
                 for ens, v in ensembles.items() for e in v["enregistrements"])
    print(f"Démo statique générée dans {sortie} · {justes}/100 enregistrements correctement classés")


if __name__ == "__main__":
    main()
