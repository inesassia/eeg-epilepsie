"""Ligne de commande.

    eegseizure telecharger                 # récupère la base officielle dans data/bonn
    eegseizure evaluer --donnees data/bonn # lance les deux protocoles et écrit results/

    eegseizure chbmit-telecharger --patients chb01 chb02   # CHB-MIT, patient par patient (ou --tous)
    eegseizure chbmit-evaluer --patients chb01 chb02 chb03 # leave-one-patient-out, écrit results/v3/
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import data
from .evaluation import protocole_2022, protocole_2026, synthese
from .report import ecrire_rapport


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="eegseizure", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = p.add_subparsers(dest="commande", required=True)

    t = sous.add_parser("telecharger", help="Télécharge la base de Bonn depuis le site officiel")
    t.add_argument("--dossier", default="data/bonn")

    e = sous.add_parser("evaluer", help="Lance les protocoles 2022 et 2026")
    e.add_argument("--donnees", default="data/bonn", help="Dossier des .txt officiels ou des .mat de 2022")
    e.add_argument("--sortie", default="results")
    e.add_argument("--rapide", action="store_true", help="Moins d'itérations (vérification)")

    ct = sous.add_parser("chbmit-telecharger", help="Télécharge CHB-MIT depuis PhysioNet")
    ct.add_argument("--patients", nargs="*", default=[])
    ct.add_argument("--tous", action="store_true", help="Les 24 cas (45,7 Go)")
    ct.add_argument("--dossier", default="data/chbmit")

    ce = sous.add_parser("chbmit-evaluer", help="Référence CHB-MIT (leave-one-patient-out)")
    ce.add_argument("--patients", nargs="*", default=[], help="Par défaut : tous les patients téléchargés")
    ce.add_argument("--dossier", default="data/chbmit")
    ce.add_argument("--cache", default="data/cache_chbmit")
    ce.add_argument("--sortie", default="results/v3")
    ce.add_argument("--processus", type=int, default=4, help="Patients préparés en parallèle")

    args = p.parse_args(argv)
    if args.commande == "chbmit-telecharger":
        from . import chbmit

        patients = list(chbmit.PATIENTS) if args.tous else args.patients
        if not patients:
            p.error("indiquer --patients ou --tous")
        print(f"Données disponibles dans {chbmit.telecharger(patients, args.dossier)}")
        return
    if args.commande == "chbmit-evaluer":
        from .report_chbmit import evaluer_chbmit

        evaluer_chbmit(args.patients, args.dossier, args.cache, Path(args.sortie), args.processus)
        return
    if args.commande == "telecharger":
        print(f"Données disponibles dans {data.telecharger(args.dossier)}")
        return

    donnees = data.charger(args.donnees)
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    print("Protocole 2022 (reproduction)…")
    r2022 = protocole_2022(donnees, iterations=10 if args.rapide else 100)
    r2022.to_csv(sortie / "protocole_2022.csv", index=False)

    print("Protocole 2026 (validation croisée par enregistrement)…")
    r2026 = protocole_2026(donnees, repetitions=1 if args.rapide else 3)
    r2026.to_csv(sortie / "protocole_2026_detail.csv", index=False)
    synthese(r2026).to_csv(sortie / "protocole_2026.csv", index=False)

    ecrire_rapport(r2022, r2026, sortie)
    print(f"Résultats écrits dans {sortie}/")


if __name__ == "__main__":
    main()
