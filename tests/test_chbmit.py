"""Tests de la chaîne CHB-MIT sur des fichiers synthétiques (aucune donnée réelle n'est nécessaire)."""

import numpy as np
import pandas as pd
import pyedflib
import pytest

from eegseizure import chbmit
from eegseizure.chbmit import FS, VOIES, Donnees, etiqueter, fenetres, harmoniser, lire_edf, lire_resume
from eegseizure.evaluation_chbmit import (
    PostTraitement,
    alarmes,
    balayage_seuil,
    evenements,
    leave_one_patient_out,
    scorer_fichier,
    tableau,
)

RESUME = """Data Sampling Rate: 256 Hz
*************************

File Name: chb99_01.edf
File Start Time: 11:42:54
File End Time: 12:42:54
Number of Seizures in File: 0

File Name: chb99_02.edf
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb99_03.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 10 seconds
Seizure 1 End Time:  20 seconds
Seizure 2 Start Time:   30 seconds
Seizure 2 End Time:   45 seconds
"""


def test_resume_accepte_les_trois_ecritures():
    r = lire_resume(RESUME, "chb99")
    assert r["chb99_01.edf"].crises == []
    assert r["chb99_02.edf"].crises == [(2996, 3036)]
    assert r["chb99_03.edf"].crises == [(10, 20), (30, 45)]


def test_harmoniser_voies_bipolaires_en_double_et_dans_le_desordre():
    rng = np.random.default_rng(0)
    signaux = {v: rng.normal(size=10) for v in reversed(VOIES)}
    signaux["T8-P8-1"] = np.zeros(10)  # doublon : on garde la première occurrence
    sortie = harmoniser(signaux)
    assert sortie.shape == (18, 10)
    np.testing.assert_array_equal(sortie[VOIES.index("FP1-F7")], signaux["FP1-F7"])


@pytest.mark.parametrize("suffixe", ["-CS2", ""])
def test_harmoniser_reconstruit_le_bipolaire_depuis_le_referentiel(suffixe):
    electrodes = sorted({e for v in VOIES for e in v.split("-")})
    rng = np.random.default_rng(1)
    valeurs = {e: rng.normal(size=10) for e in electrodes}
    signaux = {("01" if e == "O1" else e) + suffixe: valeurs[e] for e in electrodes}  # « 01 » pour O1
    sortie = harmoniser(signaux)
    np.testing.assert_allclose(sortie[VOIES.index("P7-O1")], valeurs["P7"] - valeurs["O1"])


def test_harmoniser_signale_une_voie_manquante():
    with pytest.raises(KeyError):
        harmoniser({"FP1-F7": np.zeros(3)})


def ecrire_edf(chemin, signaux: dict[str, np.ndarray]):
    entetes = [
        {"label": nom, "dimension": "uV", "sample_frequency": FS, "physical_max": 2000.0,
         "physical_min": -2000.0, "digital_max": 32767, "digital_min": -32768}
        for nom in signaux
    ]
    with pyedflib.EdfWriter(str(chemin), len(signaux), file_type=pyedflib.FILETYPE_EDF) as w:
        w.setSignalHeaders(entetes)
        w.writeSamples(list(signaux.values()))


def faux_enregistrement(secondes: int, crises=(), graine=0) -> dict[str, np.ndarray]:
    """18 voies de bruit, plus une oscillation ample à 3 Hz pendant les crises, une voie factice « - »."""
    rng = np.random.default_rng(graine)
    t = np.arange(secondes * FS) / FS
    x = rng.normal(0, 20, size=(18, t.size))
    for d, f in crises:
        m = (t >= d) & (t < f)
        x[:, m] += 300 * np.sin(2 * np.pi * 3 * t[m])
    signaux = dict(zip(VOIES, x, strict=True))
    signaux["-"] = np.zeros(t.size)
    return signaux


def test_lire_edf_synthetique(tmp_path):
    sig = faux_enregistrement(8)
    ecrire_edf(tmp_path / "a.edf", sig)
    x = lire_edf(tmp_path / "a.edf")
    assert x.shape == (18, 8 * FS)
    np.testing.assert_allclose(x[3], sig[VOIES[3]], atol=0.1)  # quantification sur 16 bits


def test_fenetres_et_etiquettes():
    x = np.arange(2 * 20 * FS, dtype=float).reshape(2, 20 * FS)
    fen, y, t0 = fenetres(x, [(9.0, 11.0)])
    assert fen.shape == (9, 2, 4 * FS)  # (20 - 4) / 2 + 1
    np.testing.assert_array_equal(t0, np.arange(9) * 2.0)
    np.testing.assert_array_equal(fen[1, 0], x[0, 2 * FS: 6 * FS])
    # fenêtres [6,10), [8,12), [10,14) recouvrent la crise [9, 11)
    np.testing.assert_array_equal(np.flatnonzero(y), [3, 4, 5])
    np.testing.assert_array_equal(etiqueter(t0, []), np.zeros(9))


def test_alarme_k_sur_n_est_causale():
    p = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1], float)
    a = alarmes(p, 0.5, k=3, n=4)
    assert list(np.flatnonzero(a)) == [4, 10]
    # modifier le futur ne change pas les alarmes passées
    p2 = p.copy()
    p2[5:] = 1
    assert (alarmes(p2, 0.5, 3, 4)[:5] == a[:5]).all()


def test_evenements_fusionnes():
    t = np.arange(10) * 10.0
    a = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 1], bool)
    assert evenements(a, t, fusion=30) == [(0.0, 10.0), (80.0, 90.0)]
    assert evenements(a, t, fusion=100) == [(0.0, 90.0)]


def test_scorer_fichier_detection_fausse_alarme_et_latence():
    t0 = np.arange(0, 1000, 2.0)
    proba = np.zeros_like(t0)
    proba[(t0 >= 500) & (t0 < 540)] = 0.9   # crise [500, 540) détectée
    proba[(t0 >= 100) & (t0 < 110)] = 0.9   # fausse alarme loin de toute crise
    s = scorer_fichier(proba, t0, [(500, 540)], duree_s=3600, pt=PostTraitement(k=3, n=4))
    assert (s.crises, s.detectees, s.fausses_alarmes) == (1, 1, 1)
    # 3e fenêtre positive : début 504 s, décision à la fin de la fenêtre, 508 s → latence 8 s
    assert s.latences == [8.0]
    assert s.heures == 1.0


def test_crise_manquee():
    t0 = np.arange(0, 200, 2.0)
    s = scorer_fichier(np.zeros_like(t0), t0, [(50, 60)], duree_s=200)
    assert (s.detectees, s.fausses_alarmes, s.latences) == (0, 0, [])


def faux_patient(graine: int) -> Donnees:
    """Deux attributs : le premier est élevé pendant les crises."""
    rng = np.random.default_rng(graine)
    t0 = np.arange(0, 3600, 2.0)
    crises = [[(1000.0, 1060.0)], [(2000.0, 2050.0)]]
    xs, ys = [], []
    for c in crises:
        y = etiqueter(t0, c)
        xs.append(np.column_stack([rng.normal(size=len(t0)) + 4 * y, rng.normal(size=len(t0))]))
        ys.append(y)
    return Donnees(np.concatenate(xs).astype(np.float32), np.concatenate(ys), np.r_[t0, t0],
                   np.repeat([0, 1], len(t0)), ["a.edf", "b.edf"], np.array([3600.0, 3600.0]), crises)


def test_leave_one_patient_out_ne_voit_jamais_le_patient_teste():
    donnees = {f"chb9{i}": faux_patient(i) for i in range(3)}
    vus = []

    class Espion:
        def fit(self, x, y):
            vus.append(len(y))
            from eegseizure.evaluation_chbmit import gradient_boosting
            self.m = gradient_boosting().fit(x, y)
            return self

        def predict_proba(self, x):
            return self.m.predict_proba(x)

    probas = leave_one_patient_out(donnees, Espion, verbeux=False)
    taille_patient = len(donnees["chb90"].y)
    assert vus == [2 * taille_patient] * 3  # deux patients à l'apprentissage, jamais le troisième
    tab = tableau(donnees, probas)
    ensemble = tab.iloc[-1]
    assert ensemble["patient"] == "ensemble" and ensemble["crises"] == 6
    assert ensemble["crises_detectees"] == 6
    assert ensemble["auc"] > 0.95
    assert len(balayage_seuil(donnees, probas)) == 7


def test_preparer_patient_de_bout_en_bout_avec_cache(tmp_path, monkeypatch):
    dossier = tmp_path / "chbmit" / "chb99"
    dossier.mkdir(parents=True)
    (dossier / "chb99-summary.txt").write_text(
        "File Name: chb99_01.edf\nSeizure Start Time: 10 seconds\nSeizure End Time: 20 seconds\n")
    ecrire_edf(dossier / "chb99_01.edf", faux_enregistrement(30, [(10, 20)]))
    ecrire_edf(dossier / "chb99_02.edf", faux_enregistrement(30, graine=1))  # absent du résumé
    d = chbmit.preparer_patient("chb99", tmp_path / "chbmit", tmp_path / "cache", verbeux=False)
    assert d.x.shape == (2 * 14, 18 * 29)
    assert d.y.sum() == 6 and d.y[14:].sum() == 0
    assert d.crises == [[(10.0, 20.0)], []]
    np.testing.assert_array_equal(d.durees, [30.0, 30.0])

    # Second appel : tout vient du cache, le fichier EDF n'est plus lu.
    monkeypatch.setattr(chbmit, "lire_edf", lambda *_: pytest.fail("cache ignoré"))
    d2 = chbmit.preparer_patient("chb99", tmp_path / "chbmit", tmp_path / "cache", verbeux=False)
    np.testing.assert_array_equal(d.x, d2.x)


def test_commande_chbmit_evaluer_de_bout_en_bout(tmp_path):
    from eegseizure.__main__ import main

    for i, patient in enumerate(["chb98", "chb99"]):
        dossier = tmp_path / "chbmit" / patient
        dossier.mkdir(parents=True)
        (dossier / f"{patient}-summary.txt").write_text(
            f"File Name: {patient}_01.edf\nSeizure Start Time: 20 seconds\nSeizure End Time: 40 seconds\n")
        ecrire_edf(dossier / f"{patient}_01.edf", faux_enregistrement(60, [(20, 40)], graine=i))
        ecrire_edf(dossier / f"{patient}_02.edf", faux_enregistrement(60, graine=10 + i))
    # patients_disponibles ne connaît que chb01 à chb24 : on passe la liste explicitement
    main(["chbmit-evaluer", "--patients", "chb98", "chb99", "--dossier", str(tmp_path / "chbmit"),
          "--cache", str(tmp_path / "cache"), "--sortie", str(tmp_path / "res"), "--processus", "1"])
    tab = pd.read_csv(tmp_path / "res" / "reference_lopo.csv")
    assert list(tab["patient"]) == ["chb98", "chb99", "ensemble"]
    assert tab.iloc[-1]["crises"] == 2
    assert "Fausses alarmes / h" in (tmp_path / "res" / "reference_lopo.md").read_text()
