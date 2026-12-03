"""Tests sur données synthétiques : ils ne dépendent pas de la base de Bonn (non redistribuée)."""

import statistics

import numpy as np
import pytest
from scipy.io import savemat
from scipy.stats import kurtosis

from eegseizure.data import ENSEMBLES, LONGUEUR, charger, fenetres
from eegseizure.evaluation import _segmentation_2022, jeu_tache, preparer, protocole_2026
from eegseizure.features import attributs_2022, attributs_2026, noms_2026
from eegseizure.models import KMeansEtiquete


def faux_jeu(n_enr=12, rng=None):
    """Ensembles A à E : bruit, avec des oscillations lentes et amples pour E (crise)."""
    rng = rng or np.random.default_rng(0)
    t = np.arange(LONGUEUR) / 173.61
    out = {}
    for ens in ENSEMBLES:
        bruit = rng.normal(0, 20, size=(n_enr, LONGUEUR))
        if ens == "E":
            bruit += 200 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, 6, size=(n_enr, 1)))
        out[ens] = bruit
    return out


def test_fenetres_ne_melangent_pas_les_enregistrements():
    sig = np.arange(3 * LONGUEUR, dtype=float).reshape(3, LONGUEUR)
    x, g = fenetres(sig, 1024)
    assert x.shape == (12, 1024)
    assert list(g) == [0] * 4 + [1] * 4 + [2] * 4
    for fen, enr in zip(x, g, strict=True):
        assert enr * LONGUEUR <= fen[0] and fen[-1] < (enr + 1) * LONGUEUR


def test_segmentation_2022_conserve_la_particularite_d_origine():
    fen = _segmentation_2022(np.arange(5000.0))
    assert len(fen[0]) == 1000 and all(len(f) == 999 for f in fen[1:])
    assert fen[1][0] == 1001  # un échantillon sauté


def test_attributs_2022_identiques_au_code_d_origine():
    w = np.random.default_rng(1).normal(size=1000)
    m = statistics.mean(w)
    attendu = [m, statistics.pstdev(w, m), statistics.pvariance(w, m), kurtosis(w), np.percentile(w, 75)]
    np.testing.assert_allclose(attributs_2022(w[None])[0], attendu, rtol=1e-9)


def test_attributs_2026_finis_et_nommes():
    x = np.random.default_rng(2).normal(size=(5, 1024))
    a = attributs_2026(x)
    assert a.shape == (5, len(noms_2026()))
    assert np.isfinite(a).all()


def test_kmeans_etiquete_associe_les_bonnes_classes():
    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(0, 0.1, (30, 2)), rng.normal(5, 0.1, (30, 2))])
    y = np.r_[np.ones(30, int), np.zeros(30, int)]  # étiquettes « inversées » volontairement
    modele = KMeansEtiquete().fit(x, y)
    assert (modele.predict(x) == y).all()
    assert modele.predict_proba(x).shape == (60, 2)


def test_charger_mat_au_format_2022(tmp_path):
    donnees = faux_jeu(2)
    for ens, sig in donnees.items():
        savemat(tmp_path / f"{ens}.mat", {f"data{ens}": sig.reshape(1, -1)})
    relu = charger(tmp_path)
    for ens in ENSEMBLES:
        np.testing.assert_allclose(relu[ens], donnees[ens])


def test_taches_et_groupes():
    prep = preparer(faux_jeu(4), "2022")
    x, y, g = jeu_tache(prep, "ABCD-E")
    assert x.shape[0] == len(y) == len(g) == 5 * 4 * 4
    assert y.sum() == 4 * 4
    assert len(set(g)) == 5 * 4  # un groupe par enregistrement, distinct entre ensembles


@pytest.mark.parametrize("jeu", ["2022", "2026"])
def test_protocole_2026_sans_fuite_et_performant(jeu):
    res = protocole_2026(faux_jeu(), modeles=["svm_lineaire"], jeux=[jeu], taches=["A-E"],
                         repetitions=1, plis=3)
    assert len(res) == 3
    assert res["exactitude_equilibree"].mean() > 0.9


def test_charger_txt_ignore_fichiers_caches_et_casse(tmp_path):
    rng = np.random.default_rng(4)
    for ens in ENSEMBLES:
        d = tmp_path / ens
        d.mkdir()
        ext = ".TXT" if ens == "C" else ".txt"
        for i in range(2):
            np.savetxt(d / f"{ens}{i:03d}{ext}", rng.integers(-100, 100, LONGUEUR), fmt="%d")
        (d / f"._{ens}000.txt").write_bytes(b"\x00\xa2 metadonnees macOS")
    donnees = charger(tmp_path)
    assert all(donnees[e].shape == (2, LONGUEUR) for e in ENSEMBLES)


def test_demo_ne_montre_que_des_enregistrements_jamais_vus():
    from eegseizure.demo import construire, predire

    donnees = faux_jeu(10)
    demo = construire(donnees, part_test=0.2)
    for ens in ENSEMBLES:
        assert len(demo.test[ens]) == 2
        for sig, idx in zip(demo.test[ens], demo.indices_test[ens], strict=True):
            np.testing.assert_array_equal(sig, donnees[ens][idx])
    pred = predire(demo.modele, demo.test["E"][0])
    assert pred.probabilites.shape == (4,) and pred.crise
    with pytest.raises(ValueError):
        predire(demo.modele, np.zeros(100))
