# Détection de crises épileptiques sur signaux EEG

[![tests](https://github.com/inesassia/eeg-epilepsie/actions/workflows/tests.yml/badge.svg)](https://github.com/inesassia/eeg-epilepsie/actions/workflows/tests.yml)

> **Historique.** Projet de fin d'études de Licence Génie Logiciel & Systèmes d'Information,
> **soutenu le 4 juin 2022** à la Faculté des Sciences de Gabès (Tunisie).
> Le code d'origine est conservé sans modification dans [`original_2022/`](original_2022).
> Le projet a été **repris, modernisé et publié en 2026** : nouvelle architecture, évaluation plus
> rigoureuse, nouveaux attributs et nouveaux modèles.

**Démo en ligne :** [huggingface.co/spaces/inesassia/eeg-epilepsie-demo](https://huggingface.co/spaces/inesassia/eeg-epilepsie-demo)

*English summary below.*

## En bref

À partir d'un signal EEG d'environ 6 secondes, le modèle indique s'il s'agit d'une crise épileptique.

| | 2022 | 2026 |
|---|---|---|
| Attributs | 5 statistiques | 29 : statistiques, Hjorth, bandes de fréquence, ondelettes |
| Modèles | SVM linéaire, K-NN, K-means | les mêmes (corrigés) + SVM RBF, forêt aléatoire, gradient boosting |
| Évaluation | découpage aléatoire des fenêtres | validation croisée **par enregistrement** (aucune fuite) |
| Crise contre tout le reste (ABCD-E) | 93,2 %\* | **98,1 %** (gradient boosting) |
| Cas le plus difficile (D-E) | 94,6 %\* | **98,1 %** (gradient boosting) |

\* SVM linéaire de 2022, réévalué avec le protocole strict. Exactitude équilibrée, moyenne de 15 évaluations.

![Comparatif des modèles et des attributs](results/comparatif_abcd_e.png)

Pour la tâche ABCD-E, le meilleur modèle détecte **97,1 % des crises** (sensibilité) pour
**0,8 % de fausses alarmes** (spécificité 99,2 %), avec une AUC de 0,999.
Tous les chiffres sont dans [`results/RESULTATS.md`](results/RESULTATS.md).

## Les données

Base publique de l'Université de Bonn (Andrzejak et al., 2001) : 5 ensembles de 100 enregistrements
mono-canal de 23,6 s, échantillonnés à 173,61 Hz.

| Ensemble | Contenu |
|---|---|
| A | Sujets sains, électrodes de surface, yeux ouverts |
| B | Sujets sains, électrodes de surface, yeux fermés |
| C | Patients hors crise, hémisphère opposé à la zone épileptogène |
| D | Patients hors crise, zone épileptogène |
| E | Patients pendant une crise |

Les données **ne sont pas incluses** dans ce dépôt. La commande `eegseizure telecharger` les récupère
depuis la [page officielle](https://www.ukbonn.de/epileptologie/arbeitsgruppen/ag-lehnertz-neurophysik/downloads/),
qui demande de citer :

> Andrzejak RG, Lehnertz K, Rieke C, Mormann F, David P, Elger CE (2001). Indications of nonlinear
> deterministic and finite dimensional structures in time series of brain electrical activity: Dependence
> on recording region and brain state. *Phys. Rev. E*, 64, 061907.

## Utilisation

```bash
git clone https://github.com/inesassia/eeg-epilepsie && cd eeg-epilepsie
uv sync                       # installe l'environnement (Python 3.10+)
uv run eegseizure telecharger # télécharge la base dans data/bonn
uv run eegseizure evaluer     # protocoles 2022 et 2026, résultats dans results/
uv run pytest                 # tests
uv run --extra demo python app.py  # interface web sur http://localhost:7860
```

## Tester avec votre propre EEG

Deux versions de l'interface existent :

- **En ligne** ([démo Hugging Face](https://huggingface.co/spaces/inesassia/eeg-epilepsie-demo)) : on explore
  l'analyse, calculée à l'avance, des 100 enregistrements que le modèle n'a jamais vus.
- **En local, interactive** (`app.py`) : elle remplace l'interface Tkinter de 2022. En plus des
  enregistrements de la base, elle permet de **déposer votre propre signal EEG** :
  - fichier `.txt` ou `.csv`, une valeur par ligne (en µV), au moins 6 secondes de signal ;
  - signal mono-canal ; si la fréquence d'échantillonnage n'est pas 173,61 Hz, indiquez-la et le signal
    est rééchantillonné automatiquement ;
  - deux fichiers d'exemple sont proposés pour voir le format attendu.

```bash
uv sync --extra demo
uv run --extra demo python app.py   # puis ouvrir http://localhost:7860
```

Au premier lancement, la base de Bonn est téléchargée automatiquement depuis sa source officielle.

Pour régénérer la démo en ligne : `uv run python space/statique/generer.py`.

## Ce qui a changé depuis 2022

En relisant le code de 2022, plusieurs points méritaient d'être corrigés. Le détail est dans
[`original_2022/README.md`](original_2022/README.md).

1. **Une évaluation sans fuite.** En 2022, les fenêtres d'un même enregistrement pouvaient se retrouver
   à la fois en apprentissage et en test, ce qui rend les scores optimistes. Chaque enregistrement est
   maintenant entièrement d'un seul côté (`StratifiedGroupKFold`, 5 plis, 3 répétitions).
2. **De nouveaux attributs**, comme l'annonçait la conclusion du rapport de 2022 : paramètres de Hjorth,
   longueur de ligne, puissances relatives des bandes delta à gamma, entropie spectrale, énergie des
   sous-bandes d'ondelettes (db4, 5 niveaux).
3. **Des modèles corrigés.** Le nombre de voisins du K-NN est choisi par validation croisée. Chaque
   cluster du K-means est associé à une classe, ce qui explique en grande partie ses 55 % de 2022.
4. **Des modèles récents** : SVM à noyau RBF, forêt aléatoire, gradient boosting.
5. **Un code testé** : paquet Python, ligne de commande, tests automatiques et intégration continue.

Le protocole de 2022 est aussi reproduit à l'identique : on retrouve les résultats du rapport
(SVM linéaire : 99,9 / 97,9 / 98,3 / 95,2 % contre 99,9 / 97,8 / 98,3 / 95,2 % publiés).

## V3 (en cours) : EEG cliniques continus (CHB-MIT)

La base de Bonn est propre, mono-canal et découpée en segments courts. La V3 passe à des EEG d'hôpital
**continus et multicanaux**, évalués sur des **patients jamais vus**, avec les mesures qu'utiliserait un
neurologue : crises détectées, fausses alarmes par heure et latence de détection.

**Données.** [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/) (PhysioNet) :
EEG de surface d'enfants suivis au Children's Hospital Boston, 24 cas, 686 fichiers EDF à 256 Hz,
198 crises annotées, 45,7 Go. Licence Open Data Commons Attribution v1.0. Les données ne sont pas
incluses dans ce dépôt. Toute utilisation doit citer :

> Guttag J. (2010). CHB-MIT Scalp EEG Database (version 1.0.0). PhysioNet.
> https://doi.org/10.13026/C2K01R
>
> Shoeb A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and
> Treatment*. Thèse de doctorat, Massachusetts Institute of Technology. http://hdl.handle.net/1721.1/54669

ainsi que la citation standard de PhysioNet indiquée sur la page de la base.

**Chaîne.** Les 18 voies bipolaires communes à tous les patients sont conservées. Les fichiers en
montage référentiel sont convertis en voies bipolaires. Le signal est filtré entre 0,5 et 50 Hz, puis
découpé en fenêtres de 4 s avec un pas de 2 s. Les 29 attributs de la V2 sont calculés sur chaque voie,
puis un gradient boosting est entraîné avec pondération des classes. L'évaluation suit un protocole
*leave-one-patient-out* : chaque patient est testé par un modèle entraîné sur les autres. Une alarme
est levée quand 3 fenêtres sur les 4 dernières sont positives.

```bash
uv run eegseizure chbmit-telecharger --patients chb01 chb02 chb03 chb05 chb08  # ou --tous (45,7 Go)
uv run eegseizure chbmit-evaluer   # résultats dans results/v3/
```

**Résultats de la référence** (24 cas, 983 h d'enregistrement, 198 crises, chaque patient jamais vu
à l'apprentissage) : **123 crises détectées sur 198 (62 %)**, **2,1 fausses alarmes par heure**,
latence médiane de **10 s** après le début de la crise, AUC moyenne de 0,87. Les écarts entre patients
sont très grands. Chez 8 patients, toutes les crises sont détectées avec moins d'une fausse alarme par
heure. À l'inverse, chb15 (0 crise détectée sur 20), chb12, chb13, chb14 et chb20 résistent au modèle
générique. Chez chb05, chb06 et chb09, les « détections » s'accompagnent de 3 à 9 fausses alarmes par
heure, avec une alarme souvent déjà levée avant la crise : elles sont surtout dues au hasard. Détails
dans [`results/v3/reference_lopo.md`](results/v3/reference_lopo.md).

Ces chiffres sont plus bas qu'avec la base de Bonn, et c'est attendu : le modèle ne connaît pas le
patient testé, et il doit traiter des heures d'EEG continu, artefacts compris. Prochaines étapes :
un réseau spécialisé (EEGNet) et un modèle de fondation EEG adapté par fine-tuning.

## Limites

- La base de Bonn est mono-canal, et ses segments ont été sélectionnés sans artefacts. Les scores
  obtenus ici sont donc bien plus élevés que sur des enregistrements cliniques continus.
- Ce projet est un travail d'étude et de recherche. Ce n'est **pas un dispositif médical**.

## Structure

```
original_2022/         code de 2022, inchangé
src/eegseizure/
  data.py              téléchargement, chargement et découpage en fenêtres
  features.py          attributs 2022 et 2026
  models.py            modèles comparés
  evaluation.py        protocoles 2022 (reproduction) et 2026 (par enregistrement)
  chbmit.py            CHB-MIT : téléchargement, annotations, lecture EDF, voies, fenêtres, attributs
  evaluation_chbmit.py leave-one-patient-out, alarmes et métriques par crise
  report_chbmit.py     tableaux CHB-MIT
  report.py            tableaux et figure
tests/                 tests sur signaux synthétiques
results/               résultats de l'évaluation (results/v3/ : CHB-MIT)
app.py                 interface web interactive (locale)
space/statique/        démo statique publiée sur Hugging Face
```

---

## English summary

Epileptic seizure detection from single-channel EEG (Bonn University dataset). Originally my
undergraduate final-year project, **defended on 4 June 2022** (Faculty of Sciences of Gabès, Tunisia);
the original code is kept unchanged in `original_2022/`. In **2026** I refactored it into a tested Python
package, replaced the leaky window-level split with record-level grouped cross-validation, added
time, frequency and wavelet features, fixed the K-NN and K-means baselines, and compared them with
modern models. Seizure vs. all (ABCD-E): **98.1 % balanced accuracy, 97.1 % sensitivity, 99.2 %
specificity, AUC 0.999** with gradient boosting. Data are not redistributed; please cite
Andrzejak et al. (2001) when using them. Online demo on Hugging Face; the interactive local app
(`app.py`) also lets you upload your own single-channel EEG.

## Autrice

Ines Assia HOUNKPONOU · [Portfolio](https://ines-hounkponou.vercel.app) · Code sous licence MIT. La licence
couvre le code uniquement : les données EEG de l'Université de Bonn ne sont pas incluses dans ce dépôt.
