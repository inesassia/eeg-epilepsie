# CHB-MIT : référence (attributs V2 par voie + gradient boosting)

Patients : chb01, chb02, chb03, chb05, chb08. Protocole *leave-one-patient-out* : chaque patient est testé par un
modèle entraîné uniquement sur les autres.

- Fenêtres de 4 s, pas de 2 s, 18 voies bipolaires, filtre
  0,5–50 Hz ; 29 attributs par voie (522 au total).
- Alarme : probabilité ≥ 0,5, au moins 3 fenêtres positives sur les 4 dernières ;
  alarmes à moins de 60 s fusionnées. Une crise est détectée si une alarme tombe entre
  30 s avant son début et 60 s après sa fin.
- AUC et AUPRC : au niveau de la fenêtre ; la ligne « ensemble » en donne la moyenne par patient.

| Patient | Heures | Crises | Détectées | Fausses alarmes / h | Latence médiane (s) | AUC | AUPRC |
|---|---|---|---|---|---|---|---|
| chb01 | 40,6 | 7 | 6 | 0,1 | 20,5 | 0,973 | 0,491 |
| chb02 | 35,3 | 3 | 3 | 0,6 | 14,0 | 0,985 | 0,584 |
| chb03 | 38,0 | 7 | 2 | 0,0 | 54,5 | 0,917 | 0,259 |
| chb05 | 39,0 | 5 | 5 | 7,3 | -30,0 | 0,849 | 0,025 |
| chb08 | 20,0 | 5 | 5 | 1,1 | 11,0 | 0,925 | 0,523 |
| ensemble | 172,8 | 27 | 21 | 1,9 | 14,0 | 0,930 | 0,376 |

Lecture : une latence négative signifie que l'alarme était déjà levée avant le début annoté de la
crise. Associée à beaucoup de fausses alarmes, elle indique une détection due au hasard plutôt qu'au
modèle : il faut lire « crises détectées » et « fausses alarmes / h » ensemble.

Compromis selon le seuil (indicatif, tous patients réunis) :

| Seuil | Crises détectées (%) | Fausses alarmes / h | Latence médiane (s) |
|---|---|---|---|
| 0,3 | 85,2 | 2,33 | 12,0 |
| 0,4 | 77,8 | 2,04 | 12,0 |
| 0,5 | 77,8 | 1,93 | 14,0 |
| 0,6 | 77,8 | 1,76 | 14,0 |
| 0,7 | 66,7 | 1,66 | 12,5 |
| 0,8 | 66,7 | 1,59 | 15,5 |
| 0,9 | 55,6 | 1,51 | 12,0 |
