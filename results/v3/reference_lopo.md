# CHB-MIT : référence (attributs V2 par voie + gradient boosting)

Patients : chb01, chb02, chb03, chb04, chb05, chb06, chb07, chb08, chb09, chb10, chb11, chb12, chb13, chb14, chb15, chb16, chb17, chb18, chb19, chb20, chb21, chb22, chb23, chb24. Protocole *leave-one-patient-out* : chaque patient est testé par un
modèle entraîné uniquement sur les autres.

- Fenêtres de 4 s, pas de 2 s, 18 voies bipolaires, filtre
  0,5–50 Hz ; 29 attributs par voie (522 au total).
- Alarme : probabilité ≥ 0,5, au moins 3 fenêtres positives sur les 4 dernières ;
  alarmes à moins de 60 s fusionnées. Une crise est détectée si une alarme tombe entre
  30 s avant son début et 60 s après sa fin.
- AUC et AUPRC : au niveau de la fenêtre ; la ligne « ensemble » en donne la moyenne par patient.

| Patient | Heures | Crises | Détectées | Fausses alarmes / h | Latence médiane (s) | AUC | AUPRC |
|---|---|---|---|---|---|---|---|
| chb01 | 40,6 | 7 | 6 | 0,9 | 11,5 | 0,939 | 0,318 |
| chb02 | 35,3 | 3 | 3 | 1,1 | 14,0 | 0,989 | 0,485 |
| chb03 | 38,0 | 7 | 7 | 0,4 | 6,0 | 0,991 | 0,562 |
| chb04 | 156,1 | 4 | 4 | 0,1 | 24,5 | 0,955 | 0,349 |
| chb05 | 39,0 | 5 | 5 | 8,9 | -30,0 | 0,963 | 0,646 |
| chb06 | 66,7 | 10 | 10 | 4,1 | -30,0 | 0,700 | 0,001 |
| chb07 | 67,1 | 3 | 3 | 2,1 | 2,0 | 0,991 | 0,753 |
| chb08 | 20,0 | 5 | 5 | 2,5 | 11,0 | 0,903 | 0,470 |
| chb09 | 67,9 | 4 | 4 | 3,3 | -30,0 | 0,960 | 0,726 |
| chb10 | 50,0 | 7 | 7 | 4,9 | -11,0 | 0,948 | 0,634 |
| chb11 | 34,8 | 3 | 3 | 0,7 | -3,0 | 0,959 | 0,804 |
| chb12 | 23,7 | 40 | 9 | 2,5 | 25,0 | 0,689 | 0,039 |
| chb13 | 33,0 | 12 | 6 | 5,7 | 13,0 | 0,557 | 0,008 |
| chb14 | 26,0 | 8 | 4 | 5,9 | -23,0 | 0,429 | 0,002 |
| chb15 | 40,0 | 20 | 0 | 0,0 | – | 0,774 | 0,047 |
| chb16 | 19,0 | 10 | 4 | 5,4 | 30,0 | 0,785 | 0,004 |
| chb17 | 21,0 | 3 | 2 | 0,1 | 69,5 | 0,916 | 0,173 |
| chb18 | 35,6 | 6 | 5 | 0,4 | 19,0 | 0,941 | 0,194 |
| chb19 | 29,9 | 3 | 3 | 0,2 | 31,0 | 0,989 | 0,657 |
| chb20 | 27,6 | 8 | 3 | 2,2 | 20,0 | 0,676 | 0,022 |
| chb21 | 32,8 | 4 | 4 | 0,2 | 34,5 | 0,970 | 0,164 |
| chb22 | 31,0 | 3 | 3 | 0,4 | 11,0 | 0,997 | 0,791 |
| chb23 | 26,6 | 7 | 7 | 0,4 | 10,0 | 0,989 | 0,445 |
| chb24 | 21,3 | 16 | 16 | 0,7 | 9,0 | 0,857 | 0,542 |
| ensemble | 982,9 | 198 | 123 | 2,1 | 10,0 | 0,869 | 0,368 |

Lecture : une latence négative signifie que l'alarme était déjà levée avant le début annoté de la
crise. Associée à beaucoup de fausses alarmes, elle indique une détection due au hasard plutôt qu'au
modèle : il faut lire « crises détectées » et « fausses alarmes / h » ensemble.

Compromis selon le seuil (indicatif, tous patients réunis) :

| Seuil | Crises détectées (%) | Fausses alarmes / h | Latence médiane (s) |
|---|---|---|---|
| 0,3 | 75,3 | 2,81 | 9,0 |
| 0,4 | 70,2 | 2,35 | 9,0 |
| 0,5 | 62,1 | 2,09 | 10,0 |
| 0,6 | 56,1 | 1,98 | 10,0 |
| 0,7 | 50,5 | 1,86 | 11,0 |
| 0,8 | 45,5 | 1,75 | 11,0 |
| 0,9 | 37,9 | 1,44 | 12,0 |
