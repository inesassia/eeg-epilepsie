# Résultats

## Protocole 2022 (reproduction du rapport)

Fenêtres d'environ 1000 échantillons sur signaux concaténés, découpage aléatoire 67/33 répété 100 fois.

| Tâche | Modèle | Rapport 2022 | Reproduit | Sensibilité | Spécificité |
|---|---|---|---|---|---|
| A-E | SVM linéaire | 99.9 % | 99.9 % | 99.9 % | 100.0 % |
| A-E | K-NN | 92.9 % | 93.0 % | 86.3 % | 99.7 % |
| A-E | K-means | 56.3 % | 59.0 % | 49.0 % | 69.0 % |
| B-E | SVM linéaire | 97.8 % | 97.9 % | 95.9 % | 99.9 % |
| B-E | K-NN | 91.2 % | 91.3 % | 82.6 % | 99.9 % |
| B-E | K-means | 57.3 % | 54.0 % | 49.1 % | 59.0 % |
| C-E | SVM linéaire | 98.3 % | 98.3 % | 98.1 % | 98.6 % |
| C-E | K-NN | 91.0 % | 91.1 % | 82.3 % | 99.9 % |
| C-E | K-means | 55.2 % | 59.5 % | 48.9 % | 70.0 % |
| D-E | SVM linéaire | 95.2 % | 95.2 % | 94.5 % | 95.9 % |
| D-E | K-NN | 91.1 % | 91.2 % | 86.1 % | 96.2 % |
| D-E | K-means | 55.7 % | 56.8 % | 49.1 % | 64.6 % |

## Protocole 2026 (validation croisée par enregistrement)

Exactitude équilibrée moyenne (5 plis × répétitions). Aucun enregistrement n'est à la fois en apprentissage et en test.

| Attributs | Modèle | A-E | B-E | C-E | D-E | ABCD-E |
|---|---|---|---|---|---|---|
| 2022 | Forêt aléatoire | 100.0 % | 97.3 % | 98.2 % | 95.7 % | 95.4 % |
| 2022 | Gradient boosting | 99.9 % | 96.8 % | 98.2 % | 94.6 % | 94.1 % |
| 2022 | K-means | 71.4 % | 71.2 % | 71.9 % | 71.5 % | 73.7 % |
| 2022 | K-NN | 99.3 % | 95.6 % | 94.5 % | 92.3 % | 92.8 % |
| 2022 | SVM linéaire | 99.9 % | 96.7 % | 97.6 % | 94.6 % | 93.2 % |
| 2022 | SVM RBF | 99.8 % | 96.0 % | 97.3 % | 93.5 % | 93.5 % |
| 2026 | Forêt aléatoire | 99.9 % | 99.6 % | 98.3 % | 97.7 % | 97.5 % |
| 2026 | Gradient boosting | 99.7 % | 99.3 % | 98.2 % | 98.1 % | 98.1 % |
| 2026 | K-means | 85.3 % | 84.2 % | 85.3 % | 84.2 % | 84.8 % |
| 2026 | K-NN | 99.4 % | 99.5 % | 98.6 % | 96.5 % | 96.7 % |
| 2026 | SVM linéaire | 99.6 % | 99.1 % | 99.0 % | 96.7 % | 97.1 % |
| 2026 | SVM RBF | 99.7 % | 100.0 % | 99.2 % | 97.2 % | 97.8 % |

![Comparatif ABCD contre E](comparatif_abcd_e.png)
