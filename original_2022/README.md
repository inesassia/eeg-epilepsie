# Code d'origine (juin 2022)

Ces deux scripts sont ceux de mon projet de fin d'études de Licence, soutenu le 4 juin 2022 à la
Faculté des Sciences de Gabès. Ils sont conservés **tels quels**, sans aucune modification, pour garder une
trace fidèle du travail de l'époque.

| Fichier | Date (en-tête du fichier) | Contenu |
|---|---|---|
| `PFE_KMEANS_SVM.py` | 10 juin 2022 | Attributs statistiques, classification K-means, interface Tkinter (la partie SVM y est commentée) |
| `PFE_KNN_SVM.py` | 30 juin 2022 | Attributs statistiques, classification SVM et K-NN, interface Tkinter |

Ils ne s'exécutent pas directement : les chemins vers les données sont ceux de mon ordinateur de
l'époque (`C:/Users/LENOVO/...`). La version modernisée, exécutable et testée, se trouve dans
[`src/eegseizure`](../src/eegseizure), et le dossier [`results`](../results) compare les deux.

Points relevés en 2026 en relisant ce code, et corrigés dans la nouvelle version :

- **Évaluation** : les fenêtres d'un même enregistrement peuvent se retrouver à la fois en apprentissage
  et en test. La nouvelle version sépare les enregistrements.
- **Fenêtres** : la première fait 1000 échantillons, les suivantes 999 (un échantillon sauté) et elles
  chevauchent la frontière entre deux enregistrements.
- **K-NN** : le nombre de voisins vaut `i + 1` à l'itération `i` (de 1 à 100). Il est maintenant choisi par
  validation croisée.
- **K-means** : les numéros de clusters ne sont pas associés aux classes, d'où des scores proches de 50 %.
  Chaque cluster reçoit maintenant la classe majoritaire observée à l'apprentissage.
- **Courbe ROC** : calculée à partir des prédictions binaires. Elle utilise maintenant un score continu.
