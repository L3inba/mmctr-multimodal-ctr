# Prédiction de clics multimodale (MM-CTR)

Solution en deux étapes sur le jeu de données MicroLens-1M :

1. **Tâche 1** : apprendre des embeddings d'items de dimension 128 à partir du texte (BERT) et de l'image (CLIP), sans aucun label de clic.
2. **Tâche 2** : prédire la probabilité de clic avec un modèle Transformer + attention cible + DCNv2, qui utilise ces embeddings gelés.

![Architecture de la solution](assets/architecture.png)

**Résultat : AUC de validation = 0,78137.**

---

## Données

Fichiers du jeu `MicroLens_1M_x2` : `train.parquet` (6 155 540 lignes), `valid.parquet` (340 220), `test_unlabeled.parquet` (343 025), `item_raw_feature.parquet` (91 717 items : BERT 768-d, CLIP-RN50 1024-d, tags) et `item_info.parquet`.

Deux observations ont guidé la conception :

- le taux de clic est de 0,20 (un positif pour quatre négatifs) ;
- **aucun utilisateur de validation ou de test n'apparaît dans `train`**. L'utilisateur est donc décrit uniquement par son historique de 50 items, sans embedding de `user_id`.

---

## Méthode

### Tâche 1 : embeddings 128-d

- **Entrée** : BERT (768) et CLIP-RN50 (1024), fournis et non ré-entraînés.
- **Encodeur** : une tour par modalité (LayerNorm → Linear → 512 → GELU), puis concaténation et deux couches linéaires (1024 → 512 → 128).
- **Apprentissage** : perte contrastive InfoNCE (τ = 0,07, batch 8192) sur 5 millions de paires d'items voisins dans les historiques (distance ≤ 2). Aucun label de clic n'est utilisé.
- **Sortie** : un vecteur de 128 dimensions par item, ensuite gelé.

### Tâche 2 : modèle CTR

- **Représentation d'item** (64-d) : embedding d'identifiant, moyenne des tags et embedding gelé de la Tâche 1 projeté.
- **Historique** : Transformer à 2 couches et 4 têtes, avec positions apprises.
- **Attention cible** : l'item à prédire pondère les éléments de l'historique pour donner un vecteur d'intérêt.
- **Prédiction** : un réseau de croisement DCNv2 (3 couches) en parallèle d'un MLP, puis une couche linéaire et une sigmoïde.
- **Entraînement** : entropie croisée binaire, AdamW, arrêt anticipé sur l'AUC de validation.

---

## Résultats

![Courbes d'entraînement](assets/training_curves.png)

Le meilleur modèle est celui de l'époque 8 (arrêt anticipé à l'époque 10) :

![AUC de validation par époque](assets/training_log_table.png)

| Configuration | AUC validation |
|---|---:|
| Popularité de l'item seule | 0,6934 |
| Pipeline avec embedding de `user_id` | 0,7734 |
| **Pipeline final (sans `user_id`)** | **0,7814** |

Retirer `user_id` améliore l'AUC de 0,008, ce qui est cohérent avec l'absence d'utilisateurs communs entre l'entraînement et la validation.

Le fichier `prediction.csv` contient les 343 025 prédictions du jeu de test (colonnes `ID` et `pCTR`) :

![Aperçu de prediction.csv](assets/prediction_preview.png)

---

## Reproduire

1. Créer un notebook Kaggle avec GPU (T4).
2. Ajouter le jeu de données `MicroLens_1M_x2` en entrée.
3. Importer `notebooks/mmctr_task1_task2.ipynb` et lancer **Run All**.

Le notebook produit `item_info_ours.parquet` (embeddings), `ctr_best.pt` (poids du modèle) et `prediction.csv`.

---

## Structure du dépôt

```
.
├── README.md
├── LICENSE
├── notebooks/
│   └── mmctr_task1_task2.ipynb
└── assets/
```

## Limites

Une seule graine aléatoire par expérience, et la contribution propre des embeddings de la Tâche 1 n'a pas été comparée à d'autres embeddings.

## Références

- Challenge MM-CTR, EReL@MIR Workshop (WWW 2025) : [https://erel-mir.github.io/challenge/mmctr-track2/](https://erel-mir.github.io/challenge/mmctr-track2/)
- Y. Ni et al. *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), arXiv:2309.15379.
- R. Wang et al. *DCN V2*, WWW 2021.
- A. van den Oord et al. *Representation Learning with Contrastive Predictive Coding* (InfoNCE), arXiv:1807.03748.
- A. Vaswani et al. *Attention Is All You Need*, arXiv:1706.03762.

## Licence

MIT.
