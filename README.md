# Détection de la haine, du harcèlement et du spam dans des commentaires courts : étude des leviers d'entraînement d'un modèle de classification multi-label

Projet ML/DL avancé, sujet 6 : modération automatique de contenu toxique.
Quels leviers d'entraînement améliorent réellement un modèle compact de détection de toxicité,
en particulier sur les classes rares, et ces conclusions restent-elles vraies pour un modèle pré-entraîné ?

## Documents

- **Rapport d'avancement** (avec la note de cadrage en annexe) : [`reports/rapport_avancement.pdf`](reports/rapport_avancement.pdf)
- Note de cadrage seule : [`reports/note_cadrage.pdf`](reports/note_cadrage.pdf)

Les deux sont générés par `src/build_note.py` à partir des résultats (`reports/*.json`) :
aucun chiffre n'est saisi à la main.

## Structure

```
data/raw/            données brutes et MANIFEST.sha256
data/processed/      données nettoyées et plis
notebooks/           explorations
src/                 scripts reproductibles
reports/             statistiques (JSON), figures, bibliographie, note de cadrage
```

## Reproduire

1. Les données brutes et traitées sont incluses dans `data/` (sources et licences : `data/README.md`).
2. Vérifier les empreintes depuis `data/raw/` : `sha256sum -c MANIFEST.sha256`.
3. Environnement (Python 3.11) :
   ```
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements.txt
   ```
4. Exécuter dans l'ordre :
   ```
   .venv/Scripts/python src/eda_jigsaw.py         # exploration -> reports/eda_stats.json, figures
   .venv/Scripts/python src/preprocess_split.py   # dédoublonnage + 10 plis -> reports/preprocess_stats.json
   .venv/Scripts/python src/baseline_tfidf.py     # baselines 0 et 1 -> reports/baseline_results.json
   .venv/Scripts/python src/other_corpora_stats.py  # HateXplain, Davidson, YouTube Spam
   .venv/Scripts/python src/measure_models.py     # paramètres et latence CPU de A et D (sur secteur)
   .venv/Scripts/python src/build_note.py         # documents PDF (Microsoft Edge requis pour l'export)
   ```

5. Entraîner les modèles (GPU conseillé) et les comparer à la baseline :
   ```
   python -m pytest tests -q
   python src/train.py configs/D_default.json --seeds 0 1 2   # -> runs/D_default/seed*/
   python src/train.py configs/A_default.json --seeds 0 1 2
   python src/compare_runs.py D_default A_default           # -> reports/lot1_comparaison.json
   ```
   Sur Kaggle, le notebook `notebooks/kaggle_lot1.ipynb` enchaîne ces étapes
   (accélérateur GPU et accès Internet activés) et regroupe les résultats dans `runs.zip`.
   Toute option d'une configuration se modifie sans éditer le fichier : `--set optim.lr=0.0005 loss.type=focal`.

Toutes les règles (normalisation, seuils, graines) sont écrites en tête de chaque script
et recopiées dans les fichiers JSON produits.

## Résultats disponibles

| Fichier | Contenu |
|---|---|
| `reports/eda_stats.json` | prévalences, corrélations, longueurs, majuscules, termes d'identité |
| `reports/preprocess_stats.json` | dédoublonnage (exact + MinHash), fuites train/test, plis |
| `reports/baseline_results.json` | baseline TF-IDF + régression logistique (validation croisée et test) |
| `reports/other_corpora_stats.json` | tailles et répartitions de HateXplain, Davidson et al., YouTube Spam |
| `reports/model_measures.json` | paramètres et latence CPU des architectures A et D |
| `runs/<configuration>/seed<k>/` | métriques de validation et de test, historique, probabilités |
| `reports/references.bib` | bibliographie vérifiée |
