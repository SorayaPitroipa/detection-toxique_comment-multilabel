# Données

## Brutes (`raw/`)

| Dossier | Corpus | Source | Licence |
|---|---|---|---|
| `jigsaw/` | Toxic Comment Classification Challenge (2018) | kaggle.com/c/jigsaw-toxic-comment-classification-challenge | Labels CC0 ; textes issus de Wikipedia, CC BY-SA 3.0 |
| `hatexplain/` | HateXplain (Mathew et al., 2021) | github.com/hate-alert/HateXplain | MIT (dépôt) ; CC BY 4.0 selon la fiche Hugging Face |
| `davidson/` | Davidson et al. (2017) | github.com/t-davidson/hate-speech-and-offensive-language | MIT |
| `youtube_spam/` | YouTube Spam Collection (Alberto et al., 2015) | archive.ics.uci.edu/dataset/380 | CC BY 4.0 |

Les fichiers sont redistribués tels quels, sans modification. Leur intégrité se vérifie avec
`sha256sum -c MANIFEST.sha256`, lancé depuis ce dossier `raw/`.

## Traitées (`processed/`)

Produites par `src/preprocess_split.py` et `src/baseline_tfidf.py`.

| Fichier | Contenu |
|---|---|
| `train_folds.parquet` | train nettoyé et dédoublonné, avec le numéro de pli (0 à 9) |
| `test.parquet` | test officiel noté |
| `dedup_log.csv` | chaque commentaire retiré du train, avec le motif |
| `baseline_test_proba.parquet` | probabilités de la baseline sur le test |

Les textes Jigsaw restent sous licence CC BY-SA 3.0.
