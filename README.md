# TP4 – Architecture Transformer

## Informations académiques

| | |
|---|---|
| **Étudiante** | Soumia Abbassi |
| **Établissement** | EMSI Anfa |
| **Filière** | 5e année IA & Data Science |
| **Groupe** | G1 |
| **Professeur** | Mohamed Youssfi |

## Objectifs

Mettre en œuvre et comparer les architectures séquentielles classiques (**RNN**, **LSTM**) et l'architecture **Transformer** avec PyTorch, utiliser des modèles préentraînés (**GPT-2**, **BERT**), puis construire et évaluer trois modèles Transformer sur des tâches de prévision de série temporelle, de génération de texte autorégressive et de modélisation du langage masqué.

## Travail réalisé

### Parties du cours
- Génération et préparation de la série temporelle $\sin(x)$ par fenêtre glissante.
- Création, entraînement, évaluation et comparaison d'un **RNN**, d'un **LSTM** et d'un **MiniTransformer**.
- Génération de texte autorégressive avec **GPT-2** (`gpt2`).
- Prédiction de mots masqués avec **BERT** multilingue (`bert-base-multilingual-cased`).

### Exercices
- **Exercice 1 – Prédiction de la consommation électrique (`EnergyTransformer`)** : préparation horaire du dataset UCI, modèle Transformer Encoder à 2 couches (`d_model=32`, `nhead=4`), évaluation en kW (MAE et RMSE), comparaison avec la persistance et la référence journalière, tracé sur 7 jours, comparaison 24 h vs 168 h et réponses aux questions de réflexion.
- **Exercice 2 – Mini-GPT caractère par caractère** : corpus `corpus.txt`, blocs GPT avec attention multi-têtes causale et MLP GELU, entraînement par entropie croisée, génération de 200 caractères aux températures 0.5, 1.0 et 1.5, vérification de la causalité, expérience sans masque causal et réponses aux questions.
- **Exercice 3 – Mini-BERT (Masked Language Modeling)** : vocabulaire sur corpus d'entraînement, encodage sur 32 tokens, masquage 15 % (80 / 10 / 10), encodeur bidirectionnel avec masque de padding, perte limitée aux positions sélectionnées, évaluation de l'exactitude, propositions top-3, vérification d'indépendance au padding et réponses aux questions.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `TP4_Architecture_Transformer_Soumia_Abbassi.ipynb` | Notebook final complet, exécuté, avec toutes les sorties et les 10 graphiques |
| `corpus.txt` | Corpus de l'exercice 2 (extrait de Jules Verne, domaine public, Project Gutenberg n° 5097) |
| `requirements.txt` | Dépendances Python |
| `.gitignore` | Exclusions Git (`.venv`, caches, dataset et fichiers sources du cours) |
| `README.md` | Présentation et instructions de reproduction |

Pour réexécuter l'**exercice 1**, télécharger le dataset *Individual Household Electric Power Consumption* depuis l'[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) et placer `household_power_consumption.txt` (ou l'archive `.zip`) dans le dossier du projet.

## Dépendances principales

- Python 3.11
- `torch==2.11.0+cu128` (CUDA 12.8 ; ou `torch==2.11.0` sur CPU)
- `transformers==5.27.1`
- `numpy==2.4.6`, `pandas==3.1.2`, `matplotlib==3.11.2`
- `Jinja2==3.1.6`, `ipykernel==7.4.0`, `nbconvert==7.18.0`

## Installation et exécution (Windows)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sans GPU NVIDIA, supprimer la ligne `--extra-index-url` de `requirements.txt` et remplacer `torch==2.11.0+cu128` par `torch==2.11.0`. Le notebook détecte automatiquement CUDA ou le CPU.

Ouvrir `TP4_Architecture_Transformer_Soumia_Abbassi.ipynb` dans VS Code ou Jupyter avec le noyau `.venv`, puis exécuter toutes les cellules dans l'ordre, ou lancer en ligne de commande :

```powershell
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace TP4_Architecture_Transformer_Soumia_Abbassi.ipynb
```

- La première exécution télécharge `gpt2` et `bert-base-multilingual-cased` depuis Hugging Face (connexion Internet requise).
- L'exécution complète a pris environ 8 minutes sur une GeForce RTX 5060.
