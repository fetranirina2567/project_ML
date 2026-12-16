# Prédiction du taux de victoire d'un Pokémon

Projet final d'IA (M1) : un modèle de régression prédit le taux de victoire d'un Pokémon à partir de ses statistiques de base, exposé par une API FastAPI et déployé sur Hugging Face Spaces.

**Démo en ligne :** https://huggingface.co/spaces/fetranirina2567/pokemon-predictor

## 1. Problème

- Objectif : prédire `POURCENTAGE` (taux de victoire, entre 0 et 1) d'un Pokémon avant qu'il combatte.
- Type : apprentissage supervisé, régression.
- Métriques : RMSE et R².

## 2. Données

- `dataset.csv` : 800 Pokémon, 17 colonnes, séparateur tabulation.
- 17 Pokémon n'ont aucun combat enregistré (`POURCENTAGE` manquant) : ils sont retirés, il reste 783 lignes.
- Découpage 80 % / 20 % (`random_state=42`) : 626 lignes d'entraînement, 157 de test, réalisé avant toute exploration.
- Le fichier est suivi par DVC (`dataset.csv.dvc`) et n'est pas stocké dans Git.

## 3. Préparation

- Fuite de données évitée : `NBR_COMBATS`, `NBR_VICTOIRES`, `POKEMON_PREMIER` et `POKEMON_SECOND` servent à calculer la cible et sont retirées. `NOM` est retiré (identifiant sans valeur prédictive).
- `TYPE_2` manquant : remplacé par la catégorie `Aucun`.
- `TYPE_1` et `TYPE_2` : encodage one-hot.
- Six statistiques numériques : normalisées avec `StandardScaler`.

## 4. Modèles

Comparaison par validation croisée à 10 blocs (suivie dans MLflow, expérience `pokemon_prediction_pourcentage`) :

| Modèle | RMSE (validation croisée) |
|---|---|
| Régression linéaire | 0,0768 |
| Arbre de décision | 0,0715 |
| Random Forest | 0,0557 |

Modèle retenu : `RandomForestRegressor(n_estimators=100, random_state=42)`, avec les paramètres par défaut (pas d'optimisation des hyperparamètres).

Résultat sur le jeu de test (157 Pokémon jamais vus pendant l'entraînement, calculé par `evaluate_model.py`) : RMSE = 0,0511 et R² = 0,958. L'erreur moyenne est donc d'environ 5 points de pourcentage sur le taux de victoire.

La vitesse (`VITESSE`) est de loin la variable la plus corrélée au taux de victoire (corrélation d'environ 0,94).

## 5. Architecture

```
dataset.csv --DVC--> scikit-learn --MLflow--> model.pkl, scaler.pkl, columns.pkl
                                                   |
                          FastAPI + interface HTML (api.py, index.html) --> Docker
                                                   |
                          GitHub Actions : ruff, bandit, pytest, build Docker
                                                   |
                export_model.py --> model.json --> Space Static (Hugging Face)
```

## 6. API

| Route | Rôle |
|---|---|
| `GET /` | Interface web |
| `GET /predict/{nom_pokemon}` | Récupère les statistiques et les types sur PokeAPI, puis renvoie la prédiction en JSON |
| `GET /docs` | Documentation Swagger |

Exemple : `GET /predict/pikachu` renvoie `taux_victoire_predit` d'environ 0,634. Les noms de Pokémon sont en anglais (PokeAPI).

## 7. Lancer le projet

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --reload          # http://127.0.0.1:8000
```

Avec Docker :

```bash
docker build -t pokemon-api .
docker run -d -p 7860:7860 --name pokemon-api-container pokemon-api   # http://127.0.0.1:7860
```

Tests et qualité :

```bash
pip install pytest pytest-cov httpx ruff bandit
ruff check .
bandit -r . -x ./venv,./test_api.py
pytest --cov=. test_api.py
```

Couverture de `api.py` : 89 %.

## 8. Intégration continue

Le workflow `.github/workflows/ci.yml` exécute à chaque push : `ruff`, `bandit`, `pytest` avec couverture, puis la construction de l'image Docker.

## 9. Déploiement

Les Spaces Docker de Hugging Face étant payants, le Space est de type **Static** : `export_model.py` convertit le Random Forest en `hf_space/model.json`, et la page `hf_space/index.html` calcule la prédiction directement dans le navigateur, après avoir récupéré les statistiques sur PokeAPI. L'API FastAPI reste disponible dans ce dépôt et via Docker.

## 10. Structure du dépôt

```
api.py                 API FastAPI
index.html             interface servie par FastAPI
requirement.py         entraînement, suivi MLflow, sauvegarde des modèles
export_model.py        export du modèle vers hf_space/model.json
hf_space/              page et modèle du Space Static
test_api.py            tests pytest
Dockerfile             image de l'API
dataset.csv.dvc        données suivies par DVC
.github/workflows/     intégration continue
```

## 11. Limites

- `NUMERO` (numéro du Pokédex) fait partie des variables d'entraînement, mais vaut 0 à la prédiction : ce n'est pas une information prédictive et cela doit être corrigé dans une prochaine version.
- DVC n'a pas de stockage distant : les données ne sont sauvegardées qu'en local.
- Pas de surveillance du modèle en production (Evidently AI non mis en place).
- L'API et le Space dépendent de la disponibilité de PokeAPI.
- Le modèle repose presque uniquement sur la vitesse.
