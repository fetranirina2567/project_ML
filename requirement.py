import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import joblib
from sklearn.ensemble import RandomForestRegressor

# Chargement de la jeux de données
df = pd.read_csv('dataset.csv', sep='\t', index_col=0)

# Retire les lignes de données manquantes dans le variable cible 
df = df.dropna(subset = ['POURCENTAGE'])
print(df.shape)

# Séparation de la jeux d'entraînement, 20% pour le test et 80% pour entraîner
train_set,test_set = train_test_split(df, test_size=0.2, random_state=42)
print(train_set.shape)
print(test_set.shape)

# Calcul corrélation 
print(train_set.corr(numeric_only = True)['POURCENTAGE'].sort_values(ascending = False))
X = train_set.drop(columns = ['POURCENTAGE', 'NOM','POKEMON_PREMIER', 'NBR_VICTOIRES', 
                             'POKEMON_SECOND', 'NBR_COMBATS'])
Y = train_set['POURCENTAGE']
print(X.columns.tolist) # Affiche la colonne reste 

# Gère le valeur manquante dans les TYPE_2
X['TYPE_2'] = X['TYPE_2'].fillna('Aucun')
print(X.shape)

# Transformation du texte en colonnes binaire (one-hot enconding)
X = pd.get_dummies(X, columns=['TYPE_1', 'TYPE_2'])

# Normalisation des variables numériques
num_cols = ['POINTS_DE_VIE', 'NIVEAU_ATTAQUE', 'NIVEAU_DEFENSE',
            ' NIVEAU_ATTAQUE_SPECIALE', 'NIVEAU_DEFENSE_SPECIALE', 'VITESSE']
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])
print(X.dtypes)
print(X.isna().sum().sum())

# Entrainement du premier model
# Création du modèle
model = LinearRegression()
# validation croisée: entraîne et teste le modèle 10 fois sur des portions différentes de X/y
scores = cross_val_score(model, X, Y, scoring='neg_root_mean_squared_error', cv=10)
print("RMSE moyen:", -scores.mean())

# Entrainement du deuxième model
model_tree = DecisionTreeRegressor(random_state=42)
scores_tree = cross_val_score(model_tree, X, Y, scoring='neg_root_mean_squared_error', cv=10)
print("RMSE arbre de décision : ", -scores_tree.mean())

# Entrainement du Troisième model
model_rf = RandomForestRegressor(random_state=42)
scores_rf = cross_val_score(model_rf, X, Y, scoring='neg_root_mean_squared_error', cv=10)
print("RMSE random forest : ", -scores_rf.mean())

# Nom de l'expérience en mlflow
mlflow.set_experiment("pokemon_prediction_pourcentage")
# Listes des modèles à comparer
models = {
    "LinearRegression" : LinearRegression(),
    "DecisionTree" : DecisionTreeRegressor(random_state=42),
    "RandomForest" : RandomForestRegressor(n_estimators=100, random_state=42)
}
for name, model in models.items() :
    with mlflow.start_run(run_name=name):
        scores = cross_val_score(model, X, Y, scoring='neg_root_mean_squared_error', cv=10)
        rmse = -scores.mean()
        
        # Enregistrement des hyperparamètres
        mlflow.log_param("model_type", name)
        if hasattr(model,"n_estimators"):
            mlflow.log_param("n_estimators",model.n_estimators)
            
        # Enregistrement de la métrique
        mlflow.log_metric("rmse_cv",rmse)
        model.fit(X, Y)
        mlflow.sklearn.log_model(model, "model",  skops_trusted_types=["sklearn.tree._tree.Tree"]) 
        print(f"{name}, RMSE = {rmse:.4f} (run enregistré dans mlflow)")

# Entraîner le modèle final sur toutes les données d'entraînement
model_rf = RandomForestRegressor(n_estimators=100, random_state=42)
model_rf.fit(X, Y)

# Sauvegarder le modèle ET le scaler (indispensable pour les futures prédictions)
joblib.dump(model_rf, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# Sauvegarder aussi la liste des colonnes attendues par le modèle (important pour FastAPI)
joblib.dump(X.columns.tolist(), 'columns.pkl')

print("Modèle, scaler et colonnes sauvegardés avec succès.")



