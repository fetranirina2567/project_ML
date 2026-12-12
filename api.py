import joblib
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

num_cols = ['POINTS_DE_VIE', 'NIVEAU_ATTAQUE', 'NIVEAU_DEFENSE',
            ' NIVEAU_ATTAQUE_SPECIALE', 'NIVEAU_DEFENSE_SPECIALE', 'VITESSE']

# Table de correspondance 
TYPE_TRANSLATION = {
    "normal": "Normal", "fire": "Feu", "water": "Eau", "electric": "Electrik",
    "grass": "Plante", "ice": "Glace", "fighting": "Combat", "poison": "Poison",
    "ground": "Sol", "flying": "Vol", "psychic": "Psy", "bug": "Insecte",
    "rock": "Roche", "ghost": "Spectre", "dragon": "Dragon", "dark": "Tenebres",
    "steel": "Acier", "fairy": "Fee",
}


def make_prediction(stats: dict, types: list, generation: int = 1, legendaire: int = 0):
    """Construit le vecteur de features et retourne la prédiction."""
    data = pd.DataFrame([{
        'POINTS_DE_VIE': stats['hp'],
        'NIVEAU_ATTAQUE': stats['attack'],
        'NIVEAU_DEFENSE': stats['defense'],
        ' NIVEAU_ATTAQUE_SPECIALE': stats['special-attack'],
        'NIVEAU_DEFENSE_SPECIALE': stats['special-defense'],
        'VITESSE': stats['speed'],
        'GENERATION': generation,
        'LEGENDAIRE': legendaire,
    }])

    # Ajout toutes les colonnes one-hot manquantes à 0
    for col in columns:
        if col not in data.columns:
            data[col] = 0

    # Activation les colonnes one-hot correspondant aux types détectés
    type1_col = f"TYPE_1_{types[0]}" if len(types) > 0 else None
    type2_col = f"TYPE_2_{types[1]}" if len(types) > 1 else "TYPE_2_Aucun"
    if type1_col in data.columns:
        data[type1_col] = 1
    if type2_col in data.columns:
        data[type2_col] = 1

    data = data[columns]  # remettre dans le bon ordre
    data[num_cols] = scaler.transform(data[num_cols])

    prediction = model.predict(data)[0]
    return round(float(prediction), 3)


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/predict/{nom_pokemon}")
def predict_by_name(nom_pokemon: str):
    try:
        response = requests.get(
            f"https://pokeapi.co/api/v2/pokemon/{nom_pokemon.lower()}",
            timeout=5
        )
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="PokeAPI met trop de temps à répondre")
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Impossible de contacter PokeAPI")

    if response.status_code != 200:
        raise HTTPException(status_code=404, detail=f"Pokémon '{nom_pokemon}' introuvable sur PokeAPI")

    data_api = response.json()

    #  Extraction des stats
    stats = {s['stat']['name']: s['base_stat'] for s in data_api['stats']}

    #  Extraction et traduction des types
    types_en = [t['type']['name'] for t in data_api['types']]
    types_fr = [TYPE_TRANSLATION.get(t, t) for t in types_en]

    #  Prédiction
    taux = make_prediction(stats, types_fr)

    return {
        "pokemon": nom_pokemon.capitalize(),
        "types": types_fr,
        "stats_utilisees": stats,
        "taux_victoire_predit": taux
    }