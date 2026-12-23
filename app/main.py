
from pathlib import Path

import joblib
import pandas as pd

from app.nlp import extract_features

# Chemin du projet
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"

# Charger le modèle Machine Learning
model = joblib.load(MODEL_PATH)

# Colonnes attendues par le modèle
REQUIRED_FIELDS = [
    "area_m2",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_center_km",
    "neighborhood",
]


def predict_price(message: str):
    # 1. Extraire et valider les caractéristiques avec Ollama et Pydantic
    features = extract_features(message)

    # 2. Convertir les caractéristiques en dictionnaire
    values = features.model_dump()

    # 3. Vérifier les informations manquantes
    missing = [
        field for field in REQUIRED_FIELDS
        if values.get(field) is None
    ]

    if missing:
        print("Informations manquantes :", missing)
        print("Impossible de prédire le prix.")
        return

    # 4. Construire le DataFrame
    X = pd.DataFrame(
        [values],
        columns=REQUIRED_FIELDS,
    )

    # 5. Effectuer la prédiction
    prediction = model.predict(X)[0]

    # 6. Afficher le résultat
    print(f"Prix estimé : {prediction:,.2f} MAD")


if __name__ == "__main__":

    messages = [
        (
            "Appartement à Maarif de 120 m2, 3 chambres, "
            "2 salles de bain, 10 ans, à 5.5 km du centre."
        ),
        (
            "Maison de 90 m2 avec 2 chambres, 1 salle de bain à Agdal, "
            "âgée de 5 ans, située à 3 km du centre."
        ),
        "Appartement de 150 m2 avec 4 chambres et 3 salles de bain.",
    ]

    # Tester les trois messages
    for i, message in enumerate(messages, start=1):
        print(f"\n========== TEST {i} ==========")
        print("Message :", message)

        try:
            predict_price(message)

        except Exception as e:
            print("Erreur :", e)
