import os
import json
import random
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import train_model

app = FastAPI(title="Spotify Music Genre Prediction API")

# Allow CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to store model session and metadata
model_type = None  # 'onnx' or 'joblib' or 'pickle' or None
ort_session = None
sklearn_model = None
class_mapping = {}

def load_model_instance():
    global model_type, ort_session, sklearn_model, class_mapping
    
    # 1. Train if models do not exist
    if not os.path.exists("spotify_songs.csv"):
        print("Dataset not found. Please run generate_dataset.py first.")
        return
        
    if not (os.path.exists("spotify_genre_model.onnx") or os.path.exists("spotify_genre_model.joblib") or os.path.exists("spotify_genre_model.pkl")):
        print("Model files not found. Training model now...")
        train_model.train()
        
    # Load class mapping
    if os.path.exists("class_mapping.json"):
        with open("class_mapping.json", "r") as f:
            # Keys in json are strings, we map them back to integers
            class_mapping = {int(k): v for k, v in json.load(f).items()}
    else:
        # Default mapping if json is missing
        class_mapping = {0: "Electronic", 1: "Hip-Hop", 2: "Japanese", 3: "Pop", 4: "Reggaeton", 5: "Rock"}
        
    # 2. Try loading ONNX Model
    try:
        import onnxruntime as ort
        if os.path.exists("spotify_genre_model.onnx"):
            ort_session = ort.InferenceSession("spotify_genre_model.onnx")
            model_type = "onnx"
            sklearn_model = None
            print("Successfully loaded ONNX model.")
            return
    except Exception as e:
        print(f"ONNX Runtime load failed or unavailable: {e}. Falling back to scikit-learn...")

    # 3. Fallback to Joblib
    try:
        import joblib
        if os.path.exists("spotify_genre_model.joblib"):
            sklearn_model = joblib.load("spotify_genre_model.joblib")
            model_type = "joblib"
            ort_session = None
            print("Successfully loaded Scikit-Learn Joblib model.")
            return
    except Exception as e:
        print(f"Joblib load failed: {e}.")

    # 4. Fallback to Pickle
    try:
        import pickle
        if os.path.exists("spotify_genre_model.pkl"):
            with open("spotify_genre_model.pkl", "rb") as f:
                sklearn_model = pickle.load(f)
            model_type = "pickle"
            ort_session = None
            print("Successfully loaded Scikit-Learn Pickle model.")
            return
    except Exception as e:
        print(f"Pickle load failed: {e}.")

    print("Error: No model could be loaded.")
    model_type = None

# Load model on startup
@app.on_event("startup")
def startup_event():
    load_model_instance()

# Schemas
class PredictRequest(BaseModel):
    danceability: float
    energy: float
    tempo: float
    valence: float

class SongRequest(BaseModel):
    title: str
    artist: str
    genre: str
    popularity: Optional[int] = None
    danceability: Optional[float] = None
    energy: Optional[float] = None
    tempo: Optional[float] = None
    valence: Optional[float] = None

# Routes
@app.get("/favicon.ico", include_in_schema=False)
def get_favicon():
    return Response(status_code=204)

@app.get("/api/tree_rules")
def get_tree_rules():
    rules_file = "tree_rules.txt"
    if not os.path.exists(rules_file):
        try:
            train_model.train()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Fallo al entrenar y generar reglas: {e}")
            
    if os.path.exists(rules_file):
        with open(rules_file, "r", encoding="utf-8") as f:
            rules_text = f.read()
        return Response(content=rules_text, media_type="text/plain")
    else:
        raise HTTPException(status_code=404, detail="Archivo de reglas del árbol no encontrado.")

@app.get("/api/tree_image")
def get_tree_image():
    img_file = "spotify_tree.png"
    if not os.path.exists(img_file):
        try:
            train_model.train()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Fallo al entrenar y generar imagen del árbol: {e}")
            
    if os.path.exists(img_file):
        return FileResponse(img_file, media_type="image/png")
    else:
        raise HTTPException(status_code=404, detail="Imagen del árbol de decisión no encontrada.")

@app.post("/api/predict")
def predict_genre(request: PredictRequest):
    global model_type, ort_session, sklearn_model, class_mapping
    
    if model_type is None:
        # Try loading/training on the fly
        load_model_instance()
        if model_type is None:
            raise HTTPException(status_code=503, detail="Model is not loaded and could not be trained.")

    # Format input features
    features = np.array([[
        request.danceability,
        request.energy,
        request.tempo,
        request.valence
    ]], dtype=np.float32)

    try:
        if model_type == "onnx" and ort_session is not None:
            # Run inference using ONNX Runtime
            inputs = {ort_session.get_inputs()[0].name: features}
            outputs = ort_session.run(None, inputs)
            predicted_class_id = int(outputs[0][0])
        elif model_type in ["joblib", "pickle"] and sklearn_model is not None:
            # Run inference using Scikit-Learn model
            predicted_class_id = int(sklearn_model.predict(features)[0])
        else:
            raise HTTPException(status_code=500, detail="Inconsistent model state.")
        
        predicted_genre = class_mapping.get(predicted_class_id, "Unknown")
        
        # Recommendation Algorithm: Find closest song in the dataset of the predicted genre
        recommended_song = None
        try:
            csv_file = "spotify_songs.csv"
            if os.path.exists(csv_file):
                df = pd.read_csv(csv_file)
                genre_songs = df[df['genre'] == predicted_genre]
                if not genre_songs.empty:
                    # Calculate Euclidean distance on normalized features
                    # Normalize tempo by 150.0 to put it on a similar scale to 0-1 features
                    target_features = np.array([request.danceability, request.energy, request.tempo / 150.0, request.valence])
                    
                    distances = []
                    for _, row in genre_songs.iterrows():
                        row_features = np.array([row['danceability'], row['energy'], row['tempo'] / 150.0, row['valence']])
                        dist = np.linalg.norm(target_features - row_features)
                        distances.append((dist, row))
                    
                    # Sort by distance and get the closest song
                    distances.sort(key=lambda x: x[0])
                    best_match = distances[0][1]
                    recommended_song = {
                        "title": str(best_match['title']),
                        "artist": str(best_match['artist']),
                        "popularity": int(best_match['popularity']),
                        "danceability": float(best_match['danceability']),
                        "energy": float(best_match['energy']),
                        "tempo": float(best_match['tempo']),
                        "valence": float(best_match['valence'])
                    }
        except Exception as rec_err:
            print(f"Error in generating recommendation: {rec_err}")

        return {
            "predicted_class_id": predicted_class_id,
            "predicted_genre": predicted_genre,
            "backend": model_type,
            "recommended_song": recommended_song
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.get("/api/stats")
def get_stats():
    csv_file = "spotify_songs.csv"
    if not os.path.exists(csv_file):
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    try:
        df = pd.read_csv(csv_file)
        
        # Calculate summary metrics
        total_songs = len(df)
        avg_danceability = float(df['danceability'].mean())
        avg_energy = float(df['energy'].mean())
        
        # Calculate popularity by genre
        genre_popularity = df.groupby('genre')['popularity'].mean().to_dict()
        
        # Get songs list
        songs_list = df.to_dict(orient="records")
        
        return {
            "total_songs": total_songs,
            "avg_danceability": avg_danceability,
            "avg_energy": avg_energy,
            "avg_popularity_by_genre": genre_popularity,
            "songs": songs_list
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {str(e)}")

# Background retraining helper
def retrain_in_background():
    print("Background task: Retraining Spotify genre classification model...")
    try:
        train_model.train()
        load_model_instance()
        print("Background task: Retraining complete and model reloaded.")
    except Exception as e:
        print(f"Background task failed: {e}")

# Profiles to generate realistic audio features if left empty
GENRE_PROFILES = {
    "Pop": (0.60, 0.80, 0.55, 0.85, 100, 130, 0.50, 0.85),
    "Rock": (0.40, 0.65, 0.65, 0.95, 110, 160, 0.30, 0.70),
    "Hip-Hop": (0.65, 0.88, 0.50, 0.78, 80, 110, 0.40, 0.75),
    "Reggaeton": (0.75, 0.92, 0.60, 0.88, 85, 105, 0.60, 0.92),
    "Electronic": (0.68, 0.88, 0.75, 0.98, 120, 140, 0.35, 0.75),
    "Japanese": (0.50, 0.75, 0.60, 0.90, 120, 180, 0.45, 0.85)
}

@app.post("/api/add_song")
def add_song(request: SongRequest, background_tasks: BackgroundTasks):
    csv_file = "spotify_songs.csv"
    if not os.path.exists(csv_file):
        raise HTTPException(status_code=404, detail="Dataset CSV not found.")
        
    try:
        df = pd.read_csv(csv_file)
        
        # Determine next ID
        next_id = int(df['id'].max() + 1) if len(df) > 0 else 1
        
        # Auto-generate features if they are left empty
        danceability = request.danceability
        energy = request.energy
        tempo = request.tempo
        valence = request.valence
        popularity = request.popularity
        
        if popularity is None:
            popularity = random.randint(60, 90)
            
        if any(v is None for v in [danceability, energy, tempo, valence]):
            profile = GENRE_PROFILES.get(request.genre, (0.5, 0.8, 0.5, 0.8, 100, 140, 0.5, 0.8))
            d_min, d_max, e_min, e_max, t_min, t_max, v_min, v_max = profile
            if danceability is None:
                danceability = round(random.uniform(d_min, d_max), 3)
            if energy is None:
                energy = round(random.uniform(e_min, e_max), 3)
            if tempo is None:
                tempo = round(random.uniform(t_min, t_max), 1)
            if valence is None:
                valence = round(random.uniform(v_min, v_max), 3)
        
        # Create new record
        new_row = {
            "id": next_id,
            "title": request.title,
            "artist": request.artist,
            "genre": request.genre,
            "popularity": popularity,
            "danceability": danceability,
            "energy": energy,
            "tempo": tempo,
            "valence": valence
        }
        
        # Save back to CSV
        new_df = pd.DataFrame([new_row])
        new_df.to_csv(csv_file, mode='a', header=False, index=False, encoding="utf-8")
        
        # Trigger background retraining of the Decision Tree model
        background_tasks.add_task(retrain_in_background)
        
        return {
            "message": f"Canción '{request.title}' agregada exitosamente con características acústicas generadas automáticamente. Se ha iniciado el reentrenamiento del Árbol de Decisión.",
            "song": new_row
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error adding song: {str(e)}")

# Serve Static files from Astro Build folder
# Note: we wrap it in a try-catch to prevent crash if 'frontend/dist' does not exist yet during initial server start
try:
    if os.path.exists("frontend/dist"):
        app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="frontend")
        print("Mounted Astro static files from frontend/dist.")
    else:
        print("Warning: frontend/dist not found. Please build the Astro project to serve the UI.")
except Exception as e:
    print(f"Warning: Failed to mount frontend/dist: {e}")
