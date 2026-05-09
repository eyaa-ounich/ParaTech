# ╔══════════════════════════════════════════════════════════════╗
# ║         API FastAPI — Parapharmacie Paratech                 ║
# ║  Pipeline : trigger → data → model execution → output       ║
# ║  Critère A — ML Pipeline Design (n8n compatible)            ║
# ╚══════════════════════════════════════════════════════════════╝

import os
import logging
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

# ─────────────────────────────────────────
# LOGGING — Critère D (Error Handling & Logs)
# ─────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
# APP FastAPI
# ─────────────────────────────────────────
app = FastAPI(
    title="Paratech ML API",
    description="Pipeline ML Parapharmacie — Classification · Régression · Segmentation · Recommandation",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────
# CHARGEMENT DES MODÈLES
# ─────────────────────────────────────────
MODELS_PATH = r"C:\Users\MSI-PC\Desktop\parapharmacie_app\models"

models = {}

def load_models():
    """Charge tous les modèles .pkl au démarrage"""
    try:
        models["classification"] = joblib.load(f"{MODELS_PATH}/classification_model.pkl")
        models["scaler_class"]   = joblib.load(f"{MODELS_PATH}/scaler_class_product.pkl")
        logger.info("✅ Modèle classification chargé")
    except Exception as e:
        logger.error(f"❌ Classification model: {e}")

    try:
        models["regression"]   = joblib.load(f"{MODELS_PATH}/regression_model_product.pkl")
        models["scaler_reg"]   = joblib.load(f"{MODELS_PATH}/scaler_reg_product.pkl")
        logger.info("✅ Modèle régression chargé")
    except Exception as e:
        logger.error(f"❌ Regression model: {e}")

    try:
        models["segmentation"] = joblib.load(f"{MODELS_PATH}/segmentation_model_product.pkl")
        models["scaler_seg"]   = joblib.load(f"{MODELS_PATH}/scaler_seg_product.pkl")
        logger.info("✅ Modèle segmentation chargé")
    except Exception as e:
        logger.error(f"❌ Segmentation model: {e}")

    try:
        models["tfidf"]        = joblib.load(f"{MODELS_PATH}/tfidf_vectorizer.pkl")
        models["tfidf_matrix"] = joblib.load(f"{MODELS_PATH}/tfidf_matrix.pkl")
        models["df_reco"]      = joblib.load(f"{MODELS_PATH}/df_recommandation.pkl")
        logger.info("✅ Modèle recommandation chargé")
    except Exception as e:
        logger.error(f"❌ Recommandation model: {e}")

load_models()

# ─────────────────────────────────────────
# SCHEMAS (Pydantic)
# ─────────────────────────────────────────

class ClassificationInput(BaseModel):
    id_fact:          float
    Quantity:         float
    PrixHt:           float
    Tva:              float
    PrixTotalHt:      float
    PrixTotalTtc:     float
    SumPrixTotalTtc:  float
    SumPrixNetTtc:    float
    id_produit:       float
    id_date:          float
    id_paiement:      float
    id_client:        float
    PrixTtc:          float
    id_categorie:     float
    id_marque:        float

class RegressionInput(BaseModel):
    Quantity:      float
    Tva:           float
    note:          float
    risk_score:    float
    qualite_score: float

class SegmentationInput(BaseModel):
    Quantity:   float
    PrixHt:     float
    note:       float
    risk_score: float

class RecommandationInput(BaseModel):
    nom_produit: str
    n:           Optional[int] = 5

# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.get("/")
def root():
    """Trigger principal — vérifie que le pipeline est actif"""
    logger.info("🔔 Trigger reçu — pipeline actif")
    return {
        "status":    "✅ Pipeline actif",
        "projet":    "Parapharmacie Paratech",
        "timestamp": datetime.now().isoformat(),
        "endpoints": ["/predict/classification", "/predict/regression",
                      "/predict/segmentation", "/recommend"]
    }

@app.get("/health")
def health():
    """Health check pour n8n"""
    loaded = {k: "✅" for k in models}
    return {"status": "ok", "models_loaded": loaded}


# ── 1. CLASSIFICATION ──────────────────────────────────────────
@app.post("/predict/classification")
def predict_classification(data: ClassificationInput):
    try:
        X = np.array([[
            data.id_fact,
            data.Quantity,
            data.PrixHt,
            data.Tva,
            data.PrixTotalHt,
            data.PrixTotalTtc,
            data.SumPrixTotalTtc,
            data.SumPrixNetTtc,
            data.id_produit,
            data.id_date,
            data.id_paiement,
            data.id_client,
            data.PrixTtc,
            data.id_categorie,
            data.id_marque
        ]])

        X_scaled = models["scaler_class"].transform(X)
        pred     = models["classification"].predict(X_scaled)[0]
        proba    = models["classification"].predict_proba(X_scaled)[0].tolist()

        labels = {0: "SAFE", 1: "MODERATE", 2: "RISKY"}
        result = {
            "prediction":   int(pred),
            "label":        labels[int(pred)],
            "probabilites": {
                "SAFE":     round(proba[0], 3),
                "MODERATE": round(proba[1], 3),
                "RISKY":    round(proba[2], 3)
            },
            "timestamp": datetime.now().isoformat()
        }
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── 2. RÉGRESSION ──────────────────────────────────────────────
@app.post("/predict/regression")
def predict_regression(data: RegressionInput):
    """
    Prédit le PrixHt d'un produit.
    Output : prix estimé en euros
    """
    try:
        logger.info(f"📥 Régression request: {data.dict()}")

        X = np.array([[data.Quantity, data.Tva, data.note,
                       data.risk_score, data.qualite_score]])

        X_scaled = models["scaler_reg"].transform(X)
        pred     = models["regression"].predict(X_scaled)[0]

        result = {
            "prix_estime": round(float(pred), 2),
            "unite":       "EUR",
            "timestamp":   datetime.now().isoformat()
        }
        logger.info(f"✅ Régression résultat: {result['prix_estime']} EUR")
        return result

    except Exception as e:
        logger.error(f"❌ Erreur régression: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 3. SEGMENTATION ────────────────────────────────────────────
@app.post("/predict/segmentation")
def predict_segmentation(data: SegmentationInput):
    """
    Assigne un produit à un cluster (0, 1 ou 2).
    Output : numéro du cluster
    """
    try:
        logger.info(f"📥 Segmentation request: {data.dict()}")

        X = np.array([[data.Quantity, data.PrixHt,
                       data.note, data.risk_score]])

        X_scaled = models["scaler_seg"].transform(X)
        cluster  = models["segmentation"].predict(X_scaled)[0]

        labels_cluster = {0: "Budget", 1: "Premium", 2: "Risqué"}
        result = {
            "cluster":   int(cluster),
            "label":     labels_cluster.get(int(cluster), "Inconnu"),
            "timestamp": datetime.now().isoformat()
        }
        logger.info(f"✅ Segmentation résultat: Cluster {result['cluster']}")
        return result

    except Exception as e:
        logger.error(f"❌ Erreur segmentation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── 4. RECOMMANDATION ──────────────────────────────────────────
@app.post("/recommend")
def recommend(data: RecommandationInput):
    """
    Recommande des produits similaires via TF-IDF + cosine similarity.
    Output : liste des top-N produits similaires
    """
    try:
        logger.info(f"📥 Recommandation request: {data.nom_produit}")

        from sklearn.metrics.pairwise import cosine_similarity

        df_r   = models["df_reco"]
        tfidf  = models["tfidf"]
        matrix = models["tfidf_matrix"]

        # Cherche le produit
        mask = df_r["nom_produit"].str.contains(
            data.nom_produit, case=False, na=False)

        if not mask.any():
            raise HTTPException(
                status_code=404,
                detail=f"Produit '{data.nom_produit}' non trouvé")

        idx    = df_r[mask].index[0]
        scores = cosine_similarity(matrix[idx], matrix).flatten()
        scores[idx] = 0
        top_n  = np.argsort(scores)[::-1][:data.n]

        recommandations = []
        for i in top_n:
            row = df_r.loc[i]
            recommandations.append({
                "nom_produit":  row["nom_produit"],
                "score":        round(float(scores[i]), 3),
                "note":         round(float(row.get("note", 0)), 1),
                "risk_score":   round(float(row.get("risk_score", 0)), 1)
            })

        result = {
            "produit_reference": df_r.loc[idx, "nom_produit"],
            "recommandations":   recommandations,
            "timestamp":         datetime.now().isoformat()
        }
        logger.info(f"✅ {len(recommandations)} recommandations générées")
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Erreur recommandation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────
# LANCEMENT
# ─────────────────────────────────────────
# Dans ton terminal, lance :
#   uvicorn api:app --reload --port 8000
#
# Puis ouvre : http://localhost:8000/docs
# ─────────────────────────────────────────
