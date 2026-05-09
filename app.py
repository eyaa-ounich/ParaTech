from flask import Flask, render_template, request, jsonify, Response
import pandas as pd
import numpy as np
import joblib
import logging
import time
from sklearn.metrics.pairwise import cosine_similarity
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# ─── Logging structuré ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ─── Métriques Prometheus ─────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    'api_requests_total',
    'Nombre total de requêtes',
    ['endpoint', 'method', 'status']
)
REQUEST_LATENCY = Histogram(
    'api_request_latency_seconds',
    'Latence des requêtes en secondes',
    ['endpoint']
)
PREDICTION_CONFIDENCE = Gauge(
    'model_prediction_confidence',
    'Confiance moyenne des prédictions'
)
ERROR_COUNT = Counter(
    'api_errors_total',
    'Nombre total d erreurs',
    ['endpoint', 'error_type']
)
DRIFT_SCORE = Gauge(
    'model_drift_score',
    'Score de drift du modèle 0=stable 1=drift'
)

# ─── Baseline pour comparaison ────────────────────────────────────────────────
BASELINE_CONFIDENCE = 90.0
BASELINE_LATENCY    = 0.5

# ─── Chargement modèles ───────────────────────────────────────────────────────

# Classification
model            = joblib.load('models/classification_model.pkl')
scaler           = joblib.load('models/scaler_class.pkl')
feature_names    = joblib.load('models/feature_names.pkl')
feature_defaults = joblib.load('models/feature_defaults.pkl')

# Recommandation
df_r         = joblib.load('data/df_r.pkl')
tfidf        = joblib.load('data/tfidf_vectorizer.pkl')
tfidf_matrix = joblib.load('data/tfidf_matrix.pkl')

# Régression
reg_model  = joblib.load('models/regression_model.pkl')
reg_scaler = joblib.load('models/scaler_reg.pkl')

# Segmentation
seg_model  = joblib.load('models/segmentation_model.pkl')
seg_scaler = joblib.load('models/scaler_seg.pkl')

logger.info("✅ Tous les modèles chargés avec succès")
print("✅ Tous les modèles chargés avec succès")

# ─── Endpoint Prometheus /metrics ─────────────────────────────────────────────

@app.route('/metrics')
def prometheus_metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

# ─── Health Check ─────────────────────────────────────────────────────────────

@app.route('/health')
def health():
    return jsonify({"status": "ok", "models": "loaded"})

# ─── Pages Web ────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            nom = request.form.get('nom_produit', '').strip()
            if not nom:
                return render_template('predict.html', error="Veuillez entrer un nom de produit")

            mask = df_r['nom_produit'].str.contains(nom, case=False, na=False)
            if mask.any():
                row = df_r[mask].iloc[0]
                row_values = {}
                for col in feature_names:
                    if col in row.index and pd.notna(row[col]):
                        row_values[col] = row[col]
                    else:
                        row_values[col] = feature_defaults[col]
            else:
                row_values = feature_defaults.copy()

            input_df     = pd.DataFrame([row_values])[feature_names]
            input_scaled = scaler.transform(input_df)
            pred         = model.predict(input_scaled)[0]
            proba        = model.predict_proba(input_scaled).max() * 100
            risk_map     = {0: 'SAFE', 1: 'MODERATE', 2: 'RISKY'}
            result       = risk_map.get(int(pred), 'UNKNOWN')

            return render_template('predict.html',
                                   prediction=result,
                                   probability=round(proba, 2),
                                   nom=nom)
        except Exception as e:
            return render_template('predict.html', error=str(e))
    return render_template('predict.html')


@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    if request.method == 'POST':
        search_term = request.form.get('product_name', '').strip()
        if not search_term:
            return render_template('recommend.html', error="Veuillez entrer un nom de produit")
        mask = df_r['nom_produit'].str.contains(search_term, case=False, na=False)
        if not mask.any():
            return render_template('recommend.html', error="Produit non trouvé")
        idx    = df_r[mask].index[0]
        scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        scores[idx] = 0
        top_idx = np.argsort(scores)[::-1][:5]
        recommendations = [{
            'nom':        df_r.iloc[i]['nom_produit'],
            'note':       round(df_r.iloc[i]['note'], 1),
            'prix':       round(df_r.iloc[i]['PrixHt'], 2),
            'similarity': round(scores[i], 3)
        } for i in top_idx]
        return render_template('recommend.html', product=search_term, recommendations=recommendations)
    return render_template('recommend.html')


@app.route('/chatbot', methods=['POST'])
def chatbot():
    message = request.json.get('message', '')
    reply   = "Je suis l'assistant parapharmacie."
    return jsonify({"reply": reply})


# ─── API Endpoints JSON /predict/* ────────────────────────────────────────────

@app.route('/predict/classification', methods=['POST'])
def api_classification():
    start = time.time()
    try:
        data = request.get_json()
        nom  = data.get('nom_produit', '').strip()

        mask = df_r['nom_produit'].str.contains(nom, case=False, na=False)
        if mask.any():
            row = df_r[mask].iloc[0]
            row_values = {col: (row[col] if col in row.index and pd.notna(row[col])
                                else feature_defaults[col])
                          for col in feature_names}
        else:
            row_values = feature_defaults.copy()

        input_df     = pd.DataFrame([row_values])[feature_names]
        input_scaled = scaler.transform(input_df)
        pred         = model.predict(input_scaled)[0]
        proba        = model.predict_proba(input_scaled).max() * 100
        risk_map     = {0: 'SAFE', 1: 'MODERATE', 2: 'RISKY'}
        prediction   = risk_map.get(int(pred), 'UNKNOWN')

        # Métriques Prometheus
        latency = time.time() - start
        REQUEST_LATENCY.labels(endpoint='classification').observe(latency)
        REQUEST_COUNT.labels(endpoint='classification', method='POST', status='200').inc()
        PREDICTION_CONFIDENCE.set(proba)

        # Détection drift
        if proba < BASELINE_CONFIDENCE * 0.95:
            DRIFT_SCORE.set(1)
            logger.warning(f"⚠️ DRIFT DÉTECTÉ — Confiance {proba:.1f}% < baseline {BASELINE_CONFIDENCE}%")
        else:
            DRIFT_SCORE.set(0)

        # Alerte latence
        if latency > BASELINE_LATENCY:
            logger.warning(f"⚠️ LATENCE ÉLEVÉE — {latency:.3f}s > baseline {BASELINE_LATENCY}s")

        logger.info(f"Classification: {nom} → {prediction} ({proba:.1f}%) en {latency:.3f}s")

        return jsonify({
            "produit":    nom,
            "prediction": prediction,
            "confidence": round(float(proba), 2)
        })
    except Exception as e:
        ERROR_COUNT.labels(endpoint='classification', error_type=type(e).__name__).inc()
        REQUEST_COUNT.labels(endpoint='classification', method='POST', status='400').inc()
        logger.error(f"❌ Erreur classification: {str(e)}")
        return jsonify({"error": str(e)}), 400


@app.route('/predict/regression', methods=['POST'])
def api_regression():
    start = time.time()
    try:
        data     = request.get_json()
        features = ['PrixHt', 'Quantity', 'Tva', 'id_categorie', 'id_marque']
        values   = [float(data.get(f, 0)) for f in features]

        input_scaled = reg_scaler.transform([values])
        prediction   = reg_model.predict(input_scaled)[0]

        latency = time.time() - start
        REQUEST_LATENCY.labels(endpoint='regression').observe(latency)
        REQUEST_COUNT.labels(endpoint='regression', method='POST', status='200').inc()

        logger.info(f"Régression: PrixTotalTtc={prediction:.2f} en {latency:.3f}s")

        return jsonify({
            "input":        dict(zip(features, values)),
            "PrixTotalTtc": round(float(prediction), 2)
        })
    except Exception as e:
        ERROR_COUNT.labels(endpoint='regression', error_type=type(e).__name__).inc()
        REQUEST_COUNT.labels(endpoint='regression', method='POST', status='400').inc()
        logger.error(f"❌ Erreur régression: {str(e)}")
        return jsonify({"error": str(e)}), 400


@app.route('/predict/recommandation', methods=['POST'])
def api_recommandation():
    start = time.time()
    try:
        data = request.get_json()
        nom  = data.get('nom_produit', '').strip()
        n    = int(data.get('n', 5))

        mask = df_r['nom_produit'].str.contains(nom, case=False, na=False)
        if not mask.any():
            REQUEST_COUNT.labels(endpoint='recommandation', method='POST', status='404').inc()
            return jsonify({"error": f"Produit '{nom}' non trouvé"}), 404

        idx    = df_r[mask].index[0]
        scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        scores[idx] = 0
        top_idx = np.argsort(scores)[::-1][:n]

        recommendations = [{
            "rang":    int(r + 1),
            "produit": df_r.iloc[i]['nom_produit'],
            "score":   round(float(scores[i]), 3),
            "note":    round(float(df_r.iloc[i]['note']), 1),
            "prix_ht": round(float(df_r.iloc[i]['PrixHt']), 2)
        } for r, i in enumerate(top_idx)]

        latency = time.time() - start
        REQUEST_LATENCY.labels(endpoint='recommandation').observe(latency)
        REQUEST_COUNT.labels(endpoint='recommandation', method='POST', status='200').inc()

        logger.info(f"Recommandation: {nom} → {len(recommendations)} produits en {latency:.3f}s")

        return jsonify({
            "produit_recherche": nom,
            "recommandations":   recommendations
        })
    except Exception as e:
        ERROR_COUNT.labels(endpoint='recommandation', error_type=type(e).__name__).inc()
        logger.error(f"❌ Erreur recommandation: {str(e)}")
        return jsonify({"error": str(e)}), 400


@app.route('/predict/segmentation', methods=['POST'])
def api_segmentation():
    start = time.time()
    try:
        data     = request.get_json()
        features = ['nb_ventes', 'prix_moyen', 'marge_moyenne',
                    'note_moyenne', 'risk_score', 'qualite_score']
        values   = [float(data.get(f, 0)) for f in features]

        input_scaled = seg_scaler.transform([values])
        cluster      = seg_model.predict(input_scaled)[0]
        segment_map  = {0: 'Produits Standards', 1: 'Produits Premium', 2: 'Produits à Risque'}

        latency = time.time() - start
        REQUEST_LATENCY.labels(endpoint='segmentation').observe(latency)
        REQUEST_COUNT.labels(endpoint='segmentation', method='POST', status='200').inc()

        logger.info(f"Segmentation: Cluster {cluster} en {latency:.3f}s")

        return jsonify({
            "input":   dict(zip(features, values)),
            "cluster": int(cluster),
            "segment": segment_map.get(int(cluster), f"Cluster {cluster}")
        })
    except Exception as e:
        ERROR_COUNT.labels(endpoint='segmentation', error_type=type(e).__name__).inc()
        logger.error(f"❌ Erreur segmentation: {str(e)}")
        return jsonify({"error": str(e)}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)