# 🏥 Parapharmacie Paratech — Pipeline ML Complet

## Architecture : trigger → data → model execution → output storage

---

## 📌 Vue d'ensemble

Ce projet implémente un pipeline ML complet et automatisé pour la gestion
intelligente d'une parapharmacie, orchestré via **n8n**.

```
[Trigger n8n]
     │
     ▼
[SQL Server — DW_parapharmacie]
     │  Fact_Vente + Dim_produit + Fact_QualitProduit
     ▼
[Data Preparation — Jupyter]
     │  Merge · Nettoyage · Encoding · Scaling · Feature Engineering
     ▼
[4 Modèles ML — FastAPI :8000]
     ├── /predict/classification  → SAFE / MODERATE / RISKY
     ├── /predict/regression      → Prix estimé (EUR)
     ├── /predict/segmentation    → Cluster Budget / Premium / Risqué
     └── /recommend               → Top-5 produits similaires (TF-IDF)
     │
     ▼
[Output Storage]
     │  predictions_YYYY-MM-DD_HH.json
     └── logs/pipeline.log
```

---

## 🗂️ Structure du projet

```
parapharmacie_app/
├── notebook_complete.ipynb     # Data prep + entraînement modèles
├── api.py                      # FastAPI — expose les 4 modèles
├── workflow_paratech_n8n.json  # Workflow n8n (importable)
├── README.md                   # Cette documentation
├── models/
│   ├── classification_model.pkl
│   ├── scaler_class.pkl
│   ├── regression_model.pkl
│   ├── scaler_reg.pkl
│   ├── segmentation_model.pkl
│   ├── scaler_seg.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── tfidf_matrix.pkl
│   └── df_recommandation.pkl
├── outputs/
│   └── predictions_*.json      # Résultats horodatés
└── logs/
    └── pipeline.log            # Logs d'exécution
```

---

## ⚙️ Nodes n8n — Description de chaque étape

| Node                              | Type             | Rôle                                         | Décision de design                              |
| --------------------------------- | ---------------- | -------------------------------------------- | ----------------------------------------------- |
| **Cron — Trigger toutes 6h**      | Schedule Trigger | Démarre le pipeline automatiquement          | Choix : 6h pour équilibre fraîcheur/performance |
| **Webhook — Trigger manuel**      | Webhook          | Permet un déclenchement manuel via HTTP      | Utile pour les tests et démos                   |
| **Health Check**                  | HTTP GET         | Vérifie que l'API est active avant exécution | Évite les erreurs si l'API est down             |
| **HTTP Request — Classification** | HTTP POST        | Appelle `/predict/classification`            | Retourne SAFE/MODERATE/RISKY + probabilités     |
| **HTTP Request — Régression**     | HTTP POST        | Appelle `/predict/regression`                | Retourne prix estimé en EUR                     |
| **HTTP Request — Segmentation**   | HTTP POST        | Appelle `/predict/segmentation`              | Retourne cluster produit                        |
| **HTTP Request — Recommandation** | HTTP POST        | Appelle `/recommend`                         | Retourne top-5 similaires TF-IDF                |
| **Output Storage**                | Write File       | Sauvegarde JSON horodaté                     | Traçabilité complète des prédictions            |
| **Respond — Pipeline terminé**    | Respond Webhook  | Confirme l'exécution                         | Feedback pour monitoring                        |

---

## 🚀 Lancement

### 1. Installer les dépendances

```bash
pip install fastapi uvicorn joblib scikit-learn pandas numpy
```

### 2. Lancer l'API FastAPI

```bash
cd C:\Users\MSI-PC\Desktop\parapharmacie_app
uvicorn api:app --reload --port 8000
```

### 3. Tester l'API

Ouvre : http://localhost:8000/docs

### 4. Importer le workflow dans n8n

- Ouvre n8n : http://localhost:5678
- Menu → Import → Sélectionner `workflow_paratech_n8n.json`
- Activer le workflow

---

## 📊 Modèles ML

### Classification — Catégorie de risque

- **Algorithme** : Random Forest (200 estimateurs)
- **Target** : risk_category (0=SAFE, 1=MODERATE, 2=RISKY)
- **Features** : Quantity, PrixHt, Tva, id_categorie, id_marque, note, qualite_score

### Régression — Prédiction de prix

- **Algorithme** : Random Forest Regressor (200 estimateurs)
- **Target** : PrixHt (prix hors taxe)
- **Features** : Quantity, Tva, note, risk_score, qualite_score

### Segmentation — Clustering produits

- **Algorithme** : KMeans (3 clusters)
- **Clusters** : Budget (0) · Premium (1) · Risqué (2)
- **Features** : Quantity, PrixHt, note, risk_score

### Recommandation — Produits similaires

- **Algorithme** : TF-IDF + Cosine Similarity
- **Input** : Nom du produit
- **Output** : Top-N produits les plus similaires

---

## 🔒 Error Handling & Logs

Tous les appels API sont loggués dans `logs/pipeline.log` :

```
2024-01-15 10:00:00 | INFO  | 🔔 Trigger reçu — pipeline actif
2024-01-15 10:00:01 | INFO  | ✅ Classification résultat: SAFE
2024-01-15 10:00:01 | INFO  | ✅ Régression résultat: 12.50 EUR
2024-01-15 10:00:02 | ERROR | ❌ Erreur segmentation: model not loaded
```

---
