# ─── Image de base Python ─────────────────────────────────
FROM python:3.11-slim

# ─── Dossier de travail dans le container ─────────────────
WORKDIR /app

# ─── Copier requirements et installer les dépendances ─────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Copier tout le projet dans le container ──────────────
COPY . .

# ─── Port exposé par Flask ────────────────────────────────
EXPOSE 5000

# ─── Commande de démarrage ────────────────────────────────
CMD ["python", "app.py"]
