# VeyloraX — Détection de véhicules

Expérimentation de vision par ordinateur pour la détection de véhicules routiers, avec interface Streamlit et essais d’entraînement depuis zéro, transfer learning et fine-tuning.

## Structure

- `notebook/eda.ipynb` : exploration du jeu de données.
- `src/espace/` : expériences de détection.
- `app.py` : démo Streamlit utilisant YOLO.

## Démarrage

Prépare le poids YOLO attendu par `app.py`, installe Streamlit, OpenCV, NumPy, Pillow et Ultralytics, puis lance `streamlit run app.py`.
