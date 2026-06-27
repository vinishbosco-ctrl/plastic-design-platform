# PolyMind — AI-Assisted Plastic Design Platform

A full-stack materials science AI platform that predicts polymer properties,
estimates biodegradability, scores sustainability, and recommends greener alternatives.

---

## Quick Start

```bash
# 1. Clone / unzip the project
cd plastic-design-platform

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Launch (generates data + trains models on first run, ~60 s)
python run.py

# 4. Open in browser
open http://localhost:5050
```

---

## Project Structure

```
plastic-design-platform/
│
├── run.py                    ← ONE-COMMAND launcher
├── app.py                    ← Flask API backend
├── requirements.txt
│
├── data/
│   ├── generate_dataset.py   ← Synthetic dataset generator (2 000 samples)
│   └── plastics_dataset.csv  ← Generated on first run
│
├── models/
│   ├── train_models.py       ← Full ML training pipeline
│   ├── metadata.json         ← Feature names, metrics (generated)
│   └── model_*.pkl           ← Trained models (generated)
│
├── utils/
│   └── recommender.py        ← Recommendation & sustainability engine
│
├── templates/
│   └── index.html            ← Full single-page web app
│
└── static/
    ├── css/main.css
    ├── js/main.js
    └── img/                  ← SHAP plots (generated)
```

---

## Features

### Predictor Tab
- Adjust 8 structural/formulation inputs via sliders
- Click **Run AI Analysis** → instant prediction of 8 material properties
- Sustainability tier banner (Excellent / Good / Fair / Poor)
- Radar chart of normalised property profile
- Strengths & weaknesses cards
- Top 5 sustainable alternative recommendations with property comparison
- Formulation improvement tips

### Compare Tab
- Select any combination of the 13 reference plastics
- Side-by-side table with best/worst highlighting per property

### Rankings Tab
- Horizontal bar chart of all plastics by sustainability score
- Full sortable reference table with notes

### Science Tab
- Polymer fundamentals
- Key temperature concepts (Tg, Tm)
- Biodegradable vs compostable explainer
- How the AI works
- Green plastics hierarchy
- Feature glossary

---

## ML Models

| Target | Algorithm | R² | MAE |
|---|---|---|---|
| Tensile Strength | Gradient Boosting | 0.925 | 6.4 MPa |
| Density | Gradient Boosting | 0.629 | 0.075 g/cm³ |
| Elongation at Break | Gradient Boosting | 0.994 | 1.5 % |
| Glass Transition Temp | Gradient Boosting | 0.970 | 6.7 °C |
| Melting Point | Gradient Boosting | 0.882 | 13.2 °C |
| O₂ Permeability | Gradient Boosting | 0.910 | 8.6 |
| Sustainability Score | Gradient Boosting | 0.988 | 2.8 |
| Environmental Impact | Gradient Boosting | 0.988 | 0.29 |
| Biodegradability (clf) | Random Forest | Acc=0.973 | AUC=0.996 |

SHAP explainability plots are saved to `static/img/` after training.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web UI |
| POST | `/api/predict` | Predict properties for a formulation |
| GET | `/api/library` | Full plastic reference library |
| GET | `/api/rankings` | Plastics ranked by sustainability |
| GET | `/api/compare?names=PET,PLA` | Compare specific plastics |
| GET | `/api/metadata` | Model metadata & feature names |

### Example `/api/predict` request
```json
POST /api/predict
{
  "bio_based": 1,
  "crystallinity": 0.37,
  "chain_length": 100,
  "polar_groups": 2,
  "aromatic_rings": 0,
  "cross_link": 0,
  "additive_plasticizer": 0.05,
  "additive_filler": 0.0
}
```

---

## Replacing Synthetic Data with Real Data

To use real polymer data (e.g. from Polymer Genome or PolyInfo):

1. Export your dataset as a CSV with columns matching `FEATURES` in `train_models.py`
2. Replace `data/plastics_dataset.csv`
3. Run `python run.py --retrain`

Required columns: `bio_based`, `crystallinity`, `chain_length`, `polar_groups`,
`aromatic_rings`, `cross_link`, `additive_plasticizer`, `additive_filler`,
plus all target property columns listed in `REG_TARGETS`.

---

## Suggested Next Steps

1. **Real datasets** — PolyInfo (NIMS), Polymer Genome (Georgia Tech)
2. **SMILES input** — use RDKit to compute molecular descriptors from SMILES strings
3. **Molecular visualization** — 3Dmol.js for 3D polymer chain rendering
4. **Multi-objective optimization** — NSGA-II to find Pareto-optimal formulations
5. **Generative AI** — fine-tune an LLM on polymer literature for free-text Q&A
6. **LCA integration** — link to OpenLCA for full lifecycle assessment scores
7. **User accounts** — save formulations and track history

---

## Data Sources for Real-World Use

| Source | URL | What's in it |
|---|---|---|
| Polymer Genome | polymergenome.org | ML-ready polymer dataset, SMILES, DFT properties |
| PolyInfo | polyinfo.nims.go.jp | 20 000+ polymers, thermal/mechanical/optical |
| CROW DB | polymerdatabase.com | Solubility, Tg, density, optical |
| PubChem | pubchem.ncbi.nlm.nih.gov | Chemical structures + bioactivity |
| MatWeb | matweb.com | Broad materials DB incl. plastics |
