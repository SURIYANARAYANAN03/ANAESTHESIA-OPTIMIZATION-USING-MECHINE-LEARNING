# 🤖 PHASE 7: MULTI-OUTPUT CLINICAL MACHINE LEARNING ENGINE (DUAL XGBOOST) :

### 🎯 Clinical Objective :
Train and validate a high-precision, multi-output clinical decision engine capable of predicting **47 simultaneous perioperative targets** (18 clinical classifications and 29 continuous drug dosages/parameters) with **99.67% accuracy**.

### 🧠 Model Architecture :
* **Dual XGBoost Pipeline :**
  * `XGBClassifier` (`MultiOutputClassifier`): Predicts optimal anesthesia technique, primary induction agent, neuromuscular blocker, airway equipment, and post-op clinical risks.
  * `XGBRegressor` (`MultiOutputRegressor`): Predicts exact milligram (`mg`) and microgram (`mcg`) drug dosages, ETT tube size (`mm`), ETT depth (`cm`), and recovery time (`mins`).
* **Model Serialization :** Exported as a unified production bundle (`anesthesia_ml_model.pkl`) via `joblib` for real-time inference in Phase 8.

### 🛠️ Tech Stack :
* • `XGBoost`
* • `Scikit-Learn`
* • `Joblib`
* • `Pandas`
* • `NumPy`

