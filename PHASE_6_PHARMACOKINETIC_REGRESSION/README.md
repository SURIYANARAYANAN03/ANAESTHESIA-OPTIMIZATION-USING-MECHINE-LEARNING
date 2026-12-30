# 💊 PHASE 6: PHARMACOKINETIC REGRESSION & DOsage optimization modelling :

### 🎯 Clinical Objective :
Develop weight-adjusted pharmacokinetic regression models to predict precise intravenous induction dosages, maintenance infusion rates, and perioperative fluid requirements while preventing drug under-dosing or toxicity.

### 🔬 Key Analytical Workflows :
* **Weight & Age-Adjusted Induction Modeling:** Multiple Linear Regression & Ridge/Lasso modeling for Propofol, Thiopentone, Etomidate, and Ketamine based on patient weight (`weight_kg`), ASA physical status, and hemodynamic baseline.
* **4-2-1 Holliday-Segar Fluid & NPO Deficit Modeling:** Automated calculation of hourly maintenance fluids (`mL/hr`) and preoperative fasting replacement volumes (`mL`).
* **Logistic Regression for Binary Risk:** Predicting high-risk clinical outcomes (Intraoperative Hypotension, Difficult Airway, and Post-Op ICU Shift requirement).

### 🛠️ Tech Stack :
* • `Python`
* • `Scikit-Learn`
* • `Statsmodels`
* • `Pandas`
* • `NumPy`
