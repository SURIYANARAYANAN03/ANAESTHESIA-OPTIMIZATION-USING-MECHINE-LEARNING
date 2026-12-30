# 🏗️ PHASE 1 : CLINICAL DATA ARCHITECHURE & GOVERNANCE(HIPAA) :

### 🎯 Clinical Objective :
Establish a HIPAA-compliant, de-identified perioperative data architecture modeled on the **SNUH VitalDB (6,000 Surgical Cases)** dataset across **84 clinical, physiological, and pharmacological features**.

### 🔒 Data Governance & Design :
* **HIPAA De-Identification:** All patient identifiers (MRN, Name, DOB) are stripped and replaced with anonymized case tokens (`CASE-XXXXX`).
* **84-Column Perioperative Schema:** Structured into Pre-Op Demographics, ASA Physical Status, Airway Metrics (`Mallampati`, `TMD`, `Neck Circumference`), Baseline Labs (`Hb`, `Platelets`, `Creatinine`, `ALT`), Surgical Specialty, and 47 Anesthetic Outcomes.
* **Clinical Safety Guardrails:** Rule-based clinical validation checks for thrombocytopenia (`< 75,000–80,000/µL`), anticoagulants, and drug allergies (`Eggs/Soy`, `Lignocaine`).

### 🛠️ Tech Stack :
* • `Python`
* • `Pandas`
* • `HIPAA De-Identification Standards`
* • `Clinical Data Modeling`
