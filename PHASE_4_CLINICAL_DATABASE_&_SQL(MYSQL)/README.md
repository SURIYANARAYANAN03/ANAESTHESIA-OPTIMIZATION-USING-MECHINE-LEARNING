# 🗄️ PHASE 4 : CLINICAL DATABASE ENGNEERING & SQL ANALYTIC(MYSQL)

### 🎯 Clinical Objective :
Design a relational clinical database schema and execute production SQL queries for preoperative risk stratification, drug utilization audits, and ICU resource forecasting.

### 💻 Key SQL Analytical Queries :
* **High-Risk Cohort Stratification:** Identifying ASA III–V and emergency surgical patients requiring invasive arterial monitoring and post-op ICU beds using `CASE WHEN` and `CTEs`.
* **Drug & Contraindication Audits:** Querying patients with `Platelets < 80,000/µL` or `Anticoagulant` history to audit neuraxial block safety compliance.
* **Window Functions (`RANK`, `AVG OVER`):** Benchmarking average anesthesia recovery times (`recovery_time_min`) and intraoperative fluid volumes across surgical departments.

### 🛠️ Tech Stack :
* • `SQL (PostgreSQL / MySQL / SQLite)`
* • `CTEs`
* • `Window Functions`
* • `Relational Schema Design`
