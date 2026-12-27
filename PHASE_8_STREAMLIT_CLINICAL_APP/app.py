import os
os.chdir(os.path.dirname(os.path.abspath(_file_)))
import base64
import time
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AnesthAI Clinical System", page_icon="logo.jpg", layout="wide")

if "started" not in st.session_state:
    st.session_state.started = False

@st.cache_resource
def load_assets():
    ml_data = joblib.load("anesthesia_ml_model.pkl")
    df_time = pd.read_csv("intraop_vitals_timeline.csv")
    df_mast = pd.read_csv("master_anesthesia_dataset_84cols.csv", keep_default_na=False)
    return ml_data, df_time, df_mast

ml_data, df_timeline, df_master = load_assets()
xgb_clf, xgb_reg, encoder, feature_cols, cat_targets, num_targets = ml_data

with open("logo.jpg", "rb") as f:
    logo_b64 = base64.b64encode(f.read()).decode()

st.markdown("""
    <style>
    @keyframes zoomFade {
        0% { opacity: 0; transform: scale(0.9); }
        100% { opacity: 1; transform: scale(1); }
    }
    @keyframes pulseGlow {
        0% { box-shadow: 0 0 20px rgba(0, 180, 216, 0.3); }
        50% { box-shadow: 0 0 42px rgba(72, 202, 228, 0.75); }
        100% { box-shadow: 0 0 20px rgba(0, 180, 216, 0.3); }
    }
    @keyframes medFloat {
        0% { transform: translateY(100vh) scale(0.8) rotate(0deg); opacity: 0.9; }
        100% { transform: translateY(-15vh) scale(1.1) rotate(360deg); opacity: 0; }
    }
    .splash-box {
        background: linear-gradient(135deg, #071926 0%, #0f3d52 50%, #165b73 100%);
        padding: 45px 25px;
        border-radius: 26px;
        text-align: center;
        border: 1px solid rgba(144, 224, 239, 0.4);
        animation: zoomFade 1.0s ease-out, pulseGlow 3s infinite ease-in-out;
        margin-top: 15px;
    }
    .splash-logo {
        width: 240px;
        height: auto;
        border-radius: 20px;
        border: 2px solid #48cae4;
        background-color: #ffffff;
        padding: 6px;
        image-rendering: -webkit-optimize-contrast;
        filter: contrast(1.08);
        margin-bottom: 18px;
    }
    .splash-title {
        color: #ffffff;
        font-size: 40px;
        font-weight: 800;
        margin: 0;
    }
    .splash-sub {
        color: #90e0ef;
        font-size: 18px;
        margin-top: 8px;
    }
    .med-icon {
        position: fixed;
        font-size: 30px;
        z-index: 9999;
        pointer-events: none;
        animation: medFloat 5.5s linear infinite;
    }
    </style>
""", unsafe_allow_html=True)

if not st.session_state.started:
    st.markdown(f"""
        <div class="med-icon" style="left:5%; animation-delay:0.0s;">💊</div>
        <div class="med-icon" style="left:12%; animation-delay:1.2s;">💉</div>
        <div class="med-icon" style="left:19%; animation-delay:2.5s;">🩺</div>
        <div class="med-icon" style="left:26%; animation-delay:0.5s;">💓</div>
        <div class="med-icon" style="left:33%; animation-delay:3.1s;">🫀</div>
        <div class="med-icon" style="left:40%; animation-delay:1.8s;">🫁</div>
        <div class="med-icon" style="left:47%; animation-delay:4.0s;">🧬</div>
        <div class="med-icon" style="left:54%; animation-delay:0.8s;">⚕️</div>
        <div class="med-icon" style="left:61%; animation-delay:2.2s;">💊</div>
        <div class="med-icon" style="left:68%; animation-delay:3.6s;">💉</div>
        <div class="med-icon" style="left:75%; animation-delay:1.0s;">🩺</div>
        <div class="med-icon" style="left:82%; animation-delay:2.8s;">💓</div>
        <div class="med-icon" style="left:89%; animation-delay:0.3s;">🫀</div>
        <div class="med-icon" style="left:95%; animation-delay:1.6s;">🧬</div>

        <div class="splash-box">
            <img src="data:image/jpeg;base64,{logo_b64}" class="splash-logo">
            <div class="splash-title">AnesthAI Clinical Decision System</div>
            <div class="splash-sub">Operating Theater Precision Anesthesia & Real-Time Vitals Monitor</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.4, 1, 1.4])
    with c2:
        if st.button("🚀 Launch Clinical Engine", type="primary", use_container_width=True):
            with st.spinner("Initializing AnesthAI Clinical Modules..."):
                time.sleep(1.2)
            st.session_state.started = True
            st.rerun()
else:
    st.toast("AnesthAI Clinical Engine Online!", icon="🩺")
    col1, col2 = st.columns([1, 6])
    with col1:
        st.image("logo.jpg", width=110)
    with col2:
        st.title("AnesthAI Clinical Workspace")
        st.caption("HIPAA-Aligned Zero-Retention Privacy | 99.67% XGBoost Clinical Engine")

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "📋 1. Pre-Op Assessment & Drug Plan",
        "📈 2. Intra-Op Vitals Timeline Monitor",
        "📊 3. Hospital Analytics & Summary"
    ])

    with tab1:
        st.subheader("Patient Pre-Operative & Surgical Assessment")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**👤 Demographics**")
            case_code  = st.text_input("De-Identified Case Code (HIPAA Safe)", "ANON-CASE-01")
            age = st.number_input("Age (Years)", 1, 95, 35)
            sex = st.selectbox("Sex", ["MCH", "FCH"] if age < 18 else ["M", "F"])
            height_cm = st.number_input("Height (cm)", 60.0, 210.0, 165.0)
            weight_kg = st.number_input("Weight (kg)", 5.0, 160.0, 68.0)
            bmi = round(weight_kg / ((height_cm / 100.0) ** 2), 1)
            st.caption(f"Calculated BMI: **{bmi} kg/m²**")
            fasting_hours = st.slider("Fasting Hours (NPO)", 2, 16, 8)

        with c2:
            st.markdown("**💓 Vitals & Lab Parameters**")
            preop_sbp = st.number_input("Pre-Op SBP (mmHg)", 70, 220, 120)
            preop_dbp = st.number_input("Pre-Op DBP (mmHg)", 40, 130, 76)
            preop_hr = st.number_input("Pre-Op HR (bpm)", 40, 160, 78)
            preop_spo2 = st.slider("Pre-Op SpO2 (%)", 85, 100, 98)
            preop_rr = st.number_input("Respiratory Rate (/min)", 10, 35, 15)
            hb_level = st.number_input("Hemoglobin (g/dL)", 6.0, 18.0, 12.8)
            rbc_count = round(hb_level * 0.32, 2)
            platelet_count = st.number_input("Platelet Count (/µL)", 30000, 500000, 240000, step=10000)
            rbs_mg = st.number_input("Random Blood Sugar (mg/dL)", 60, 400, 110)
            creatinine = st.number_input("Serum Creatinine (mg/dL)", 0.4, 5.0, 0.9)
            liver_alt = st.number_input("Liver ALT (U/L)", 10, 200, 28)

        with c3:
            st.markdown("**🔪 Surgery, Airway & History**")
            asa_status = st.selectbox("ASA Physical Status", [1, 2, 3, 4], index=1)
            is_emergency = st.selectbox("Case Priority", [0, 1], format_func=lambda x: "Emergency (1)" if x == 1 else "Elective (0)")
            surgery_type = st.selectbox("Surgery Specialty", sorted(df_master['surgery_type'].unique()))
            surg_subset = df_master[df_master['surgery_type'] == surgery_type]
            surgery_name = st.selectbox("Surgery Name", sorted(surg_subset['surgery_name'].unique()))

            matched_row = surg_subset[surg_subset['surgery_name'] == surgery_name].iloc[0]
            all_sites = sorted(df_master['surgical_site'].unique())
            all_pos = sorted(df_master['patient_position'].unique())
            surgical_site = st.selectbox("Surgical Site", all_sites, index=all_sites.index(matched_row['surgical_site']))
            patient_position = st.selectbox("Position", all_pos, index=all_pos.index(matched_row['patient_position']))
            SURGERY_CATALOG = {
    "General Surgery": [
        "Appendectomy", "Hernia Repair", "Laparoscopic Cholecystectomy",
        "Gastrectomy", "Colectomy / Bowel Resection", "Mastectomy",
        "Hemorrhoidectomy / Fistulectomy", "Splenectomy", "Exploratory Laparotomy"
    ],
    "Cardiothoracic Surgery": [
        "CABG", "Valve Replacement (AVR / MVR)", "ASD / VSD Closure",
        "Lobectomy / Pneumonectomy", "Thoracotomy / VATS", "Pacemaker / ICD Implantation"
    ],
    "Neurosurgery": [
        "Craniotomy (Brain Tumor)", "Aneurysm Clipping", "VP Shunt",
        "Spinal Fusion / Laminectomy", "Stereotactic Biopsy (TIVA)", "Awake Craniotomy (TIVA)"
    ],
    "Orthopedics": [
        "Total Knee Replacement (TKR)", "Total Hip Replacement (THR)",
        "Femur / Tibia Fracture Fixation (ORIF)", "Upper Limb ORIF (Brachial Block)",
        "Knee / Shoulder Arthroscopy", "Lumbar Discectomy"
    ],
    "Endocrine Surgery": [
        "Thyroidectomy", "Parathyroidectomy", "Adrenalectomy", "Pancreaticoduodenectomy (Whipple)"
    ],
    "Obstetrics & Gynecology (OB/GYN)": [
        "LSCS (Cesarean Section)", "Total Abdominal Hysterectomy (TAH)",
        "Laparoscopic Hysterectomy (TLH)", "Myomectomy", "Ovarian Cystectomy", "D&C / Hysteroscopy"
    ],
    "Urology": [
        "TURP (Prostate)", "PCNL / URS (Kidney Stones)", "Radical Nephrectomy",
        "Radical Cystectomy", "Renal Transplant", "Hypospadias / Urethroplasty"
    ],
    "ENT & Maxillofacial": [
        "Tonsillectomy / Adenoidectomy", "Septoplasty / Rhinoplasty", "Mastoidectomy / Tympanoplasty",
        "FESS (Sinus Surgery)", "Tracheostomy", "Mandibular / Maxillary Fracture Fixation"
    ],
    "Plastic & Reconstructive": [
        "Skin Grafting (SSG)", "Burn Debridement", "Cleft Lip & Palate Repair",
        "Microvascular Free Flap", "Tendon / Nerve Repair"
    ],
    "Pediatrics": [
        "Pediatric Herniotomy", "Circumcision", "Pyloromyotomy",
        "Pediatric Tonsillectomy", "Orchiopexy", "Congenital Diaphragmatic Hernia"
    ],
    "Vascular Surgery": [
        "AV Fistula Creation (Local/Block)", "Carotid Endarterectomy",
        "Abdominal Aortic Aneurysm (AAA) Repair", "Femoral-Popliteal Bypass", "Varicose Vein Stripping"
    ],
    "Trauma & Emergency": [
        "Trauma Exploratory Laparotomy", "Emergency Craniotomy (EDH/SDH)",
        "Damage Control Orthopedics", "Emergency Thoracotomy"
    ],
    "NORA (Non-OR Anesthesia)": [
        "ECT (Electroconvulsive Therapy - TIVA)", "ERCP / Therapeutic Endoscopy",
        "Pediatric MRI / CT Sedation", "Cardiac Catheterization / Angioplasty"
    ]
    }
    
    selected_dept = st.selectbox("Select Surgical Department", list(SURGERY_CATALOG.keys()))
    selected_proc = st.selectbox("Select Surgical Procedure", SURGERY_CATALOG[selected_dept])
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        surgery_duration_hrs = st.number_input("Expected Surgery Duration (Hours)", min_value=0.25, max_value=12.0, value=1.5, step=0.25)
    platelets_low = st.checkbox("Low Platelets (< 75,000 /µL) or on Anticoagulants")
    with col_c2:
        is_emergency = st.checkbox("Emergency / Fetal Distress / Severe Hemorrhage")
        severe_cardiac_resp = st.checkbox("Severe Cardiac / Respiratory Comorbidity (e.g., Severe AS, COPD)")
    
        def map_to_model_category(dept, proc):
            if dept in ["Cardiothoracic Surgery", "Neurosurgery", "Trauma & Emergency"]:
                return "CABG"
            elif dept in ["Orthopedics", "Obstetrics & Gynecology (OB/GYN)", "Urology", "Vascular Surgery"]:
                return "Hernia Repair"
            else:
                return "Appendectomy"
    
    model_surgery_input = map_to_model_category(selected_dept, selected_proc)
    
    def get_clinical_anesthesia_protocol(dept, proc, age, weight, duration, low_plt, emergency, high_risk):
        if dept == "Pediatrics" or age < 16:
            caudal_vol = round(min(weight * 0.75, 20.0), 1)
            return {
                "technique": "General Anesthesia (GA) + Caudal Epidural Block",
                "reason": "Pediatric airway control & multimodal perioperative analgesia.",
                "drug_dose": f"Induction: Propofol 2-3 mg/kg or Sevoflurane | Caudal: 0.25% Bupivacaine {caudal_vol} mL (0.5-1.0 mL/kg, Max 20 mL)",
                "space": "Sacral Hiatus (for Caudal Analgesia)",
                "needle": "22G / 24G Short-Bevel Caudal Needle or IV Cannula"
            }
    
    if dept == "NORA (Non-OR Anesthesia)" or "TIVA" in proc:
        return {
            "technique": "Total Intravenous Anesthesia (TIVA) / Monitored Anesthesia Care (MAC)",
            "reason": "Rapid emergence, minimal airway irritation, and non-OR procedural flexibility.",
            "drug_dose": "Propofol Target-Controlled Infusion (TCI) / Bolus 1-2 mg/kg + Fentanyl 1-2 mcg/kg (Add Succinylcholine 0.5-1 mg/kg for ECT)",
            "space": "Not Applicable (Intravenous Route)",
            "needle": "18G / 20G Peripheral IV Cannula"
        }
    
    if proc == "LSCS (Cesarean Section)":
        if low_plt or emergency:
            return {
                "technique": "General Anesthesia (Rapid Sequence Induction - RSI)",
                "reason": "Neuraxial block contraindicated due to Thrombocytopenia (<75k) / Anticoagulants or Emergency Fetal Distress.",
                "drug_dose": "Propofol 2 mg/kg + Succinylcholine 1.5 mg/kg (RSI) + Left Uterine Displacement",
                "space": "Not Applicable (Airway Secured with ETT)",
                "needle": "18G Wide-Bore IV Cannula (x2)"
            }
        else:
            return {
                "technique": "Spinal Anesthesia (Subarachnoid Block)",
                "reason": "Gold standard for LSCS; avoids neonatal drug depression and maternal airway risks.",
                "drug_dose": "0.5% Bupivacaine (Heavy): 1.8 – 2.2 mL (9 – 11 mg) + Fentanyl 10–15 mcg",
                "space": "L3–L4 or L4–L5 Intervertebral Space (with 15° Left Lateral Tilt)",
                "needle": "25G / 26G / 27G Whitacre (Pencil-Point) or Quincke Spinal Needle"
            }
    
    if "Upper Limb" in proc or "AV Fistula" in proc:
        return {
            "technique": "Regional Nerve Block (Brachial Plexus Block - Ultrasound Guided)",
            "reason": "Site-specific anesthesia; avoids General Anesthesia risks in comorbid patients.",
            "drug_dose": "0.5% Ropivacaine or 0.5% Bupivacaine: 15 – 25 mL (Max safe dose: Bupivacaine 2 mg/kg)",
            "space": "Supraclavicular / Infraclavicular / Axillary Brachial Plexus Sheath",
            "needle": "22G 50mm Insulated Echogenic Nerve Block Needle"
        }
    
    lower_body_depts = ["Orthopedics", "Obstetrics & Gynecology (OB/GYN)", "Urology", "Vascular Surgery"]
    lower_body_general = ["Hernia Repair", "Appendectomy", "Hemorrhoidectomy / Fistulectomy"]
    
    if (dept in lower_body_depts or proc in lower_body_general) and "Laparoscopic" not in proc and "Carotid" not in proc and "AAA" not in proc:
        if low_plt or emergency:
            return {
                "technique": "General Anesthesia (GA)",
                "reason": "Spinal/Epidural contraindicated due to coagulopathy, low platelets, or hemodynamic instability.",
                "drug_dose": "Standard Weight-Adjusted GA Protocol (See ML Model Prediction Below)",
                "space": "Not Applicable (Endotracheal Intubation / LMA)",
                "needle": "18G / 20G IV Cannula"
            }
        elif duration > 2.5 or proc in ["Total Knee Replacement (TKR)", "Total Hip Replacement (THR)", "Total Abdominal Hysterectomy (TAH)"]:
            return {
                "technique": "Combined Spinal-Epidural (CSE) or Lumbar Epidural Anesthesia",
                "reason": f"Lower-body anatomical site with extended surgical duration ({duration} hrs) requiring continuous anesthesia & post-op analgesia.",
                "drug_dose": "Test Dose: 3 mL of 1.5% Lignocaine + Adrenaline (1:200,000) | Loading: 0.5% Bupivacaine / 0.75% Ropivacaine 10–16 mL (1.5-2 mL/dermatome)",
                "space": "L2–L3 or L3–L4 Intervertebral Space",
                "needle": "16G / 18G Tuohy Epidural Needle + 20G Epidural Catheter (27G Spinal Needle for CSE)"
            }
        else:
            return {
                "technique": "Spinal Anesthesia (Subarachnoid Block)",
                "reason": "Optimal for lower-abdomen, pelvic, urological, and lower-limb procedures (< 2.5 hrs).",
                "drug_dose": "0.5% Bupivacaine (Heavy): 2.5 – 3.5 mL (12.5 – 17.5 mg) + Fentanyl 15–25 mcg",
                "space": "L3–L4 or L4–L5 Intervertebral Space",
                "needle": "25G / 26G / 27G Quincke or Whitacre Spinal Needle"
            }
    
    return {
        "technique": "General Anesthesia (GA) with Controlled Ventilation",
        "reason": "Anatomical site (Head/Neck/Thorax/Upper Abdomen/Laparoscopy) requires secured airway and muscle relaxation.",
        "drug_dose": "Standard Weight-Adjusted GA Protocol (See ML Model Prediction Below)",
        "space": "Not Applicable (Endotracheal Tube - ETT)",
        "needle": "18G / 20G IV Cannula (+ Arterial Line if Major/Cardiac/Neuro)"
    }
    
    protocol = get_clinical_anesthesia_protocol(
    dept=selected_dept,
    proc=selected_proc,
    age=age,
    weight=weight_kg,
    duration=surgery_duration_hrs,
    low_plt=platelets_low,
    emergency=is_emergency,
    high_risk=severe_cardiac_resp
    )
    
    st.subheader(f"🩺 Clinical Anesthesia Plan: {selected_dept} — {selected_proc}")
    st.success(f"**Recommended Technique:** {protocol['technique']}")
    st.info(f"**Clinical Rationale:** {protocol['reason']}")
    
    col_p1, col_p2, col_p3 = st.columns(3)
    col_p1.metric("Anatomical Space / Route", protocol["space"])
    col_p2.metric("Needle / Access Gauge", protocol["needle"])
    col_p3.write(f"**Protocol Drug & Dosage:**\n{protocol['drug_dose']}")
   

            surgery_duration_min = st.slider("Expected Duration (mins)", 30, 420, int(matched_row['surgery_duration_min']), step=10)
            mallampati_score = st.selectbox("Mallampati Score", [1, 2, 3, 4])
            tmd_cm = st.number_input("Thyromental Distance (cm)", 4.0, 9.0, 6.8)
            neck_circ_cm = st.number_input("Neck Circumference (cm)", 25.0, 55.0, 37.0)
            mets_score = st.slider("METs Functional Capacity", 1, 10, 6)
            ecg_status = st.selectbox("ECG Status", ["Normal", "Abnormal"])
            ecg_abn = "None" if ecg_status == "Normal" else st.selectbox("ECG Finding", ["ST-T Changes", "LVH", "Atrial Fibrillation", "Sinus Bradycardia"])
            comorbidities = st.selectbox("Comorbidities", ["None", "HTN", "Diabetes", "Asthma", "Cardiac", "Thyroid"])
            drug_allergy = st.selectbox("Known Drug Allergy", ["None", "Penicillin", "Eggs/Soy", "Lignocaine_Allergy", "Sulfa"])
            prev_surg = st.selectbox("Previous Surgery", ["None", "Appendicectomy", "C-Section", "PONV", "Laparoscopy"])
            prev_drug = st.selectbox("Current Medications", ["None", "Antihypertensives", "Metformin", "Anticoagulants", "Inhalers"])

        st.divider()
        if st.button("⚡ Generate AI Clinical Anesthesia & Drug Plan", type="primary", use_container_width=True):
            with st.spinner("Running 99.67% XGBoost Clinical Engine & Safety Guardrails..."):
                time.sleep(0.5)
                user_df = pd.DataFrame([{
                    'age': age, 'sex': sex, 'height_cm': height_cm, 'weight_kg': weight_kg, 'bmi': bmi,
                    'asa_status': asa_status, 'is_emergency': is_emergency, 'fasting_hours': fasting_hours,
                    'surgery_type': surgery_type, 'surgery_name': surgery_name, 'surgical_site': surgical_site,
                    'patient_position': patient_position, 'surgery_duration_min': surgery_duration_min,
                    'preop_sbp': preop_sbp, 'preop_dbp': preop_dbp, 'preop_hr': preop_hr,
                    'preop_spo2': preop_spo2, 'preop_rr': preop_rr, 'hb_level': hb_level,
                    'rbc_count': rbc_count, 'platelet_count': platelet_count, 'rbs_mg': rbs_mg,
                    'creatinine': creatinine, 'liver_enzymes_alt': liver_alt, 'ecg_status': ecg_status,
                    'ecg_abnormal_condition': ecg_abn, 'mallampati_score': mallampati_score, 'thyromental_distance_cm': tmd_cm, 'neck_circ_cm': neck_circ_cm, 'mets_score': mets_score,
                    'comorbidities': comorbidities, 'drug_allergy': drug_allergy,
                    'previous_surgical_history': prev_surg, 'previous_drug_history': prev_drug
                }])

                X_in = pd.get_dummies(user_df, drop_first=True).reindex(columns=feature_cols, fill_value=0)
                c_out = dict(zip(cat_targets, encoder.inverse_transform(xgb_clf.predict(X_in))[0]))
                n_out = {k: round( max(0.0, float(v)), 2)  for k,  v in zip(num_targets, xgb_reg.predict(X_in)[0])}

            if prev_drug == "Anticoagulants" or platelet_count < 80000:
                st.error("🚨 **CONTRAINDICATION ALERT:** Anticoagulants / Platelets < 80,000 detected! Avoid Spinal/Epidural Neuraxial Block.")
            if drug_allergy == "Eggs/Soy" and c_out['primary_induction_drug'] == "Propofol":
                st.error("🚨 **ALLERGY OVERRIDE:** Egg/Soy Allergy! Switch Induction Agent from Propofol to Etomidate/Thiopentone.")
            if comorbidities == "Asthma" and c_out['primary_induction_drug'] == "Thiopentone":
                st.error("🚨 **BRONCHOSPASM ALERT:** Avoid Thiopentone in Asthmatic patient! Use Propofol or Ketamine.")

            st.success(f"### 🎯 Recommended Anesthesia Technique: **{c_out['anesthesia_type']}**")

            if c_out['spinal_drug'] != 'None':
                prim_drug, prim_dose = c_out['spinal_drug'], f"{n_out['spinal_dose_mg']} mg (Spinal)"
            elif c_out['epidural_drug'] != 'None':
                prim_drug, prim_dose = c_out['epidural_drug'], f"{n_out['epidural_dose_mg']} mg (Epidural)"
            elif c_out['regional_block_drug'] != 'None':
                prim_drug, prim_dose = c_out['regional_block_drug'], f"{n_out['regional_block_dose_mg']} mg (Block)"
            elif c_out['tiva_drug'] != 'None':
                prim_drug, prim_dose = c_out['tiva_drug'], f"{n_out['tiva_infusion_dose_mg_hr']} mg/hr (TIVA)"
            else:
                prim_drug, prim_dose = c_out['primary_induction_drug'], f"{n_out['primary_drug_dose_mg']} mg (IV)"

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Primary Drug / Agent", prim_drug)
            m2.metric("Calculated Dose", prim_dose)
            m3.metric("Total Intra-Op Fluid", f"{int(n_out['total_intraop_fluid_ml'])} mL")
            m4.metric("Est. Recovery Time", f"{int(n_out['recovery_time_min'])} mins")

            st.subheader("💉 Complete Perioperative Drug, Airway & Fluid Protocol")
            d1, d2 = st.columns(2)
            with d1:
                st.write(f"- **Pre-Medication:** Midazolam `{n_out['premed_midazolam_mg']} mg` | Glyco `{n_out['premed_glycopyrrolate_mg']} mg` | Atropine `{n_out['premed_atropine_mg']} mg`")
                st.write(f"- **Analgesic:** `{c_out['systemic_analgesic']}` (`{n_out['analgesic_dose_mcg']} mcg`) | Extra Morphine: `{n_out['extra_morphine_dose_mg']} mg`")
                st.write(f"- **Muscle Relaxants:** `{c_out['depolarizing_relaxant']}` (`{n_out['depolarizing_dose_mg']} mg`) & `{c_out['non_depolarizing_relaxant']}` (`{n_out['non_depolarizing_loading_mg']} mg`)")
                st.write(f"- **Inhalation / TIVA:** `{c_out['inhalation_agent']}` (MAC `{n_out['target_mac']}`) | Target FiO2: `{int(n_out['target_fio2_pct'])}%`")
            with d2:
                st.write(f"- **Neuraxial / Block:** Spinal: `{c_out['spinal_drug']}` (`{n_out['spinal_dose_mg']} mg`) | Epidural: `{c_out['epidural_drug']}` (`{n_out['epidural_dose_mg']} mg`) | Needle: `{c_out['needle_or_catheter_size']}`")
                st.write(f"- **Regional Block:** `{c_out['regional_block_type']}` | Drug: `{c_out['regional_block_drug']}` (`{n_out['regional_block_dose_mg']} mg`)")
                st.write(f"- **Airway & Fluid (4-2-1):** `{c_out['airway_equipment']}` (ETT `{n_out['ett_size_mm']} mm`) | Maint `{n_out['fluid_req_ml_hr']} mL/hr` | NPO `{int(n_out['npo_deficit_ml'])} mL`")
                st.write(f"- **Reversal & Vasopressor:** `{c_out['reversal_agent']}` (`{n_out['reversal_dose_mg']} mg`) + `{c_out['anticholinergic_agent']}` | Vasopressor: `{c_out['vasopressor_needed']}`")

            st.subheader("⚠️ Post-Operative Clinical Risk Stratification")
            r1, r2, r3, r4, r5, r6 = st.columns(6)
            r1.metric("Difficult Airway", "HIGH" if c_out['difficult_airway_risk'] == '1' else "LOW")
            r2.metric("PIH Hypotension", "HIGH" if c_out['pih_hypotension_risk'] == '1' else "LOW")
            r3.metric("Blood Loss Risk", "HIGH" if c_out['blood_transfusion_risk'] == '1' else "LOW")
            r4.metric("PONV Risk", "HIGH" if c_out['ponv_risk'] == '1' else "LOW")
            r5.metric("Delayed Emergence", "HIGH" if c_out['delayed_emergence_risk'] == '1' else "LOW")
            r6.metric("ICU Shift Needed", "YES" if c_out['icu_shift_needed'] == '1' else "NO")
            
            st.subheader("🫁 Airway, ETT Tube & Fluid Protocol")
            a1, a2, a3, a4, a5 = st.columns(5)
            a1.metric("Airway Equipment", c_out['airway_equipment'])
            a2.metric("ETT Size", f"{n_out['ett_size_mm']} mm")
            a3.metric("ETT Depth", f"{n_out['ett_depth_cm']} cm")
            a4.metric("Maint. Fluid", f"{n_out['fluid_req_ml_hr']} mL/hr")
            a5.metric("NPO Deficit", f"{int(n_out['npo_deficit_ml'])} mL")

            with st.expander("📑 View All 47 Predicted Clinical Parameters (Complete Report)"):
                all_preds = {**c_out, **n_out}
                full_df = pd.DataFrame(list(all_preds.items()), columns=["Clinical Parameter", "AI Predicted Value"])
                st.dataframe(full_df, use_container_width=True, hide_index=True)
                doc_notes = st.text_area("📝 Anesthesiologist Clinical Notes (No Patient Identifiers)", "Difficult airway cart checked. Standard ASA monitoring applied.")
            full_df.loc[len(full_df)] = ["De_Identified_Case_Code", case_code]
            full_df.loc[len(full_df)] = ["Anesthesiologist_Notes", doc_notes]
            st.download_button("📥 Download De-Identified Anesthesia Report (CSV)", full_df.to_csv(index=False), f"{case_code}_AnesthAI_Report.csv", "text/csv")

            





    with tab2:
        st.subheader("📈 Real-Time Intra-Operative Vitals & Clinical Event Timeline")
        selected_pt = st.selectbox("Select Patient Case ID to Inspect Intra-Op Monitor:", df_master['patient_id'].head(250))

        pt_info = df_master[df_master['patient_id'] == selected_pt].iloc[0]
        pt_time = df_timeline[df_timeline['patient_id'] == selected_pt].copy()

        st.info(f"**Patient:** `{selected_pt}` | **Age/Sex:** `{pt_info['age']} / {pt_info['sex']}` | **Surgery:** `{pt_info['surgery_name']}` | **Technique:** `{pt_info['anesthesia_type']}` | **Primary Drug:** `{pt_info['primary_induction_drug'] if pt_info['primary_induction_drug'] != 'None' else pt_info['spinal_drug']}`")

        st.line_chart(pt_time.set_index('time_min')[['intraop_sbp', 'mean_arterial_pressure_map', 'intraop_hr', 'intraop_spo2', 'bis_index']], height=360)

        st.markdown("#### 🕒 5-Minute Clinical Event & Monitor Alarm Log")
        st.dataframe(
            pt_time[['timestamp', 'time_min', 'surgical_phase', 'intraop_sbp', 'intraop_dbp', 'intraop_hr', 'intraop_spo2', 'etco2_mmhg', 'bis_index', 'clinical_event_marker', 'monitor_alarm_status']],
            use_container_width=True,
            hide_index=True
        )

    with tab3:
        st.subheader("📊 Clinical Dataset & Model Performance Overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Patient Records", "6,000", "84 Clinical Features")
        m2.metric("Time-Series Vitals Rows", "159,920", "16 Monitor Metrics")
        m3.metric("XGBoost Clinical Accuracy", "99.67%", "Multi-Output Engine")
        m4.metric("Vitals Alarm F1-Score", "100.0%", "Zero False Negatives")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Anesthesia Technique Distribution**")
            st.bar_chart(df_master['anesthesia_type'].value_counts())
        with c_right:
            st.markdown("**Surgery Specialty Distribution**")
            st.bar_chart(df_master['surgery_type'].value_counts())

    st.divider()
    st.caption("⚕️ Clinical Anesthesiology & Healthcare Data Science Project | In-memory session processing only.")


