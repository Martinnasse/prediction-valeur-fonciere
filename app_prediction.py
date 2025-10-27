import streamlit as st
import json
import joblib
import numpy as np
import pandas as pd
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
import re
import math
import h3

# ---------------------------
# Config page
# ---------------------------
st.set_page_config(
    page_title="Estimation Immobilière",
    page_icon="🏡",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------
# CSS
# ---------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .main { background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%); padding: 0; }
    .block-container { padding-top: 1.5rem !important; padding-bottom: 1rem !important; max-width: 900px; }
    .app-header { text-align: center; margin-bottom: 1.5rem; padding: 1.25rem 1rem; background: white; border-radius: 16px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
    .app-title { font-size: 2rem; font-weight: 700; background: linear-gradient(135deg, #667eea 0%, #f093fb 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; letter-spacing: -0.02em; }
    .app-subtitle { font-size: 0.95rem; color: #6b7280; margin-top: 0.25rem; font-weight: 400; }
    .section-card { background: white; border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem; box-shadow: 0 2px 12px rgba(0,0,0,0.08); border: 1px solid #f0f0f0; position: relative; overflow: hidden; }
    .section-card::before { content: ''; position: absolute; top: 0; left: 0; width: 4px; height: 100%; background: var(--section-color); }
    .section-card.blue::before { background: linear-gradient(180deg, #3b82f6, #2563eb); }
    .section-card.purple::before { background: linear-gradient(180deg, #8b5cf6, #7c3aed); }
    .section-card.green::before { background: linear-gradient(180deg, #10b981, #059669); }
    .section-card.orange::before { background: linear-gradient(180deg, #f59e0b, #d97706); }
    .section-title { font-size: 1rem; font-weight: 600; color: #1a1a1a; margin: 0 0 1rem 0; display: flex; align-items: center; gap: 0.5rem; }
    .section-icon { font-size: 1.2rem; filter: drop-shadow(0 2px 4px rgba(0,0,0,0.1)); }
    .stNumberInput > div > div > input, .stSelectbox > div > div > select, .stTextInput > div > div > input {
        border-radius: 8px; border: 1.5px solid #e5e7eb; padding: 0.5rem 0.75rem; font-size: 0.9rem; transition: all 0.2s; background: #fafafa;
    }
    .stNumberInput > div > div > input:focus, .stSelectbox > div > div > select:focus, .stTextInput > div > div > input:focus {
        border-color: #667eea; background: white; box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    label { font-weight: 500; color: #374151; font-size: 0.825rem; margin-bottom: 0.25rem; }
    .stButton > button {
        width: 100%; background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        color: white; border: none; border-radius: 12px; padding: 0.875rem 2rem; font-size: 1rem; font-weight: 600; margin-top: 1rem;
        transition: all 0.3s; box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4); letter-spacing: 0.01em;
    }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 25px rgba(102, 126, 234, 0.5); }
    .result-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%); border-radius: 16px; padding: 2rem 1.5rem;
        text-align: center; margin-top: 1rem; box-shadow: 0 8px 30px rgba(102, 126, 234, 0.4);
    }
    .result-label { font-size: 0.8rem; color: rgba(255,255,255,0.85); text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; margin-bottom: 0.5rem; }
    .result-value { font-size: 2.75rem; font-weight: 700; color: white; margin: 0.5rem 0; letter-spacing: -0.02em; text-shadow: 0 2px 10px rgba(0,0,0,0.2); }
    .result-detail { font-size: 0.95rem; color: rgba(255,255,255,0.9); font-weight: 500; margin-top: 0.5rem; }
    .summary-card { background: linear-gradient(135deg, #f0f9ff 0%, #e0e7ff 100%); border-radius: 12px; padding: 1.25rem; margin-top: 1rem; border-left: 4px solid #667eea; }
    .summary-card p { margin: 0.4rem 0; color: #4b5563; font-size: 0.85rem; line-height: 1.5; }
    .summary-card strong { color: #1f2937; font-weight: 600; }
    .stAlert { border-radius: 10px; border: none; padding: 1rem; font-size: 0.9rem; }
    .success-message { background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%); border-left: 4px solid #10b981; border-radius: 8px; padding: 0.75rem 1rem; margin: 0.75rem 0; color: #065f46; font-size: 0.875rem; font-weight: 500; }
    .stSpinner > div { border-top-color: #667eea !important; }
    .footer { text-align: center; padding: 1rem 0; color: rgba(255,255,255,0.8); font-size: 0.8rem; }
    .stForm { margin-bottom: 0; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.75rem; }
    @media (max-width: 640px) { .app-title { font-size: 1.75rem; } .result-value { font-size: 2.25rem; } .block-container { padding-top: 1rem !important; } }
    @media (min-width: 1024px) { .block-container { max-width: 950px; } }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
    .row-widget.stRadio { padding-top: 0; }
    .stNumberInput, .stSelectbox, .stTextInput { margin-bottom: 0; }
</style>
""", unsafe_allow_html=True)

# ---------------------------
# Constantes
# ---------------------------
DEPARTEMENTS_AUTORISES = [75, 77, 78, 91, 92, 93, 94, 95]
NOMS_DEPARTEMENTS = {
    75: "Paris", 77: "Seine-et-Marne", 78: "Yvelines",
    91: "Essonne", 92: "Hauts-de-Seine", 93: "Seine-Saint-Denis",
    94: "Val-de-Marne", 95: "Val-d'Oise"
}
H3_RES = 8

# ---------------------------
# Chargements
# ---------------------------
@st.cache_resource
def load_model():
    return joblib.load("model_final_xgboost.joblib")

@st.cache_data
def load_zone_prices():
    df = pd.read_pickle("prix_zones.pkl")
    df = df[['zone_h3', 'prix_m2_median_zone']].dropna().drop_duplicates('zone_h3')
    mapping = dict(zip(df['zone_h3'], df['prix_m2_median_zone']))
    centroids = {z: h3.cell_to_latlng(z) for z in mapping.keys()}
    global_median = float(df['prix_m2_median_zone'].median()) if len(df) else 7000.0
    return mapping, centroids, global_median

model = load_model()
ZONE_PRICE_MAP, ZONE_CENTROIDS, GLOBAL_MEDIAN_M2 = load_zone_prices()

# ---------------------------
# Géocodage
# ---------------------------
def extract_department_from_location(location):
    try:
        address = location.raw.get('address', {})
        postcode = address.get('postcode', '')
        if postcode:
            m = re.match(r'^(\d{2})', postcode)
            if m:
                return int(m.group(1))
        full_address = location.address
        for dept_code in DEPARTEMENTS_AUTORISES:
            if str(dept_code) in full_address:
                return dept_code
        return None
    except:
        return None

@st.cache_data
def geocode_address(address):
    try:
        geolocator = Nominatim(user_agent="estimation_immobiliere_v2", timeout=10)
        location = geolocator.geocode(address + ", Île-de-France, France", addressdetails=True)
        if location:
            dept = extract_department_from_location(location)
            return location.latitude, location.longitude, dept, location.address
        return None, None, None, None
    except (GeocoderTimedOut, GeocoderServiceError):
        return None, None, None, None

# ---------------------------
# H3 helpers
# ---------------------------
def haversine(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p = math.pi / 180
    dlat = (lat2 - lat1) * p
    dlon = (lon2 - lon1) * p
    a = (math.sin(dlat/2)**2) + math.cos(lat1*p) * math.cos(lat2*p) * (math.sin(dlon/2)**2)
    return 2 * r * math.asin(math.sqrt(a))

def zone_price_from_latlon(lat, lon):
    z = h3.latlng_to_cell(lat, lon, H3_RES)
    if z in ZONE_PRICE_MAP:
        return float(ZONE_PRICE_MAP[z]), z
    if not ZONE_CENTROIDS:
        return GLOBAL_MEDIAN_M2, None
    best_zone, best_dist = None, float('inf')
    for zc, (clat, clon) in ZONE_CENTROIDS.items():
        d = haversine(lat, lon, clat, clon)
        if d < best_dist:
            best_dist = d
            best_zone = zc
    if best_zone is None:
        return GLOBAL_MEDIAN_M2, None
    return float(ZONE_PRICE_MAP.get(best_zone, GLOBAL_MEDIAN_M2)), best_zone

# ---------------------------
# Prétraitement & prédiction
# ---------------------------
def preprocess_input(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])
    df['nbapt1pp'] = (df['nbapt'] == 1).astype(int)
    df['nbapt2pp'] = (df['nbapt'] == 2).astype(int)
    df['nbapt3pp'] = (df['nbapt'] == 3).astype(int)
    df['nbapt4pp'] = (df['nbapt'] == 4).astype(int)
    df['nbapt5pp'] = (df['nbapt'] >= 5).astype(int)
    for m in range(2, 13):
        df[f'moismut_{m}'] = (df['mois'] == m).astype(int)
    for dep in [77, 78, 91, 92, 93, 94, 95]:
        df[f'coddep_{dep}'] = (df['coddep'] == dep).astype(int)
    expected_cols = [
        'anneemut','vefa','nblot','nbpar','sterr','nblocdep',
        'nbapt1pp','nbapt2pp','nbapt3pp','nbapt4pp','nbapt5pp','sbatapt',
        'latitude','longitude','prix_m2_median_zone',
        'moismut_2','moismut_3','moismut_4','moismut_5','moismut_6',
        'moismut_7','moismut_8','moismut_9','moismut_10','moismut_11','moismut_12',
        'coddep_77','coddep_78','coddep_91','coddep_92','coddep_93','coddep_94','coddep_95'
    ]
    for c in expected_cols:
        if c not in df.columns:
            df[c] = 0
    return df[expected_cols]

def predict_value(data: dict) -> float:
    df_input = preprocess_input(data)
    y_pred_log = model.predict(df_input)
    return float(np.expm1(y_pred_log)[0])

# ---------------------------
# UI — Header
# ---------------------------
st.markdown("""
<div class="app-header">
    <h1 class="app-title">🏡 Estimation Immobilière</h1>
    <p class="app-subtitle">Estimation intelligente en Île-de-France</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------
# Formulaire
# ---------------------------
with st.form("prediction_form"):
    st.markdown("""
    <div class="section-card blue">
        <div class="section-title"><span class="section-icon">📍</span> Localisation du bien</div>
    """, unsafe_allow_html=True)
    adresse = st.text_input(
        "Adresse complète",
        placeholder="Ex: 10 rue de la Paix, 75002 Paris",
        help="L'adresse doit être en Île-de-France (75, 77, 78, 91, 92, 93, 94, 95)"
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card purple">
        <div class="section-title"><span class="section-icon">📅</span> Période de transaction</div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        annee = st.number_input("Année", min_value=2000, max_value=2030, value=2024, step=1)
    with col2:
        mois_labels = ["Jan", "Fév", "Mars", "Avr", "Mai", "Juin", "Juil", "Août", "Sept", "Oct", "Nov", "Déc"]
        mois = st.selectbox("Mois", options=list(range(1, 13)), format_func=lambda x: mois_labels[x-1], index=2)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card green">
        <div class="section-title"><span class="section-icon">🏢</span> Caractéristiques du bien</div>
    """, unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        type_apt_labels = {1: "T1 (Studio)", 2: "T2", 3: "T3", 4: "T4", 5: "T5 et plus"}
        nbapt = st.selectbox("Type d'appartement", options=[1, 2, 3, 4, 5], format_func=lambda x: type_apt_labels[x], index=2)
    with col4:
        sbatapt = st.number_input("Surface totale (m²)", min_value=10.0, max_value=500.0, value=65.0, step=5.0)
    col5, col6, col7 = st.columns(3)
    with col5:
        nblot = st.number_input("Nombre de lots", min_value=1, max_value=50, value=1, step=1)
    with col6:
        nbpar = st.number_input("Nombre de parcelles", min_value=1, max_value=20, value=1, step=1)
    with col7:
        nblocdep = st.number_input("Locaux dépendants", min_value=0, max_value=10, value=1, step=1)
    vefa = st.selectbox("Vente en état futur d'achèvement (VEFA)", options=[0, 1], format_func=lambda x: "✓ Oui" if x == 1 else "✗ Non", index=0)
    st.markdown("</div>", unsafe_allow_html=True)

    submitted = st.form_submit_button("✨ Estimer la valeur")

    if submitted:
        if not adresse or len(adresse.strip()) < 5:
            st.error("❌ Veuillez saisir une adresse valide.")
        else:
            with st.spinner("🔍 Géolocalisation et analyse..."):
                lat, lon, dept, full_address = geocode_address(adresse)

            if lat is None or lon is None:
                st.error("❌ Adresse introuvable. Vérifiez l'orthographe et le format.")
            elif dept is None:
                st.error("❌ Impossible de déterminer le département. Veuillez préciser le code postal.")
            elif dept not in DEPARTEMENTS_AUTORISES:
                st.error(f"❌ Le département {dept} n'est pas pris en charge. Seuls les départements d'Île-de-France sont acceptés : {', '.join(map(str, DEPARTEMENTS_AUTORISES))}")
            else:
                st.markdown(f"""
                <div class="success-message">
                    ✓ Localisation trouvée : {NOMS_DEPARTEMENTS.get(dept, dept)} ({dept}) · Coordonnées : {lat:.4f}, {lon:.4f}
                </div>
                """, unsafe_allow_html=True)

                zone_price, zone_used = zone_price_from_latlon(lat, lon)

                data = {
                    "anneemut": int(annee),
                    "mois": int(mois),
                    "vefa": int(vefa),
                    "nblot": int(nblot),
                    "nbpar": int(nbpar),
                    "sterr": 0,
                    "nblocdep": int(nblocdep),
                    "nbapt": int(nbapt),
                    "sbatapt": float(sbatapt),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "coddep": int(dept),
                    "prix_m2_median_zone": float(zone_price)
                }

                with st.spinner("🔄 Calcul en cours..."):
                    predicted_value = predict_value(data)

                prix_m2 = predicted_value / sbatapt
                st.markdown(f"""
                <div class="result-container">
                    <div class="result-label">Valeur estimée</div>
                    <div class="result-value">{predicted_value:,.0f} €</div>
                    <div class="result-detail">{prix_m2:,.0f} € par m²</div>
                </div>
                """, unsafe_allow_html=True)

                mois_labels_full = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
                                    "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]
                type_labels = {1: "T1", 2: "T2", 3: "T3", 4: "T4", 5: "T5+"}
                zone_txt = zone_used if zone_used else "zone plus proche (fallback)"

                st.markdown(f"""
                <div class="summary-card">
                    <p><strong>📊 Résumé de l'estimation</strong></p>
                    <p>• Type {type_labels[nbapt]} · {sbatapt:.0f} m² au total</p>
                    <p>• Situé dans le {NOMS_DEPARTEMENTS.get(dept, dept)} ({dept})</p>
                    <p>• Transaction prévue en {mois_labels_full[mois-1]} {annee}</p>
                    <p>• Référence de marché (H3 r{H3_RES}) : {zone_price:,.0f} €/m² · {zone_txt}</p>
                </div>
                """, unsafe_allow_html=True)

# ---------------------------
# Footer
# ---------------------------
st.markdown("""
<div class="footer">
    <p>🔐 Estimation basée sur un modèle d'apprentissage automatique · Île-de-France uniquement</p>
</div>
""", unsafe_allow_html=True)
