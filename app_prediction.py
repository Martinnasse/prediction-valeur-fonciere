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

st.set_page_config(
    page_title="Estimation Immobilière",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# === STYLE GLOBAL AVEC BACKGROUND ===
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }

    /* --- BACKGROUND GLOBAL --- */
    .main {
        background: linear-gradient(135deg, rgba(102,126,234,0.95) 0%, rgba(118,75,162,0.95) 100%), 
                    url('https://www.toptal.com/designers/subtlepatterns/uploads/geometry2.png');
        background-size: cover;
        background-attachment: fixed;
        background-position: center;
        padding: 0;
        min-height: 100vh;
    }

    .block-container {
        padding: 1.5rem 1rem !important;
        max-width: 1400px !important;
        margin: 0 auto;
    }

    /* --- HEADER --- */
    .main-header {
        text-align: center;
        padding: 2rem 0;
        margin-bottom: 1.5rem;
    }

    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        color: white;
        margin: 0;
        text-shadow: 0 4px 12px rgba(0,0,0,0.3);
        letter-spacing: -0.02em;
    }

    .main-subtitle {
        font-size: 1.2rem;
        color: #f9fafb;
        margin-top: 0.8rem;
        font-weight: 400;
    }

    /* --- FORMULAIRE --- */
    .form-container {
        background: white;
        border-radius: 20px;
        padding: 2.5rem;
        box-shadow: 0 20px 60px rgba(0,0,0,0.15);
        margin-bottom: 2rem;
        opacity: 0.97;
    }

    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 1.2rem;
        padding-bottom: 0.8rem;
        border-bottom: 2px solid #f3f4f6;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .form-section {
        margin-bottom: 2rem;
        padding: 1.5rem;
        background: #f8fafc;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }

    /* --- CHAMPS --- */
    .stNumberInput > div > div > input,
    .stSelectbox > div > div > select,
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e5e7eb;
        background: white !important;
        padding: 0.8rem 1rem;
        font-size: 0.95rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }

    .stNumberInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus,
    .stTextInput > div > div > input:focus {
        border-color: #3b82f6;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1);
    }

    /* --- BOUTON --- */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #3b82f6, #1d4ed8);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 1.2rem 2rem;
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(59, 130, 246, 0.5);
    }

    /* --- RESULTATS --- */
    .result-container {
        background: linear-gradient(135deg, #10b981, #059669);
        border-radius: 16px;
        padding: 2.5rem;
        text-align: center;
        margin-top: 1.5rem;
        box-shadow: 0 15px 40px rgba(16, 185, 129, 0.3);
        color: white;
    }

    .result-label {
        font-size: 1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 1rem;
        opacity: 0.9;
    }

    .result-value {
        font-size: 3.2rem;
        font-weight: 800;
        margin: 1rem 0;
        text-shadow: 0 2px 10px rgba(0,0,0,0.2);
    }

    .result-detail {
        font-size: 1.1rem;
        font-weight: 600;
        opacity: 0.95;
    }

    .info-box {
        background: #dbeafe;
        border: 1px solid #93c5fd;
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1rem 0;
        color: #1e40af;
        font-weight: 500;
    }

    label {
        font-weight: 600 !important;
        color: #374151 !important;
        font-size: 0.9rem !important;
        margin-bottom: 0.4rem !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    @media (max-width: 768px) {
        .main-title {font-size: 2.2rem;}
        .form-container {padding: 1.5rem;}
        .result-value {font-size: 2.5rem;}
    }
</style>
""", unsafe_allow_html=True)

# === DONNÉES ET FONCTIONS ===
DEPARTEMENTS_AUTORISES = [75, 77, 78, 91, 92, 93, 94, 95]
NOMS_DEPARTEMENTS = {
    75: "Paris", 77: "Seine-et-Marne", 78: "Yvelines",
    91: "Essonne", 92: "Hauts-de-Seine", 93: "Seine-Saint-Denis",
    94: "Val-de-Marne", 95: "Val-d'Oise"
}
H3_RES = 8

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
        geolocator = Nominatim(user_agent="estimation_immobiliere_pro", timeout=10)
        location = geolocator.geocode(address + ", Île-de-France, France", addressdetails=True)
        if location:
            dept = extract_department_from_location(location)
            return location.latitude, location.longitude, dept, location.address
        return None, None, None, None
    except (GeocoderTimedOut, GeocoderServiceError):
        return None, None, None, None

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
    return float(ZONE_PRICE_MAP.get(best_zone, GLOBAL_MEDIAN_M2)), best_zone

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

# === INTERFACE UTILISATEUR ===
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🏡 Estimation Immobilière Pro</h1>
    <p class="main-subtitle">Estimation précise de votre bien immobilier en Île-de-France</p>
</div>
""", unsafe_allow_html=True)

with st.form("estimation_form"):
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown('<div class="section-header">📍 Localisation du bien</div>', unsafe_allow_html=True)
        adresse = st.text_input("Adresse complète", placeholder="Ex: 10 rue de Rivoli, 75001 Paris", help="Saisissez l'adresse complète avec code postal", key="adresse")
        
        st.markdown('<div class="section-header">📅 Date de transaction</div>', unsafe_allow_html=True)
        col1a, col1b = st.columns(2)
        with col1a:
            annee = st.number_input("Année", min_value=2000, max_value=2030, value=2024, step=1, key="annee")
        with col1b:
            mois_labels = ["Janvier","Février","Mars","Avril","Mai","Juin","Juillet","Août","Septembre","Octobre","Novembre","Décembre"]
            mois = st.selectbox("Mois", options=list(range(1,13)), format_func=lambda x: mois_labels[x-1], index=2, key="mois")
    
    with col2:
        st.markdown('<div class="section-header">🏢 Caractéristiques techniques</div>', unsafe_allow_html=True)
        col2a, col2b = st.columns(2)
        with col2a:
            type_apt_labels = {1:"T1",2:"T2",3:"T3",4:"T4",5:"T5+"}
            nbapt = st.selectbox("Type de logement", options=[1,2,3,4,5], format_func=lambda x:type_apt_labels[x], index=2, key="nbapt")
        with col2b:
            sbatapt = st.number_input("Surface (m²)", min_value=10.0, max_value=500.0, value=65.0, step=5.0, key="sbatapt")
        col2c, col2d, col2e = st.columns(3)
        with col2c:
            nblot = st.number_input("Nombre de lots", min_value=1, max_value=50, value=1, step=1, key="nblot")
        with col2d:
            nbpar = st.number_input("Parcelles", min_value=1, max_value=20, value=1, step=1, key="nbpar")
        with col2e:
            nblocdep = st.number_input("Locaux dépendants", min_value=0, max_value=10, value=1, step=1, key="nblocdep")
        vefa = st.selectbox("VEFA", options=[0,1], format_func=lambda x:"Oui" if x==1 else "Non", index=0, key="vefa")
    
    submitted = st.form_submit_button("🚀 Calculer l'estimation", use_container_width=True)

    if submitted:
        if not adresse or len(adresse.strip()) < 5:
            st.error("**Veuillez saisir une adresse valide.**")
        else:
            with st.spinner("Recherche de l'adresse..."):
                lat, lon, dept, full_address = geocode_address(adresse)
            if lat is None or lon is None:
                st.error("**Adresse introuvable.**")
            elif dept is None:
                st.error("**Impossible de déterminer le département.**")
            elif dept not in DEPARTEMENTS_AUTORISES:
                st.error(f"**Département {dept} hors zone couverte.**")
            else:
                st.markdown(f"""
                <div class="info-box">
                    ✅ Localisation validée : {NOMS_DEPARTEMENTS.get(dept, dept)} ({dept}) • Coordonnées : {lat:.4f}, {lon:.4f}
                </div>
                """, unsafe_allow_html=True)
                zone_price, zone_used = zone_price_from_latlon(lat, lon)
                data = {
                    "anneemut": int(annee), "mois": int(mois), "vefa": int(vefa),
                    "nblot": int(nblot), "nbpar": int(nbpar), "sterr": 0,
                    "nblocdep": int(nblocdep), "nbapt": int(nbapt),
                    "sbatapt": float(sbatapt), "latitude": float(lat),
                    "longitude": float(lon), "coddep": int(dept),
                    "prix_m2_median_zone": float(zone_price)
                }
                with st.spinner("Calcul de l'estimation..."):
                    predicted_value = predict_value(data)
                prix_m2 = predicted_value / sbatapt
                st.markdown(f"""
                <div class="result-container">
                    <div class="result-label">Valeur estimée du bien</div>
                    <div class="result-value">{predicted_value:,.0f} €</div>
                    <div class="result-detail">≈ {prix_m2:,.0f} € / m²</div>
                </div>
                """, unsafe_allow_html=True)
                diff_pct = ((prix_m2 / zone_price - 1) * 100) if zone_price > 0 else 0
                st.markdown(f"""
                **📊 Analyse :**
                - **Type de bien** : {type_apt_labels[nbapt]} ({sbatapt:.0f} m²)
                - **Localisation** : {NOMS_DEPARTEMENTS.get(dept, dept)} ({dept})
                - **Prix médian zone** : {zone_price:,.0f} €/m²
                - **Écart vs zone** : {diff_pct:+.1f}%
                - **Date** : {mois_labels[mois-1]} {annee}
                """)

st.markdown("""
<div style="text-align:center; color:white; padding:1.5rem; font-size:0.9rem;">
    <p><strong>Estimation Immobilière Pro</strong> • Propulsé par IA • Île-de-France</p>
</div>
""", unsafe_allow_html=True)
