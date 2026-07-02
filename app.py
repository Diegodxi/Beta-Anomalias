import os
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================================================
# CONFIGURACION GENERAL
# ============================================================
st.set_page_config(
    page_title="Predicción de Anomalías Meteorológicas",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
META_FILE = DATA_DIR / "estaciones_metadata.csv"

# Colores principales del diseño
AQUA = "#00A6A6"
AQUA_DARK = "#007777"
SOFT_BG = "#F7FBFB"
TEXT = "#17324D"

st.markdown(
    f"""
    <style>
        html, body, [class*="css"] {{
            font-family: 'Segoe UI', sans-serif;
            color: {TEXT};
            background-color: white;
        }}
        .stApp {{
            background-color: white;
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #ffffff 0%, #eefafa 100%);
            border-right: 1px solid #d9efef;
        }}
        .main-title {{
            background: linear-gradient(120deg, #ffffff 0%, #e9fbfb 100%);
            border: 1px solid #d9efef;
            border-radius: 22px;
            padding: 28px 32px;
            margin-bottom: 18px;
            box-shadow: 0 8px 22px rgba(0, 125, 125, 0.08);
        }}
        .main-title h1 {{
            color: {AQUA_DARK};
            margin: 0;
            font-size: 2.25rem;
        }}
        .main-title p {{
            font-size: 1.05rem;
            margin-top: 10px;
            color: #425466;
        }}
        .card {{
            background: #ffffff;
            border: 1px solid #d9efef;
            border-radius: 18px;
            padding: 18px 20px;
            box-shadow: 0 6px 18px rgba(0, 125, 125, 0.07);
            min-height: 112px;
        }}
        .card h3 {{
            margin: 0 0 6px 0;
            color: {AQUA_DARK};
            font-size: 1rem;
        }}
        .metric-number {{
            font-size: 2rem;
            font-weight: 800;
            color: {TEXT};
        }}
        .section-box {{
            background: {SOFT_BG};
            border: 1px solid #d9efef;
            border-radius: 18px;
            padding: 18px 22px;
            margin: 14px 0 22px 0;
        }}
        .small-muted {{
            font-size: 0.92rem;
            color: #627282;
        }}
        div[data-testid="stMetric"] {{
            background: #ffffff;
            border: 1px solid #d9efef;
            border-radius: 16px;
            padding: 15px;
            box-shadow: 0 5px 16px rgba(0, 125, 125, 0.06);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: #f1fbfb;
            border-radius: 12px;
            padding: 8px 14px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)



# ============================================================
# FIX DEFINITIVO DE TEMA CLARO + SIDEBAR PRO
# Este bloque corrige el problema visual cuando Streamlit toma
# el tema oscuro del navegador o del template original.
# ============================================================
st.markdown(
    """
    <style>
        :root {
            color-scheme: light !important;
        }
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background: #ffffff !important;
            color: #0f172a !important;
        }
        header[data-testid="stHeader"] {
            background: #ffffff !important;
            color: #0f172a !important;
            box-shadow: 0 1px 0 rgba(15, 23, 42, 0.06) !important;
        }
        header[data-testid="stHeader"] * {
            color: #0f172a !important;
        }
        [data-testid="stToolbar"], [data-testid="stToolbar"] * {
            color: #0f172a !important;
        }
        [data-testid="stDecoration"] {
            background: linear-gradient(90deg, #0ea5a5, #67e8f9, #0ea5a5) !important;
            height: 4px !important;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #f0fdfa 100%) !important;
            border-right: 1px solid #ccfbf1 !important;
            opacity: 1 !important;
        }
        section[data-testid="stSidebar"] > div {
            background: transparent !important;
            opacity: 1 !important;
        }
        section[data-testid="stSidebar"] * {
            color: #0f172a !important;
            opacity: 1 !important;
            text-shadow: none !important;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] .stMarkdown strong {
            color: #0f766e !important;
        }
        div[role="radiogroup"] label {
            background: #ffffff !important;
            border: 1px solid #d9efef !important;
            border-radius: 13px !important;
            padding: 8px 10px !important;
            margin-bottom: 7px !important;
            box-shadow: 0 3px 10px rgba(15, 118, 110, 0.05) !important;
        }
        div[role="radiogroup"] label:hover {
            border-color: #14b8a6 !important;
            background: #ecfeff !important;
        }
        .block-container {
            max-width: 1280px !important;
            padding-top: 2.1rem !important;
            padding-bottom: 3rem !important;
        }
        h1, h2, h3, h4 {
            color: #0f766e !important;
        }
        p, label, span, li, div {
            color: #0f172a;
        }
        [data-testid="stMetricValue"] {
            color: #0f172a !important;
        }
        [data-testid="stMetricLabel"] {
            color: #0f766e !important;
        }
        .stDataFrame, .stTable {
            background: #ffffff !important;
        }
        button[kind="primary"], .stButton button {
            border-radius: 12px !important;
            border: 1px solid #14b8a6 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# CARGA, LIMPIEZA Y TRANSFORMACION
# ============================================================
@st.cache_data(show_spinner=False)
def load_metadata() -> pd.DataFrame:
    meta = pd.read_csv(META_FILE)
    return meta


@st.cache_data(show_spinner="Cargando datos meteorológicos...")
def load_raw_data() -> pd.DataFrame:
    meta = load_metadata()
    frames = []

    for _, row in meta.iterrows():
        file_path = DATA_DIR / row["archivo"]
        if not file_path.exists():
            continue

        df_file = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            names=["anio", "mes", "dia", "precipitacion", "tmax", "tmin"],
            engine="python",
        )
        for col in ["anio", "mes", "dia"]:
            df_file[col] = pd.to_numeric(df_file[col], errors="coerce")
        for col in ["precipitacion", "tmax", "tmin"]:
            df_file[col] = pd.to_numeric(df_file[col], errors="coerce")

        df_file["codigo"] = row["codigo"]
        df_file["estacion"] = row["estacion"]
        df_file["departamento"] = row["departamento"]
        df_file["lat"] = row["lat"]
        df_file["lon"] = row["lon"]
        df_file["altitud_msnm"] = row["altitud_msnm"]
        frames.append(df_file)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["fecha"] = pd.to_datetime(
        dict(year=df["anio"], month=df["mes"], day=df["dia"]),
        errors="coerce",
    )
    df = df.dropna(subset=["fecha"]).sort_values(["codigo", "fecha"]).reset_index(drop=True)
    return df


@st.cache_data(show_spinner="Limpiando datos y calculando anomalías...")
def clean_and_engineer(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df_raw.copy()

    # SENAMHI usa -99.9 para representar datos faltantes.
    # Además, una precipitación negativa no es físicamente válida.
    missing_before = []
    for col in ["precipitacion", "tmax", "tmin"]:
        missing_before.append(
            {
                "variable": col,
                "faltantes_originales": int(((df[col] == -99.9) | (df[col].isna())).sum()),
            }
        )
        df.loc[df[col] == -99.9, col] = np.nan
    df.loc[df["precipitacion"] < 0, "precipitacion"] = np.nan

    # Control básico de valores extremos imposibles.
    df.loc[(df["tmax"] < -20) | (df["tmax"] > 55), "tmax"] = np.nan
    df.loc[(df["tmin"] < -30) | (df["tmin"] > 45), "tmin"] = np.nan

    # Imputación para que el modelo pueda entrenar: mediana por estación y mes.
    for col in ["precipitacion", "tmax", "tmin"]:
        station_month_median = df.groupby(["codigo", "mes"])[col].transform("median")
        station_median = df.groupby("codigo")[col].transform("median")
        global_median = df[col].median()
        df[col] = df[col].fillna(station_month_median).fillna(station_median).fillna(global_median)

    # Variables temporales.
    df["anio"] = df["fecha"].dt.year
    df["mes"] = df["fecha"].dt.month
    df["dia_anio"] = df["fecha"].dt.dayofyear
    df["semana"] = df["fecha"].dt.isocalendar().week.astype(int)
    df["trimestre"] = df["fecha"].dt.quarter
    df["tmedia"] = (df["tmax"] + df["tmin"]) / 2
    df["amplitud_termica"] = df["tmax"] - df["tmin"]

    # Climatología por estación y mes.
    clim = df.groupby(["codigo", "mes"]).agg(
        clim_tmax=("tmax", "mean"),
        clim_tmin=("tmin", "mean"),
        clim_precipitacion=("precipitacion", "mean"),
        p95_tmax=("tmax", lambda s: np.percentile(s, 95)),
        p90_precipitacion=("precipitacion", lambda s: np.percentile(s, 90)),
        p95_precipitacion=("precipitacion", lambda s: np.percentile(s, 95)),
    ).reset_index()
    df = df.merge(clim, on=["codigo", "mes"], how="left")

    # Anomalías respecto al comportamiento normal de cada estación en cada mes.
    df["anomalia_tmax"] = df["tmax"] - df["clim_tmax"]
    df["anomalia_tmin"] = df["tmin"] - df["clim_tmin"]
    df["anomalia_precipitacion"] = df["precipitacion"] - df["clim_precipitacion"]

    # Eventos de interés para el proyecto.
    df["evento_temp_alta"] = (df["tmax"] >= df["p95_tmax"]).astype(int)
    # Para lluvia intensa se usa un umbral mixto: percentil 95 mensual o 10 mm como mínimo.
    df["umbral_lluvia_intensa"] = np.maximum(df["p95_precipitacion"], 10)
    df["evento_lluvia_intensa"] = (df["precipitacion"] >= df["umbral_lluvia_intensa"]).astype(int)

    # Features con rezagos: sirven para simular una predicción con información previa.
    df = df.sort_values(["codigo", "fecha"]).reset_index(drop=True)
    for col in ["tmax", "tmin", "tmedia", "precipitacion", "amplitud_termica"]:
        df[f"{col}_lag1"] = df.groupby("codigo")[col].shift(1)
        df[f"{col}_lag2"] = df.groupby("codigo")[col].shift(2)
        df[f"{col}_roll3"] = df.groupby("codigo")[col].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        df[f"{col}_roll7"] = df.groupby("codigo")[col].transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())

    model_cols = [c for c in df.columns if c.endswith(("lag1", "lag2", "roll3", "roll7"))]
    for col in model_cols:
        df[col] = df[col].fillna(df.groupby("codigo")[col].transform("median")).fillna(df[col].median())

    missing_summary = pd.DataFrame(missing_before)
    missing_summary["faltantes_finales"] = [int(df[v].isna().sum()) for v in missing_summary["variable"]]
    return df, missing_summary


@st.cache_data(show_spinner="Preparando tabla para el modelo...")
def make_model_table(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    features = [
        "codigo", "estacion", "departamento", "lat", "lon", "altitud_msnm",
        "anio", "mes", "dia_anio", "semana", "trimestre",
        "tmax", "tmin", "tmedia", "precipitacion", "amplitud_termica",
        "anomalia_tmax", "anomalia_tmin", "anomalia_precipitacion",
        "tmax_lag1", "tmax_lag2", "tmax_roll3", "tmax_roll7",
        "tmin_lag1", "tmin_lag2", "tmin_roll3", "tmin_roll7",
        "tmedia_lag1", "tmedia_lag2", "tmedia_roll3", "tmedia_roll7",
        "precipitacion_lag1", "precipitacion_lag2", "precipitacion_roll3", "precipitacion_roll7",
        "amplitud_termica_lag1", "amplitud_termica_lag2", "amplitud_termica_roll3", "amplitud_termica_roll7",
        target_col, "fecha",
    ]
    data = df[features].dropna().sort_values("fecha").reset_index(drop=True)
    return data


@st.cache_resource(show_spinner="Entrenando modelo predictivo...")
def train_model(data: pd.DataFrame, target_col: str):
    if data[target_col].nunique() < 2:
        return None, None, None, None, None

    X = data.drop(columns=[target_col, "fecha"])
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    categorical_cols = ["codigo", "estacion", "departamento"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=220,
        max_depth=12,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return pipe, metrics, cm, X_test, y_test


def make_latest_features(df: pd.DataFrame) -> pd.DataFrame:
    """Toma el último registro disponible por estación para simular una predicción con datos recientes."""
    feature_cols = [
        "codigo", "estacion", "departamento", "lat", "lon", "altitud_msnm",
        "anio", "mes", "dia_anio", "semana", "trimestre",
        "tmax", "tmin", "tmedia", "precipitacion", "amplitud_termica",
        "anomalia_tmax", "anomalia_tmin", "anomalia_precipitacion",
        "tmax_lag1", "tmax_lag2", "tmax_roll3", "tmax_roll7",
        "tmin_lag1", "tmin_lag2", "tmin_roll3", "tmin_roll7",
        "tmedia_lag1", "tmedia_lag2", "tmedia_roll3", "tmedia_roll7",
        "precipitacion_lag1", "precipitacion_lag2", "precipitacion_roll3", "precipitacion_roll7",
        "amplitud_termica_lag1", "amplitud_termica_lag2", "amplitud_termica_roll3", "amplitud_termica_roll7",
        "fecha",
    ]
    latest = df.sort_values("fecha").groupby("codigo").tail(1).copy()
    latest = latest[feature_cols].rename(columns={"fecha": "fecha_registro"})
    return latest.reset_index(drop=True)


def probability_table(pipe, features: pd.DataFrame) -> pd.DataFrame:
    X = features.drop(columns=["fecha_registro"])
    if hasattr(pipe.named_steps["model"], "predict_proba"):
        proba = pipe.predict_proba(X)
        classes = list(pipe.named_steps["model"].classes_)
        if 1 in classes:
            prob_event = proba[:, classes.index(1)]
        else:
            prob_event = np.zeros(len(features))
    else:
        prob_event = pipe.predict(X)

    out = features[["fecha_registro", "estacion", "departamento", "lat", "lon"]].copy()
    out["probabilidad_evento"] = prob_event
    out["riesgo"] = pd.cut(
        out["probabilidad_evento"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Bajo", "Medio", "Alto"],
    )
    return out.sort_values("probabilidad_evento", ascending=False)


# ============================================================
# COMPONENTES VISUALES
# ============================================================
def header():
    st.markdown(
        """
        <div class="main-title">
            <h1>Predicción de Anomalías Meteorológicas</h1>
            <p>Dashboard interactivo para consultar datos SENAMHI, visualizar anomalías y simular predicciones por estación.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(title, value, caption=""):
    st.markdown(
        f"""
        <div class="card">
            <h3>{title}</h3>
            <div class="metric-number">{value}</div>
            <div class="small-muted">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def peru_geo_map(df_map: pd.DataFrame, color_col: str, size_col: str, title: str, hover_cols: list[str]):
    if df_map.empty:
        st.warning("No hay datos para mostrar con los filtros seleccionados.")
        return

    fig = px.scatter_geo(
        df_map,
        lat="lat",
        lon="lon",
        size=size_col,
        color=color_col,
        hover_name="estacion",
        hover_data=hover_cols,
        color_continuous_scale="Turbo",
        size_max=38,
        projection="natural earth",
        title=title,
    )
    fig.update_geos(
        visible=True,
        showcountries=True,
        countrycolor="#98A2B3",
        showcoastlines=True,
        coastlinecolor="#98A2B3",
        showland=True,
        landcolor="#F5FBFB",
        showocean=True,
        oceancolor="#E9F6FA",
        lataxis_range=[-19, 1],
        lonaxis_range=[-83, -68],
        resolution=50,
    )
    fig.update_layout(
        height=620,
        margin=dict(l=0, r=0, t=50, b=0),
        paper_bgcolor="white",
        plot_bgcolor="white",
        title_font=dict(size=18, color=AQUA_DARK),
        coloraxis_colorbar=dict(title=color_col.replace("_", " ").title()),
    )
    st.plotly_chart(fig, use_container_width=True)


def line_chart(df, x, y, color, title, labels):
    fig = px.line(df, x=x, y=y, color=color, markers=True, title=title, labels=labels)
    fig.update_layout(height=440, paper_bgcolor="white", plot_bgcolor="white", title_font_color=AQUA_DARK)
    st.plotly_chart(fig, use_container_width=True)


def bar_chart(df, x, y, color, title, labels, orientation="v"):
    fig = px.bar(df, x=x, y=y, color=color, text=x if orientation == "h" else y, title=title, labels=labels, orientation=orientation)
    fig.update_layout(height=440, paper_bgcolor="white", plot_bgcolor="white", title_font_color=AQUA_DARK)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# APP
# ============================================================
header()

raw_df = load_raw_data()
if raw_df.empty:
    st.error("No se encontraron archivos TXT en la carpeta data.")
    st.stop()

df, missing_summary = clean_and_engineer(raw_df)

st.sidebar.markdown("## 🌦️ Proyecto Perú")
st.sidebar.title("Apartados")
page = st.sidebar.radio(
    "Selecciona una página",
    [
        "1. Inicio",
        "2. Limpieza y exploración",
        "3. Mapa de anomalías",
        "4. Modelo predictivo",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Tema:** Anomalías Meteorológicas")
st.sidebar.markdown("**Datos:** SENAMHI")
st.sidebar.markdown("**Modo:** Dashboard interactivo")

if page == "1. Inicio":
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Registros históricos", f"{len(df):,}", "Datos diarios consolidados")
    with c2:
        card("Estaciones", df["estacion"].nunique(), "Puntos meteorológicos")
    with c3:
        card("Rango de años", f"{df['anio'].min()} - {df['anio'].max()}", "Periodo analizado")
    with c4:
        card("Eventos detectados", f"{int(df['evento_temp_alta'].sum() + df['evento_lluvia_intensa'].sum()):,}", "Temperatura alta + lluvia intensa")

    st.markdown("### Resumen por estación")
    resumen_est = df.groupby(["estacion", "departamento"]).agg(
        inicio=("anio", "min"),
        fin=("anio", "max"),
        registros=("fecha", "count"),
        tmax_prom=("tmax", "mean"),
        tmin_prom=("tmin", "mean"),
        precip_prom=("precipitacion", "mean"),
        eventos_temp=("evento_temp_alta", "sum"),
        eventos_lluvia=("evento_lluvia_intensa", "sum"),
    ).reset_index()
    for col in ["tmax_prom", "tmin_prom", "precip_prom"]:
        resumen_est[col] = resumen_est[col].round(2)
    st.dataframe(resumen_est, use_container_width=True, hide_index=True)

    st.markdown("### Vista rápida")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        estacion_home = st.selectbox("Estación", sorted(df["estacion"].unique()), key="home_station")
        variable_home = st.selectbox("Variable", ["tmax", "tmin", "precipitacion", "anomalia_tmax"], key="home_variable")
        year_min, year_max = int(df["anio"].min()), int(df["anio"].max())
        years_home = st.slider("Años", year_min, year_max, (max(year_min, year_max - 10), year_max), key="home_years")
    with col_b:
        dhome = df[(df["estacion"] == estacion_home) & (df["anio"].between(years_home[0], years_home[1]))]
        annual_home = dhome.groupby("anio")[variable_home].mean().reset_index()
        if not annual_home.empty:
            fig = px.line(annual_home, x="anio", y=variable_home, markers=True, title=f"{variable_home} anual - {estacion_home}")
            fig.update_layout(height=430, paper_bgcolor="white", plot_bgcolor="white", title_font_color=AQUA_DARK)
            st.plotly_chart(fig, use_container_width=True)

elif page == "2. Limpieza y exploración":
    st.markdown("## Limpieza y exploración")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("### Control de calidad")
        st.dataframe(missing_summary, use_container_width=True, hide_index=True)
    with c2:
        st.markdown("### Dataset limpio")
        st.dataframe(
            df[["fecha", "estacion", "departamento", "precipitacion", "tmax", "tmin", "anomalia_tmax", "evento_temp_alta", "evento_lluvia_intensa"]].head(30),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Filtros")
    col1, col2, col3 = st.columns(3)
    with col1:
        estaciones = st.multiselect("Estaciones", sorted(df["estacion"].unique()), default=sorted(df["estacion"].unique())[:3])
    with col2:
        year_min, year_max = int(df["anio"].min()), int(df["anio"].max())
        years = st.slider("Rango de años", year_min, year_max, (max(year_min, 1964), year_max))
    with col3:
        variable = st.selectbox("Variable principal", ["tmax", "tmin", "precipitacion", "anomalia_tmax", "anomalia_precipitacion"])

    filtered = df[(df["estacion"].isin(estaciones)) & (df["anio"].between(years[0], years[1]))]
    annual = filtered.groupby(["anio", "estacion"])[variable].mean().reset_index()
    if not annual.empty:
        line_chart(
            annual,
            x="anio",
            y=variable,
            color="estacion",
            title=f"Evolución anual de {variable}",
            labels={"anio": "Año", variable: variable.replace("_", " ").title(), "estacion": "Estación"},
        )

    c1, c2 = st.columns(2)
    with c1:
        event_counts = filtered.groupby("estacion").agg(
            temperatura_alta=("evento_temp_alta", "sum"),
            lluvia_intensa=("evento_lluvia_intensa", "sum"),
        ).reset_index()
        event_counts_long = event_counts.melt(id_vars="estacion", var_name="evento", value_name="cantidad")
        fig = px.bar(event_counts_long, x="estacion", y="cantidad", color="evento", barmode="group", title="Eventos detectados por estación")
        fig.update_layout(height=430, paper_bgcolor="white", plot_bgcolor="white", title_font_color=AQUA_DARK)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        monthly = filtered.groupby("mes").agg(
            tmax_prom=("tmax", "mean"),
            precip_prom=("precipitacion", "mean"),
            temp_eventos=("evento_temp_alta", "sum"),
            lluvia_eventos=("evento_lluvia_intensa", "sum"),
        ).reset_index()
        fig = px.line(monthly, x="mes", y=["tmax_prom", "precip_prom"], markers=True, title="Promedio mensual")
        fig.update_layout(height=430, paper_bgcolor="white", plot_bgcolor="white", title_font_color=AQUA_DARK)
        st.plotly_chart(fig, use_container_width=True)

elif page == "3. Mapa de anomalías":
    st.markdown("## Mapa del Perú")

    col1, col2, col3 = st.columns(3)
    with col1:
        map_event = st.selectbox("Evento", ["Temperatura máxima atípica", "Precipitación intensa"])
    with col2:
        year_min, year_max = int(df["anio"].min()), int(df["anio"].max())
        years_map = st.slider("Años", year_min, year_max, (year_min, year_max), key="years_map")
    with col3:
        min_events = st.slider("Mínimo de eventos", 0, 500, 0, 10)

    dmap = df[df["anio"].between(years_map[0], years_map[1])].copy()
    if map_event == "Temperatura máxima atípica":
        dmap = dmap[dmap["evento_temp_alta"] == 1]
        map_agg = dmap.groupby(["estacion", "departamento", "lat", "lon"]).agg(
            cantidad_eventos=("evento_temp_alta", "sum"),
            tmax_promedio=("tmax", "mean"),
            tmax_maxima=("tmax", "max"),
            anomalia_promedio=("anomalia_tmax", "mean"),
        ).reset_index()
        map_agg = map_agg[map_agg["cantidad_eventos"] >= min_events]
        peru_geo_map(
            map_agg,
            color_col="tmax_promedio",
            size_col="cantidad_eventos",
            title="Temperatura máxima atípica por estación",
            hover_cols=["departamento", "cantidad_eventos", "tmax_promedio", "tmax_maxima", "anomalia_promedio"],
        )
    else:
        dmap = dmap[dmap["evento_lluvia_intensa"] == 1]
        map_agg = dmap.groupby(["estacion", "departamento", "lat", "lon"]).agg(
            cantidad_eventos=("evento_lluvia_intensa", "sum"),
            precipitacion_promedio=("precipitacion", "mean"),
            precipitacion_maxima=("precipitacion", "max"),
            anomalia_promedio=("anomalia_precipitacion", "mean"),
        ).reset_index()
        map_agg = map_agg[map_agg["cantidad_eventos"] >= min_events]
        peru_geo_map(
            map_agg,
            color_col="precipitacion_promedio",
            size_col="cantidad_eventos",
            title="Precipitación intensa por estación",
            hover_cols=["departamento", "cantidad_eventos", "precipitacion_promedio", "precipitacion_maxima", "anomalia_promedio"],
        )

    st.markdown("### Ranking")
    if not map_agg.empty:
        st.dataframe(map_agg.sort_values("cantidad_eventos", ascending=False), use_container_width=True, hide_index=True)

elif page == "4. Modelo predictivo":
    st.markdown("## Modelo predictivo")

    col_objetivo, col_modo = st.columns([1, 1])
    with col_objetivo:
        target_label = st.selectbox(
            "¿Qué quieres predecir?",
            [
                "Temperatura máxima atípicamente alta",
                "Precipitación intensa",
            ],
        )
    with col_modo:
        prediction_mode = st.selectbox(
            "Modo de predicción",
            [
                "Predicción personalizada",
                "Último registro por estación",
            ],
        )

    target_col = "evento_temp_alta" if target_label.startswith("Temperatura") else "evento_lluvia_intensa"
    model_data = make_model_table(df, target_col)
    pipe, metrics, cm, X_test, y_test = train_model(model_data, target_col)

    if pipe is None:
        st.error("No se pudo entrenar el modelo con el evento seleccionado.")
    else:
        latest_features = make_latest_features(df)

        if prediction_mode == "Predicción personalizada":
            st.markdown("### Panel de simulación")

            p1, p2, p3, p4 = st.columns(4)
            with p1:
                estacion_sel = st.selectbox("Estación", sorted(df["estacion"].unique()))
            latest_station = latest_features[latest_features["estacion"] == estacion_sel].tail(1).copy()
            if latest_station.empty:
                st.warning("No hay datos suficientes para esa estación.")
            else:
                last_row = latest_station.iloc[0]
                default_date = (pd.to_datetime(last_row["fecha_registro"]) + timedelta(days=1)).date()
                with p2:
                    fecha_pred = st.date_input("Fecha", value=default_date)
                with p3:
                    tmax_input = st.number_input(
                        "Temperatura máxima (°C)",
                        min_value=-10.0,
                        max_value=55.0,
                        value=float(round(last_row["tmax"], 1)),
                        step=0.1,
                    )
                with p4:
                    tmin_input = st.number_input(
                        "Temperatura mínima (°C)",
                        min_value=-20.0,
                        max_value=45.0,
                        value=float(round(last_row["tmin"], 1)),
                        step=0.1,
                    )

                p5, p6 = st.columns([1, 3])
                with p5:
                    precip_input = st.number_input(
                        "Precipitación diaria (mm)",
                        min_value=0.0,
                        max_value=500.0,
                        value=float(round(last_row["precipitacion"], 1)),
                        step=0.1,
                    )

                custom = latest_station.copy()
                fecha_ts = pd.to_datetime(fecha_pred)
                custom.loc[:, "fecha_registro"] = fecha_ts
                custom.loc[:, "anio"] = fecha_ts.year
                custom.loc[:, "mes"] = fecha_ts.month
                custom.loc[:, "dia_anio"] = fecha_ts.dayofyear
                custom.loc[:, "semana"] = int(fecha_ts.isocalendar().week)
                custom.loc[:, "trimestre"] = int(fecha_ts.quarter)
                custom.loc[:, "tmax"] = tmax_input
                custom.loc[:, "tmin"] = tmin_input
                custom.loc[:, "precipitacion"] = precip_input
                custom.loc[:, "tmedia"] = (tmax_input + tmin_input) / 2
                custom.loc[:, "amplitud_termica"] = tmax_input - tmin_input

                codigo_sel = custom.iloc[0]["codigo"]
                clim_row = df[(df["codigo"] == codigo_sel) & (df["mes"] == fecha_ts.month)].head(1)
                if not clim_row.empty:
                    custom.loc[:, "anomalia_tmax"] = tmax_input - float(clim_row.iloc[0]["clim_tmax"])
                    custom.loc[:, "anomalia_tmin"] = tmin_input - float(clim_row.iloc[0]["clim_tmin"])
                    custom.loc[:, "anomalia_precipitacion"] = precip_input - float(clim_row.iloc[0]["clim_precipitacion"])

                X_custom = custom.drop(columns=["fecha_registro"])
                proba = pipe.predict_proba(X_custom)
                classes = list(pipe.named_steps["model"].classes_)
                prob_event = float(proba[:, classes.index(1)][0]) if 1 in classes else 0.0

                if prob_event < 0.35:
                    riesgo = "Bajo"
                elif prob_event < 0.65:
                    riesgo = "Medio"
                else:
                    riesgo = "Alto"

                r1, r2, r3 = st.columns(3)
                with r1:
                    st.metric("Evento", target_label)
                with r2:
                    st.metric("Probabilidad", f"{prob_event * 100:.2f}%")
                with r3:
                    st.metric("Riesgo", riesgo)

                st.progress(prob_event)

                st.markdown("### Datos ingresados")
                resumen_pred = pd.DataFrame({
                    "Campo": [
                        "Estación", "Departamento", "Fecha", "Temperatura máxima", "Temperatura mínima",
                        "Precipitación", "Temperatura media", "Amplitud térmica", "Anomalía Tmax", "Anomalía precipitación"
                    ],
                    "Valor": [
                        estacion_sel,
                        custom.iloc[0]["departamento"],
                        str(fecha_ts.date()),
                        f"{tmax_input:.1f} °C",
                        f"{tmin_input:.1f} °C",
                        f"{precip_input:.1f} mm",
                        f"{custom.iloc[0]['tmedia']:.1f} °C",
                        f"{custom.iloc[0]['amplitud_termica']:.1f} °C",
                        f"{custom.iloc[0]['anomalia_tmax']:.2f} °C",
                        f"{custom.iloc[0]['anomalia_precipitacion']:.2f} mm",
                    ],
                })
                st.dataframe(resumen_pred, use_container_width=True, hide_index=True)

                st.markdown("### Mapa de predicción")
                custom_map = pd.DataFrame({
                    "fecha_registro": [fecha_ts],
                    "estacion": [estacion_sel],
                    "departamento": [custom.iloc[0]["departamento"]],
                    "lat": [float(custom.iloc[0]["lat"])],
                    "lon": [float(custom.iloc[0]["lon"])],
                    "probabilidad_%": [round(prob_event * 100, 2)],
                    "riesgo": [riesgo],
                    "evento": [target_label],
                    "tmax": [round(tmax_input, 1)],
                    "tmin": [round(tmin_input, 1)],
                    "precipitacion": [round(precip_input, 1)],
                })
                custom_map["tamano"] = np.maximum(custom_map["probabilidad_%"], 8)
                peru_geo_map(
                    custom_map,
                    color_col="probabilidad_%",
                    size_col="tamano",
                    title=f"Predicción: {target_label}",
                    hover_cols=["departamento", "fecha_registro", "evento", "probabilidad_%", "riesgo", "tmax", "tmin", "precipitacion"],
                )

        else:
            st.markdown("### Predicción por estación")
            pred_table = probability_table(pipe, latest_features)
            pred_display = pred_table.assign(probabilidad_evento=lambda x: (x["probabilidad_evento"] * 100).round(2))
            st.dataframe(pred_display, use_container_width=True, hide_index=True)

            st.markdown("### Mapa de riesgo")
            map_pred = pred_table.copy()
            map_pred["probabilidad_%"] = (map_pred["probabilidad_evento"] * 100).round(2)
            map_pred["tamano"] = np.maximum(map_pred["probabilidad_%"], 5)
            peru_geo_map(
                map_pred,
                color_col="probabilidad_%",
                size_col="tamano",
                title=f"Probabilidad estimada: {target_label}",
                hover_cols=["departamento", "fecha_registro", "probabilidad_%", "riesgo"],
            )
