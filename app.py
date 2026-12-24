import glob
import inspect
import io
import os
import re
import gc
import tempfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

_ui_fragment = getattr(st, "fragment", getattr(st, "experimental_fragment", lambda f: f))
dias_es = {0: "Lun", 1: "Mar", 2: "Mié", 3: "Jue", 4: "Vie", 5: "Sáb", 6: "Dom"}

# -----------------------------------------------------------------------------
# CACHÉ AUTOMÁTICO EN PARQUET (CON FALLBACK SEGURO SI NO ESTÁ PYARROW)
# -----------------------------------------------------------------------------
import hashlib

try:
    import pyarrow  # noqa: F401
    HAS_PARQUET = True
except ImportError:
    HAS_PARQUET = False


def _read_excel_cached_parquet(file_bytes: bytes, sheet_name=0, cache_tag: str = "xlsx") -> pd.DataFrame:
    """Lee un Excel y lo cachea en disco como .parquet (si pyarrow está disponible)
    para acelerar arranques posteriores y bajar el pico de memoria RAM."""
    if not HAS_PARQUET or not file_bytes:
        return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
    h = hashlib.md5(file_bytes[:65536] + str(len(file_bytes)).encode()).hexdigest()[:12]
    sh_tag = str(sheet_name).replace(" ", "_").replace("/", "_")[:24]
    p_path = os.path.join(tempfile.gettempdir(), f"camion_pq_{cache_tag}_{sh_tag}_{h}.parquet")
    if os.path.exists(p_path):
        try:
            return pd.read_parquet(p_path)
        except Exception:
            pass
    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
    try:
        df_pq = df.copy()
        for c in df_pq.columns:
            if df_pq[c].dtype == "object":
                df_pq[c] = df_pq[c].astype(str).replace({"nan": None, "NaT": None, "None": None})
        df_pq.to_parquet(p_path, index=False)
    except Exception:
        pass
    return df


try:
    import gdown
    HAS_GDOWN = True
except ImportError:
    HAS_GDOWN = False

# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# ESTILOS VISUALES PARA TABLAS (SOLAPA 3)
# -----------------------------------------------------------------------------
_STD_DESC_BY_TV = {
    "1 tienda": (45, 75),
    "2 tiendas": (30, 50),
    "3 tiendas": (25, 40),
    "Rutas +3 tiendas": (20, 35),
}


def _style_detalle_estadias(df_show: pd.DataFrame):
    def _color_total(val):
        try:
            num = int(str(val).replace(" min", "").strip())
            if num <= 60:
                return "background-color: #dcfce7; color: #166534; font-weight: 700;"
            elif num <= 120:
                return "background-color: #fef9c3; color: #854d0e; font-weight: 700;"
            else:
                return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
        except Exception:
            return ""

    def _color_muertos(val):
        try:
            num = int(str(val).replace(" min", "").strip())
            if num > 60:
                return "background-color: #ffedd5; color: #9a3412; font-weight: 600;"
            return "background-color: #f8fafc;"
        except Exception:
            return ""

    def _apply_desc_by_tv(row):
        styles = [""] * len(row)
        if "Descarga" not in row.index:
            return styles
        idx_d = row.index.get_loc("Descarga")
        try:
            num = int(str(row["Descarga"]).replace(" min", "").strip())
        except Exception:
            return styles
        tv = str(row["Viaje"]) if "Viaje" in row.index else "1 tienda"
        lo, hi = _STD_DESC_BY_TV.get(tv, (30, 50))
        if num <= lo:
            styles[idx_d] = "background-color: #dcfce7; color: #166534; font-weight: 600;"
        elif num <= hi:
            styles[idx_d] = "background-color: #fef9c3; color: #854d0e; font-weight: 600;"
        else:
            styles[idx_d] = "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        return styles

    styler = df_show.style
    pin_cols = [c for c in ["Fecha", "CD", "Tienda"] if c in df_show.columns]
    if pin_cols:
        styler = styler.set_properties(subset=pin_cols, **{"font-weight": "700", "background-color": "#f1f5f9", "color": "#0f172a"})
    if "Total" in df_show.columns:
        styler = styler.map(_color_total, subset=["Total"])
    etapa_cols = [c for c in ["Espera", "Post Desc."] if c in df_show.columns]
    if etapa_cols:
        styler = styler.map(_color_muertos, subset=etapa_cols)
    if "Descarga" in df_show.columns:
        styler = styler.apply(_apply_desc_by_tv, axis=1)
    return styler


def _style_tabla_maestra(df_show: pd.DataFrame, desc_std: tuple[int, int] = (30, 50)):
    def _color_med(val):
        try:
            num = float(val)
            if num <= 60:
                return "background-color: #dcfce7; color: #166534; font-weight: 700;"
            elif num <= 120:
                return "background-color: #fef9c3; color: #854d0e; font-weight: 700;"
            else:
                return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
        except Exception:
            return ""

    def _color_desc(val):
        try:
            if pd.isna(val):
                return ""
            num = float(val)
            lo, hi = desc_std
            if num <= lo:
                return "background-color: #dcfce7; color: #166534; font-weight: 600;"
            elif num <= hi:
                return "background-color: #fef9c3; color: #854d0e; font-weight: 600;"
            return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
        except Exception:
            return ""

    def _color_muerto(val):
        try:
            if pd.isna(val):
                return ""
            num = float(val)
            if num > 60:
                return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
            elif num > 30:
                return "background-color: #ffedd5; color: #9a3412; font-weight: 600;"
            return "background-color: #f8fafc;"
        except Exception:
            return ""

    fmt_int_cols = {
        c: "{:.0f}"
        for c in ["Visitas", "Tiendas", "Est. ≤60 min", "Est. >60 min", "Med.(min)", "P90(min)", "Espera(min)", "Desc.(min)", "Post(min)", "T.Muerto(min)"]
        if c in df_show.columns
    }
    styler = df_show.style.format(fmt_int_cols, na_rep="")
    pin_cols = [c for c in ["Tienda", "CD", "Localidad"] if c in df_show.columns]
    if "Tienda" in pin_cols:
        styler = styler.set_properties(subset=["Tienda"], **{"font-weight": "700", "background-color": "#f1f5f9", "color": "#0f172a"})
    elif "Localidad" in pin_cols:
        styler = styler.set_properties(subset=["Localidad"], **{"font-weight": "700", "background-color": "#f1f5f9", "color": "#0f172a"})
    if "CD" in df_show.columns:
        styler = styler.set_properties(subset=["CD"], **{"font-weight": "600", "background-color": "#f8fafc"})
    if "Med.(min)" in df_show.columns:
        styler = styler.map(_color_med, subset=["Med.(min)"])
    if "Desc.(min)" in df_show.columns:
        styler = styler.map(_color_desc, subset=["Desc.(min)"])
    if "T.Muerto(min)" in df_show.columns:
        styler = styler.map(_color_muerto, subset=["T.Muerto(min)"])
    return styler

# -----------------------------------------------------------------------------
# CONFIGURACION DE PAGINA
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Estadística de Camión | Retail WMS vs TMS",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #f8f9fb;
        border: 1px solid #e6e9ef;
        padding: 12px 16px;
        border-radius: 10px;
    }
    section[data-testid="stSidebar"] div.block-container {
        padding-top: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# CONEXION CON REPOSITORIO / GOOGLE DRIVE
# -----------------------------------------------------------------------------
def find_repo_excel_files():
    candidates = glob.glob("data/*.xlsx") + glob.glob("*.xlsx")
    amrepa_f = sorted([f for f in candidates if "amrepa" in os.path.basename(f).lower()], key=os.path.getmtime)
    unigis_f = sorted(
        [
            f
            for f in candidates
            if "seguimiento" in os.path.basename(f).lower()
            or "unigis" in os.path.basename(f).lower()
            or "supply" in os.path.basename(f).lower()
        ],
        key=os.path.getmtime,
    )
    nomina_f = sorted([f for f in candidates if "nomina" in os.path.basename(f).lower()], key=os.path.getmtime)
    nom_path = nomina_f[-1] if nomina_f else None
    zona_f = sorted(
        [f for f in candidates if "zona" in os.path.basename(f).lower() or "supervision" in os.path.basename(f).lower()],
        key=os.path.getmtime,
    )
    zona_path = zona_f[-1] if zona_f else None
    sial_f = sorted([f for f in candidates if "sial" in os.path.basename(f).lower()], key=os.path.getmtime)
    sial_path = sial_f[-1] if sial_f else None
    if amrepa_f and unigis_f:
        return amrepa_f[-1], unigis_f[-1], nom_path, zona_path, sial_path
    return None, None, nom_path, zona_path, sial_path


def _extract_folder_id(url: str) -> str:
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", url or "")
    return m.group(1) if m else ""


@st.cache_data(ttl=1800, show_spinner="Sincronizando reportes desde Google Drive...")
def fetch_from_drive_folder(folder_url: str):
    if not HAS_GDOWN:
        raise RuntimeError("La librería 'gdown' no está instalada en el entorno.")
    if not folder_url or "drive.google.com" not in folder_url:
        raise ValueError("Ingresá un enlace válido de carpeta compartida de Google Drive.")

    folder_id = _extract_folder_id(folder_url.strip())
    clean_url = (
        f"https://drive.google.com/drive/folders/{folder_id}"
        if folder_id
        else folder_url.strip()
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        sig = inspect.signature(gdown.download_folder)
        kwargs = {
            "url": clean_url,
            "output": tmpdir,
            "quiet": True,
        }
        if "use_cookies" in sig.parameters:
            kwargs["use_cookies"] = False

        gdown.download_folder(**kwargs)

        all_xlsx = glob.glob(os.path.join(tmpdir, "**", "*.xlsx"), recursive=True)
        amrepa_files = sorted(
            [f for f in all_xlsx if "amrepa" in os.path.basename(f).lower()]
        )
        unigis_files = sorted(
            [
                f
                for f in all_xlsx
                if "seguimiento" in os.path.basename(f).lower()
                or "unigis" in os.path.basename(f).lower()
                or "supply" in os.path.basename(f).lower()
            ]
        )

        if not amrepa_files or not unigis_files:
            found_names = [os.path.basename(f) for f in all_xlsx]
            raise FileNotFoundError(
                f"No se encontraron ambos archivos Excel en la carpeta de Drive. "
                f"Detectados: {found_names if found_names else 'ninguno'}."
            )

        nomina_files = sorted(
            [f for f in all_xlsx if "nomina" in os.path.basename(f).lower()]
        )
        n_bytes = None
        name_n = None
        if nomina_files:
            with open(nomina_files[-1], "rb") as fn:
                n_bytes = fn.read()
            name_n = os.path.basename(nomina_files[-1])

        with open(amrepa_files[-1], "rb") as fa:
            a_bytes = fa.read()
        with open(unigis_files[-1], "rb") as fu:
            u_bytes = fu.read()

        return (
            a_bytes,
            u_bytes,
            n_bytes,
            os.path.basename(amrepa_files[-1]),
            os.path.basename(unigis_files[-1]),
            name_n,
        )


# -----------------------------------------------------------------------------
# FUNCIONES DE LIMPIEZA Y PROCESAMIENTO DE DATOS (BACKEND)
# -----------------------------------------------------------------------------
def _clean_int_str(series: pd.Series) -> pd.Series:
    num = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=series.index, dtype="object")
    mask = num.notna()
    out.loc[mask] = num.loc[mask].astype("int64").astype(str)
    return out


def _to_float_safe(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def _build_nomina_lookup(nomina_bytes: bytes | None) -> pd.DataFrame:
    if nomina_bytes is None:
        return pd.DataFrame(columns=["Interno_Nom", "Tipo_Vehiculo_Nom", "Satelital_Nom", "Empresa_Nom"])
    try:
        df_n = _read_excel_cached_parquet(nomina_bytes, sheet_name=0, cache_tag="nomina")
    except Exception:
        return pd.DataFrame(columns=["Interno_Nom", "Tipo_Vehiculo_Nom", "Satelital_Nom", "Empresa_Nom"])

    if "Patente" not in df_n.columns:
        return pd.DataFrame(columns=["Interno_Nom", "Tipo_Vehiculo_Nom", "Satelital_Nom", "Empresa_Nom"])

    df_n = df_n.copy()
    df_n["Patente_Clean"] = (
        df_n["Patente"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(" ", "", regex=False)
    )
    df_n = df_n[~df_n["Patente_Clean"].isin(["", "0", "SINPATENTE", "NAN"])].copy()

    sit_rank = {
        "ACTIVO": 1,
        "ACTIVO EVENTUAL": 2,
        "REEMPLAZADO X BACKUP": 3,
        "TRACTOR": 4,
        "BACKUP INACTIVO": 5,
        "INACTIVO": 6,
        "BAJA": 7,
    }
    if "SITUACION" in df_n.columns:
        df_n["_rank"] = df_n["SITUACION"].astype(str).str.strip().str.upper().map(sit_rank).fillna(99)
    else:
        df_n["_rank"] = 50

    df_n = df_n.sort_values("_rank").drop_duplicates("Patente_Clean", keep="first").set_index("Patente_Clean")

    out = pd.DataFrame(index=df_n.index)
    out["Interno_Nom"] = (
        _clean_int_str(df_n["Interno"]).fillna(df_n["Interno"].fillna("").astype(str).str.strip())
        if "Interno" in df_n.columns
        else ""
    )
    out["Tipo_Vehiculo_Nom"] = (
        df_n["Tipo Camion"].fillna("").astype(str).str.strip().str.upper()
        if "Tipo Camion" in df_n.columns
        else ""
    )
    out["Satelital_Nom"] = (
        df_n["Satelital"].fillna("Sin dato").astype(str).str.strip()
        if "Satelital" in df_n.columns
        else "Sin dato"
    )
    out["Empresa_Nom"] = (
        df_n["Empresa"].fillna("Sin dato").astype(str).str.strip()
        if "Empresa" in df_n.columns
        else "Sin dato"
    )
    return out


def _build_zona_lookup(zona_bytes: bytes | None) -> pd.DataFrame:
    cols = ["Localidad", "Provincia", "Region", "CR", "Formato", "Gestion", "Estado_Tienda"]
    if zona_bytes is None:
        return pd.DataFrame(columns=cols)
    try:
        df_z = _read_excel_cached_parquet(zona_bytes, sheet_name=0, cache_tag="zona")
    except Exception:
        return pd.DataFrame(columns=cols)
    if "TIENDA" not in df_z.columns:
        return pd.DataFrame(columns=cols)
    df_z = df_z.copy()
    df_z["Tienda_Key"] = _clean_int_str(df_z["TIENDA"]).fillna(df_z["TIENDA"].fillna("").astype(str).str.strip())
    df_z = df_z[~df_z["Tienda_Key"].isin(["", "0", "NAN"])].drop_duplicates("Tienda_Key", keep="first").set_index("Tienda_Key")

    def _norm_col(col_name: str, default_val: str = "Sin dato") -> pd.Series:
        if col_name not in df_z.columns:
            return pd.Series(default_val, index=df_z.index)
        s = df_z[col_name].fillna(default_val).astype(str).str.strip().str.upper()
        return s.replace({"": default_val, "-": default_val, "NAN": default_val})

    out = pd.DataFrame(index=df_z.index)
    out["Localidad"] = _norm_col("LOCALIDAD")
    out["Provincia"] = _norm_col("Provincia")
    out["Region"] = _norm_col("REGION")
    out["CR"] = _norm_col("CR")
    out["Formato"] = _norm_col("FORMATO")
    out["Gestion"] = _norm_col("GESTION")
    out["Estado_Tienda"] = _norm_col("ESTADO TIENDA")
    return out




def _sial_time_to_min(val) -> float:
    if pd.isna(val):
        return np.nan
    if hasattr(val, "hour"):
        return float(val.hour * 60 + val.minute + val.second / 60.0)
    s = str(val).strip()
    if s in ("", "-", "0", "nan", "NaT", "None"):
        return np.nan
    try:
        return float(pd.to_timedelta(s).total_seconds() / 60.0)
    except Exception:
        return np.nan


def _build_sial_lookup(sial_bytes: bytes | None) -> pd.DataFrame:
    cols = ["Ref_Clean", "SIAL_dt_ini", "SIAL_dt_fin", "SIAL_Estadia_min", "SIAL_Novedad"]
    if sial_bytes is None:
        return pd.DataFrame(columns=cols)
    try:
        xls_s = pd.ExcelFile(io.BytesIO(sial_bytes))
        sh_det = "Detalle viajes" if "Detalle viajes" in xls_s.sheet_names else xls_s.sheet_names[0]
        df_s = _read_excel_cached_parquet(sial_bytes, sheet_name=sh_det, cache_tag="sial_det")
        if "BDCTCG" in xls_s.sheet_names:
            df_b = _read_excel_cached_parquet(sial_bytes, sheet_name="BDCTCG", cache_tag="sial_bdctcg")
        else:
            df_b = pd.DataFrame()
    except Exception:
        return pd.DataFrame(columns=cols)

    if "Almacén" not in df_s.columns or "Fecha" not in df_s.columns:
        return pd.DataFrame(columns=cols)

    df_s = df_s.copy()
    df_s["_alm_s"] = _clean_int_str(df_s["Almacén"]).fillna("")
    if "Contador" in df_s.columns:
        df_s["_cnt_s"] = _clean_int_str(df_s["Contador"]).fillna("")
    else:
        df_s["_cnt_s"] = ""

    # Rescatar Contador vía BDCTCG (Almacén + HOJA DE CARGA) cuando falte en la col AA
    if not df_b.empty and "HOJA DE CARGA" in df_s.columns:
        c_alm_b = "[Codigo de Almacen]" if "[Codigo de Almacen]" in df_b.columns else None
        c_hc_b = "[Nº hoja de carga]" if "[Nº hoja de carga]" in df_b.columns else None
        c_cnt_b = "[Contador transporte]" if "[Contador transporte]" in df_b.columns else None
        if c_alm_b and c_hc_b and c_cnt_b:
            df_b_c = df_b[[c_alm_b, c_hc_b, c_cnt_b]].copy()
            df_b_c["_alm_s"] = _clean_int_str(df_b_c[c_alm_b]).fillna("")
            df_b_c["_hc_s"] = _clean_int_str(df_b_c[c_hc_b]).fillna("")
            df_b_c["_cnt_b"] = _clean_int_str(df_b_c[c_cnt_b]).fillna("")
            df_b_c = df_b_c[(df_b_c["_alm_s"] != "") & (df_b_c["_hc_s"] != "") & (df_b_c["_cnt_b"] != "")]
            df_b_c = df_b_c.drop_duplicates(subset=["_alm_s", "_hc_s"], keep="first")
            df_s["_hc_s"] = _clean_int_str(df_s["HOJA DE CARGA"]).fillna("")
            df_s = df_s.merge(df_b_c[["_alm_s", "_hc_s", "_cnt_b"]], on=["_alm_s", "_hc_s"], how="left")
            df_s["_cnt_s"] = np.where(df_s["_cnt_s"] != "", df_s["_cnt_s"], df_s["_cnt_b"].fillna(""))

    df_s = df_s[(df_s["_alm_s"] != "") & (df_s["_cnt_s"] != "")].copy()
    if df_s.empty:
        return pd.DataFrame(columns=cols)

    df_s["Ref_Clean"] = df_s["_alm_s"] + " - " + df_s["_cnt_s"]
    fecha_dt = pd.to_datetime(df_s["Fecha"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")

    def _combine_dt(col_name: str) -> pd.Series:
        if col_name not in df_s.columns:
            return pd.Series(pd.NaT, index=df_s.index)
        raw_s = df_s[col_name].astype(str).str.strip().str.slice(0, 8)
        return pd.to_datetime(fecha_dt + " " + raw_s, errors="coerce")

    df_s["SIAL_dt_ini"] = _combine_dt("Hora En almacen")
    df_s["SIAL_dt_fin"] = _combine_dt("Egreso Sial")
    # Si egreso es menor al ingreso (cruce de medianoche), sumar 1 día
    _cross = df_s["SIAL_dt_ini"].notna() & df_s["SIAL_dt_fin"].notna() & (df_s["SIAL_dt_fin"] < df_s["SIAL_dt_ini"])
    df_s.loc[_cross, "SIAL_dt_fin"] = df_s.loc[_cross, "SIAL_dt_fin"] + pd.Timedelta(days=1)

    if "Estadia Real" in df_s.columns:
        df_s["SIAL_Estadia_min"] = df_s["Estadia Real"].apply(_sial_time_to_min)
    else:
        df_s["SIAL_Estadia_min"] = (df_s["SIAL_dt_fin"] - df_s["SIAL_dt_ini"]).dt.total_seconds() / 60.0

    df_s["SIAL_Novedad"] = df_s["Novedad"].fillna("-").astype(str).str.strip() if "Novedad" in df_s.columns else "-"
    df_s = df_s.drop_duplicates(subset=["Ref_Clean"], keep="first")
    return df_s[cols].copy()


@st.cache_data(max_entries=1, show_spinner="Procesando y conciliando bases AMREPA, UNIGIS y Nómina...")
def load_and_process_data(amrepa_bytes: bytes, unigis_bytes: bytes, nomina_bytes: bytes | None = None, zona_bytes: bytes | None = None, sial_bytes: bytes | None = None, _schema_v: int = 123):
    import json
    def _h_bytes(b):
        return hashlib.md5(b[:65536] + str(len(b)).encode()).hexdigest()[:10] if b else "none"
    _cache_dir = os.path.join(tempfile.gettempdir(), "camion_proc_parquet_v123")
    _sig = f"{_schema_v}_{_h_bytes(amrepa_bytes)}_{_h_bytes(unigis_bytes)}_{_h_bytes(nomina_bytes)}_{_h_bytes(zona_bytes)}_{_h_bytes(sial_bytes)}"
    _sig_dir = os.path.join(_cache_dir, _sig)
    _manifest_p = os.path.join(_sig_dir, "manifest.json")
    _df_keys = ["master_trips", "dup_detail", "invalid_detail", "stores_gps", "dq_stores", "dq_cd_orig", "dq_trips", "trips_pre_s5", "audit_raw_u", "sial_lut"]
    if HAS_PARQUET and os.path.exists(_manifest_p):
        try:
            _loaded = {}
            for _dk in _df_keys:
                _loaded[_dk] = pd.read_parquet(os.path.join(_sig_dir, f"{_dk}.parquet"))
            with open(_manifest_p, "r", encoding="utf-8") as _mf:
                _mdata = json.load(_mf)
            _loaded["meta_filters"] = {
                "all_months": _mdata["all_months"],
                "weeks_map": pd.read_parquet(os.path.join(_sig_dir, "weeks_map.parquet")),
                "min_date": pd.to_datetime(_mdata["min_date"]).date(),
                "max_date": pd.to_datetime(_mdata["max_date"]).date(),
                "all_ops": _mdata["all_ops"],
                "all_trans": _mdata["all_trans"],
            }
            return _loaded
        except Exception:
            pass

    # 1. Lectura de archivos Excel
    df_a_raw = _read_excel_cached_parquet(amrepa_bytes, sheet_name=0, cache_tag="amrepa")
    xls_u = pd.ExcelFile(io.BytesIO(unigis_bytes))
    sheet_u = (
        "Supply - Reporte Seguimiento De"
        if "Supply - Reporte Seguimiento De" in xls_u.sheet_names
        else xls_u.sheet_names[0]
    )
    df_u_raw = _read_excel_cached_parquet(unigis_bytes, sheet_name=sheet_u, cache_tag="unigis")
    nomina_lut = _build_nomina_lookup(nomina_bytes)
    zona_lut = _build_zona_lookup(zona_bytes)
    sial_lut = _build_sial_lookup(sial_bytes)

    # 2. Limpieza AMREPA (WMS)
    df_a = df_a_raw.copy()
    # Excluir internos/transportistas administrativos o especiales (1331 Transferencias, 1333 Dev. picking, 50000 Salta)
    codigos_excl_especiales = {"1331", "1333", "50000"}
    for col_a in df_a.columns:
        c_low = col_a.lower()
        if "interno" in c_low or "transportista" in c_low:
            val_clean_a = _clean_int_str(df_a[col_a]).fillna(
                df_a[col_a].fillna("").astype(str).str.strip()
            )
            df_a = df_a[~val_clean_a.isin(codigos_excl_especiales)].copy()

    df_a["Operacion"] = pd.to_numeric(df_a["[Codigo almacen]"], errors="coerce").astype("Int64")
    df_a["Contador"] = pd.to_numeric(df_a["[Contador transporte]"], errors="coerce").astype("Int64")
    df_a["Transportista"] = _clean_int_str(df_a["[Codigo de Transportista]"]).fillna("Sin dato")
    df_a["Tienda_Cod"] = _clean_int_str(df_a["[Codigo de tienda]"]).fillna("Sin dato")
    df_a["Fecha_Reparto"] = pd.to_datetime(
        dict(
            year=df_a["[Reparto - Año]"],
            month=df_a["[Reparto - Mes]"],
            day=df_a["[Reparto - Dia]"],
        ),
        errors="coerce",
    )
    df_a["Ref_Clean"] = df_a["Operacion"].astype(str) + " - " + df_a["Contador"].astype(str)

    def _parse_dt_flex(series: pd.Series, fmt: str | None = None) -> pd.Series:
        if pd.api.types.is_datetime64_any_dtype(series):
            return pd.to_datetime(series, errors="coerce")
        if fmt:
            parsed = pd.to_datetime(series, format=fmt, errors="coerce")
            if parsed.isna().sum() > len(series) * 0.5:
                parsed = pd.to_datetime(series, dayfirst=True, errors="coerce")
            return parsed
        return pd.to_datetime(series, dayfirst=True, errors="coerce")

    # 3. Limpieza UNIGIS (TMS) — Normalizar nombres de columnas (soporta formato nuevo sin espacios y formato anterior)
    df_u = df_u_raw.copy()
    col_aliases_u = {
        "IdViaje": "Id Viaje",
        "RefExterna Viaje": "Ref Externa Viaje",
        "InicioHorarioVisitaReal": "Inicio Horario Visita Real",
        "FechaHoraSalida": "Fecha Hora Salida",
        "TotalBultos": "Total Bultos",
    }
    df_u.rename(columns={k: v for k, v in col_aliases_u.items() if k in df_u.columns and v not in df_u.columns}, inplace=True)
    if "Interno" in df_u.columns:
        int_clean_u = _clean_int_str(df_u["Interno"]).fillna(
            df_u["Interno"].fillna("").astype(str).str.strip()
        )
        df_u = df_u[~int_clean_u.isin(codigos_excl_especiales)].copy()

    # Tambien excluir en UNIGIS cualquier viaje cuya Ref Externa corresponda a un viaje excluido de AMREPA
    refs_excluidas_amrepa = set()
    for col_a_raw in df_a_raw.columns:
        c_low_raw = col_a_raw.lower()
        if "interno" in c_low_raw or "transportista" in c_low_raw:
            v_raw = _clean_int_str(df_a_raw[col_a_raw]).fillna(
                df_a_raw[col_a_raw].fillna("").astype(str).str.strip()
            )
            mask_ex = v_raw.isin(codigos_excl_especiales)
            if mask_ex.any():
                op_ex = pd.to_numeric(df_a_raw.loc[mask_ex, "[Codigo almacen]"], errors="coerce").astype("Int64")
                cnt_ex = pd.to_numeric(df_a_raw.loc[mask_ex, "[Contador transporte]"], errors="coerce").astype("Int64")
                refs_excluidas_amrepa.update((op_ex.astype(str) + " - " + cnt_ex.astype(str)).dropna().tolist())

    if refs_excluidas_amrepa and "Ref Externa Viaje" in df_u.columns:
        df_u = df_u[~df_u["Ref Externa Viaje"].fillna("").astype(str).str.strip().isin(refs_excluidas_amrepa)].copy()

    df_u["Operacion"] = pd.to_numeric(df_u["Operacion"], errors="coerce").astype("Int64")
    df_u["Fecha_Reparto"] = _parse_dt_flex(df_u["Fecha Reparto"], fmt="%d/%m/%Y")
    if "Categoria" in df_u.columns:
        _c_u_norm = df_u["Categoria"].fillna("").astype(str).str.strip().str.upper()
        _k_u_tot = _to_float_safe(df_u["KMS Total Viaje"]) if "KMS Total Viaje" in df_u.columns else pd.Series(0.0, index=df_u.index)
        df_u["Categoria"] = np.where((_c_u_norm == "LEJANA") | (_k_u_tot.fillna(0.0) > 100.0), "Lejana", "Cercana")

    # Parseo de Distancia en Activacion (si viene en el reporte)
    if "Distancia en Activacion" in df_u.columns:
        df_u["Dist_Activacion_km"] = _to_float_safe(df_u["Distancia en Activacion"])
    else:
        df_u["Dist_Activacion_km"] = np.nan

    # Parseo de etiquetas multiples en Observacion (soporta formato simple y compuesto con '|')
    obs_str = df_u["Observacion"].fillna("").astype(str)
    df_u["obs_no_visitada"] = obs_str.str.contains("No visitada", case=False, regex=False)
    df_u["obs_sin_coord"] = (df_u["Tipo de Zona"] == "Sin zona") | obs_str.str.contains(
        "Sin coordenadas", case=False, regex=False
    )
    df_u["obs_perdida_gps"] = obs_str.str.contains("Perdida de GPS", case=False, regex=False)
    df_u["obs_act_tarde"] = obs_str.str.contains("Activacion tarde", case=False, regex=False) | (
        df_u["Dist_Activacion_km"].fillna(0) > 5.0
    )
    df_u["obs_err_fin"] = obs_str.str.contains("Error en finalizacion", case=False, regex=False)
    df_u["visita_efectiva"] = (~df_u["obs_no_visitada"]) & (~df_u["obs_sin_coord"])

    # Validacion estricta de Ref Externa Viaje: debe ser "Operacion - Numero"
    ref_str = df_u["Ref Externa Viaje"].fillna("").astype(str).str.strip()
    op_str = df_u["Operacion"].astype(str).str.strip()
    parts = ref_str.str.split(" - ")
    is_two_parts = parts.str.len() == 2
    p0 = parts.str[0].fillna("").str.strip()
    p1 = parts.str[1].fillna("").str.strip()
    df_u["ref_valida"] = is_two_parts & (p0 == op_str) & (p1.str.isdigit())
    df_u["Ref_Clean"] = np.where(df_u["ref_valida"], ref_str, np.nan)

    # Correccion de Tienda_Cod (incluye los casos donde Tienda es nulo y el codigo esta en Zona)
    is_store_row = df_u["Tipo de Zona"].isin(["Tienda", "Sin zona"])
    tienda_num = pd.to_numeric(df_u["Tienda"], errors="coerce")
    df_u["Tienda_Cod"] = np.where(
        is_store_row,
        np.where(
            tienda_num.notna(),
            tienda_num.apply(lambda x: str(int(x)) if pd.notna(x) else ""),
            df_u["Zona"].fillna("").astype(str).str.strip(),
        ),
        np.nan,
    )

    # Separar UNIGIS valido vs descartado por Ref Externa invalida
    u_valid = df_u[df_u["ref_valida"]].copy()
    u_invalid = df_u[~df_u["ref_valida"]].copy()

    # Deteccion de Ref Externa duplicada en distintos Id Viaje (conservar ambos como alerta)
    ref_id_counts = u_valid.groupby("Ref_Clean")["Id Viaje"].nunique()
    dup_refs_set = set(ref_id_counts[ref_id_counts > 1].index)
    u_valid["Alerta_Duplicado"] = u_valid["Ref_Clean"].isin(dup_refs_set)

    # 4. Tablas maestras a nivel Viaje (Ref_Clean) para Solapa 1
    a_trips = (
        df_a.groupby(["Operacion", "Ref_Clean"], as_index=False)
        .agg(
            Fecha_Reparto=("Fecha_Reparto", "min"),
            Transportista=("Transportista", lambda s: " / ".join(sorted(s.unique()))),
            Contador=("Contador", "first"),
            Tiendas_WMS=("Tienda_Cod", "nunique"),
            Set_Tiendas_WMS=("Tienda_Cod", lambda s: tuple(sorted(set(s)))),
        )
    )

    u_stores_only = u_valid[u_valid["Tipo de Zona"].isin(["Tienda", "Sin zona"])].copy()
    u_store_agg = (
        u_stores_only.groupby(["Operacion", "Ref_Clean"], as_index=False)
        .agg(
            Tiendas_TMS=("Tienda_Cod", "nunique"),
            Set_Tiendas_TMS=("Tienda_Cod", lambda s: tuple(sorted(set(s)))),
            Tiendas_Visitadas_GPS=("visita_efectiva", lambda s: int(s.sum())),
        )
    )

    u_trips = (
        u_valid.groupby(["Operacion", "Ref_Clean"], as_index=False)
        .agg(
            Fecha_Reparto_TMS=("Fecha_Reparto", "min"),
            Cant_Id_Viaje=("Id Viaje", "nunique"),
            Ids_Viaje=("Id Viaje", lambda s: ", ".join(map(str, sorted(s.unique())))),
            Dominio=("Dominio", lambda s: " / ".join(sorted(s.dropna().astype(str).unique()))),
            Tipo_Camion=("Tipo de Camion", lambda s: " / ".join(sorted(s.dropna().astype(str).unique()))),
            Alerta_Duplicado=("Alerta_Duplicado", "max"),
        )
        .merge(u_store_agg, on=["Operacion", "Ref_Clean"], how="left")
    )
    u_trips["Tiendas_TMS"] = u_trips["Tiendas_TMS"].fillna(0).astype(int)
    u_trips["Tiendas_Visitadas_GPS"] = u_trips["Tiendas_Visitadas_GPS"].fillna(0).astype(int)
    u_trips["Set_Tiendas_TMS"] = u_trips["Set_Tiendas_TMS"].apply(
        lambda x: x if isinstance(x, tuple) else tuple()
    )

    master_trips = pd.merge(
        a_trips,
        u_trips,
        on=["Operacion", "Ref_Clean"],
        how="outer",
        indicator=True,
    )
    master_trips["Estado_Conciliacion"] = master_trips["_merge"].map(
        {
            "both": "Match (WMS + TMS)",
            "left_only": "Solo en AMREPA (Gap)",
            "right_only": "Solo en UNIGIS",
        }
    )
    master_trips["Fecha_Base"] = master_trips["Fecha_Reparto"].fillna(master_trips["Fecha_Reparto_TMS"])
    master_trips["Mes_Label"] = master_trips["Fecha_Base"].dt.strftime("%Y-%m").fillna("Sin fecha")
    master_trips["Semana_Sort"] = master_trips["Fecha_Base"].dt.to_period("W").dt.start_time
    master_trips["Semana_Label"] = np.where(
        master_trips["Semana_Sort"].notna(),
        "Sem " + master_trips["Semana_Sort"].dt.strftime("%d/%m"),
        "Sin semana",
    )

    master_trips["Transportista"] = master_trips["Transportista"].fillna("Sin dato WMS")
    master_trips["Tiendas_WMS"] = master_trips["Tiendas_WMS"].fillna(0).astype(int)
    master_trips["Tiendas_TMS"] = master_trips["Tiendas_TMS"].fillna(0).astype(int)
    master_trips["Alerta_Duplicado"] = master_trips["Alerta_Duplicado"].fillna(False)
    master_trips["Set_Tiendas_WMS"] = master_trips["Set_Tiendas_WMS"].apply(
        lambda x: x if isinstance(x, tuple) else tuple()
    )
    master_trips["Set_Tiendas_TMS"] = master_trips["Set_Tiendas_TMS"].apply(
        lambda x: x if isinstance(x, tuple) else tuple()
    )

    en_ambos_l, cant_f_l, cant_e_l, str_f_l, str_e_l = [], [], [], [], []
    for sw_t, st_t in zip(master_trips["Set_Tiendas_WMS"], master_trips["Set_Tiendas_TMS"]):
        sw = set(sw_t)
        st_set = set(st_t)
        en_ambos_l.append(len(sw & st_set))
        f_tms = sorted(sw - st_set)
        e_tms = sorted(st_set - sw)
        cant_f_l.append(len(f_tms))
        cant_e_l.append(len(e_tms))
        str_f_l.append(", ".join(f_tms))
        str_e_l.append(", ".join(e_tms))

    master_trips["Tiendas_Match"] = en_ambos_l
    master_trips["Cant_Tiendas_Faltan_TMS"] = cant_f_l
    master_trips["Cant_Tiendas_Extra_TMS"] = cant_e_l
    master_trips["Lista_Faltan_TMS"] = str_f_l
    master_trips["Lista_Extra_TMS"] = str_e_l

    dup_detail = (
        u_valid[u_valid["Alerta_Duplicado"]]
        .groupby(
            ["Operacion", "Fecha_Reparto", "Hora Reparto", "Ref_Clean", "Id Viaje", "Dominio", "Tipo de Camion"],
            as_index=False,
        )
        .agg(
            Tiendas_Planificadas=("Tipo de Zona", lambda s: int(s.isin(["Tienda", "Sin zona"]).sum())),
            Tiendas_Con_Visita_GPS=(
                "visita_efectiva",
                lambda s: int(
                    (
                        s
                        & u_valid.loc[s.index, "Tipo de Zona"].isin(["Tienda", "Sin zona"])
                    ).sum()
                ),
            ),
        )
        .sort_values(["Operacion", "Ref_Clean", "Id Viaje"])
    )

    invalid_detail = (
        u_invalid.groupby(
            ["Operacion", "Fecha_Reparto", "Hora Reparto", "Id Viaje", "Dominio", "Tipo de Camion"],
            as_index=False,
        )
        .agg(
            Ref_Externa_Original=(
                "Ref Externa Viaje",
                lambda s: str(s.iloc[0]) if pd.notna(s.iloc[0]) else "(Vacío)",
            ),
            Tiendas_Planificadas=("Tipo de Zona", lambda s: int(s.isin(["Tienda", "Sin zona"]).sum())),
            Observacion_Principal=("Observacion", lambda s: ", ".join(sorted(s.dropna().unique())) or "OK"),
        )
        .sort_values(["Operacion", "Fecha_Reparto", "Id Viaje"])
    )

    # 5. Tabla maestra a nivel Parada en Tienda para Solapa 2 (Visitas GPS y Geocercas)
    a_trans_map = (
        df_a.groupby(["Operacion", "Ref_Clean"], as_index=False)
        .agg(Transportista=("Transportista", lambda s: " / ".join(sorted(s.unique()))))
    )

    def _merge_trans_nomina(trans_series: pd.Series, nom_int_series: pd.Series) -> pd.Series:
        t_clean = trans_series.fillna("Sin dato WMS").astype(str).str.strip()
        n_clean = nom_int_series.fillna("").astype(str).str.strip()
        # Si Nomina tiene interno valido y NO coincide con AMREPA (ni esta ya contenido en AMREPA)
        diff_mask = (
            (n_clean != "")
            & (n_clean != "0")
            & (n_clean.str.lower() != "nan")
            & (t_clean != n_clean)
            & (~t_clean.isin(["Sin dato", "Sin dato WMS"]))
        )
        # Verificar tambien si t_clean tiene multiples transportistas separados por " / "
        already_in = pd.Series(
            [n in [p.strip() for p in t.split("/")] for t, n in zip(t_clean, n_clean)],
            index=trans_series.index,
        )
        show_both = diff_mask & (~already_in)
        return pd.Series(
            np.where(show_both, t_clean + " / " + n_clean + " (Nóm.)", t_clean),
            index=trans_series.index,
        )

    stores_gps = u_stores_only.copy()
    stores_gps = stores_gps.merge(a_trans_map, on=["Operacion", "Ref_Clean"], how="left")
    stores_gps["Transportista"] = stores_gps["Transportista"].fillna("Sin dato WMS")
    stores_gps["Dominio"] = stores_gps["Dominio"].fillna("Sin dominio").astype(str).str.strip()
    stores_gps["Dominio_Clean"] = stores_gps["Dominio"].str.upper().str.replace(" ", "", regex=False)
    stores_gps["Interno"] = stores_gps["Interno"].fillna("S/D").astype(str).str.strip()
    stores_gps["Tipo de Camion"] = stores_gps["Tipo de Camion"].fillna("Sin dato").astype(str).str.strip()
    if not nomina_lut.empty:
        mapped_tipo = stores_gps["Dominio_Clean"].map(nomina_lut["Tipo_Vehiculo_Nom"]).fillna("")
        stores_gps["Tipo_Vehiculo"] = np.where(mapped_tipo != "", mapped_tipo, stores_gps["Tipo de Camion"])
        stores_gps["Satelital"] = stores_gps["Dominio_Clean"].map(nomina_lut["Satelital_Nom"]).fillna("Sin dato")
        mapped_int_nom = stores_gps["Dominio_Clean"].map(nomina_lut["Interno_Nom"]).fillna("")
        stores_gps["Transportista"] = _merge_trans_nomina(stores_gps["Transportista"], mapped_int_nom)
    else:
        stores_gps["Tipo_Vehiculo"] = stores_gps["Tipo de Camion"]
        stores_gps["Satelital"] = "Sin dato"

    stores_gps["Mes_Label"] = stores_gps["Fecha_Reparto"].dt.strftime("%Y-%m").fillna("Sin fecha")
    stores_gps["Semana_Sort"] = stores_gps["Fecha_Reparto"].dt.to_period("W").dt.start_time
    stores_gps["Semana_Label"] = np.where(
        stores_gps["Semana_Sort"].notna(),
        "Sem " + stores_gps["Semana_Sort"].dt.strftime("%d/%m"),
        "Sin semana",
    )

    # Mantenemos nuestra logica exacta:
    # - 0 tiendas visitadas en todo el viaje => Falla GPS / Unidad (Viaje Ciego)
    # - >=1 tienda visitada en el viaje pero esta tienda no => Falla Geozona (Parcial)
    stores_gps["Visitadas_En_IdViaje"] = stores_gps.groupby("Id Viaje")["visita_efectiva"].transform("sum").astype(int)

    conds_gps = [
        stores_gps["visita_efectiva"],
        stores_gps["obs_sin_coord"],
        stores_gps["obs_no_visitada"] & (stores_gps["Visitadas_En_IdViaje"] == 0),
        stores_gps["obs_no_visitada"] & (stores_gps["Visitadas_En_IdViaje"] > 0),
    ]
    choices_gps = [
        "Visitada (OK)",
        "Sin coordenadas",
        "Viaje Ciego (GPS/Unidad)",
        "Falla Geocerca (Parcial)",
    ]
    stores_gps["Diagnostico_GPS"] = np.select(conds_gps, choices_gps, default="Otro")

    keep_store_cols = [
        "Operacion",
        "Fecha_Reparto",
        "Hora Reparto",
        "Mes_Label",
        "Semana_Sort",
        "Semana_Label",
        "Id Viaje",
        "Ref_Clean",
        "Transportista",
        "Dominio",
        "Interno",
        "Tipo de Camion",
        "Tipo_Vehiculo",
        "Satelital",
        "Tienda_Cod",
        "Tipo de Zona",
        "Categoria",
        "Tiempo de Estadia",
        "Cantidad Visitas",
        "Dist_Activacion_km",
        "obs_perdida_gps",
        "obs_act_tarde",
        "obs_err_fin",
        "Observacion",
        "Visitadas_En_IdViaje",
        "Diagnostico_GPS",
    ]
    stores_gps = stores_gps[keep_store_cols].copy()

    # 5B. Tabla completa linea por linea de UNIGIS (sin descartar filas) para Solapa 7 (Auditoria Diaria)
    u_audit_all = df_u.copy()
    u_audit_all["Alerta_Duplicado"] = u_audit_all["Ref_Clean"].isin(dup_refs_set)
    for col_num in ["KMS Parada", "Velocidad Real Calculada", "KMS Total Viaje", "KMS Retorno"]:
        u_audit_all[col_num + "_num"] = _to_float_safe(u_audit_all[col_num]) if col_num in u_audit_all.columns else np.nan
    for col_time in ["Tiempo de Estadia", "Tiempo en Viaje", "Tiempo Retorno", "Cantidad Visitas"]:
        u_audit_all[col_time] = _to_float_safe(u_audit_all[col_time]) if col_time in u_audit_all.columns else np.nan
    u_audit_all["cd_seq"] = np.where(
        u_audit_all["Tipo de Zona"] == "CD - Carga",
        u_audit_all.groupby(["Id Viaje", "Tipo de Zona"]).cumcount() + 1,
        0,
    )
    u_audit_all = u_audit_all.merge(a_trans_map, on=["Operacion", "Ref_Clean"], how="left")
    u_audit_all["Transportista"] = u_audit_all["Transportista"].fillna("Sin dato WMS")
    u_audit_all["Dominio"] = u_audit_all["Dominio"].fillna("Sin dominio").astype(str).str.strip()
    u_audit_all["Dominio_Clean"] = u_audit_all["Dominio"].str.upper().str.replace(" ", "", regex=False)
    u_audit_all["Interno"] = u_audit_all["Interno"].fillna("S/D").astype(str).str.strip()
    u_audit_all["Tipo de Camion"] = u_audit_all["Tipo de Camion"].fillna("Sin dato").astype(str).str.strip()
    if not nomina_lut.empty:
        mapped_tv_a = u_audit_all["Dominio_Clean"].map(nomina_lut["Tipo_Vehiculo_Nom"]).fillna("")
        u_audit_all["Tipo_Vehiculo"] = np.where(mapped_tv_a != "", mapped_tv_a, u_audit_all["Tipo de Camion"])
        u_audit_all["Satelital"] = u_audit_all["Dominio_Clean"].map(nomina_lut["Satelital_Nom"]).fillna("Sin dato")
        mapped_int_a = u_audit_all["Dominio_Clean"].map(nomina_lut["Interno_Nom"]).fillna("")
        u_audit_all["Transportista"] = _merge_trans_nomina(u_audit_all["Transportista"], mapped_int_a)
    else:
        u_audit_all["Tipo_Vehiculo"] = u_audit_all["Tipo de Camion"]
        u_audit_all["Satelital"] = "Sin dato"
    u_audit_all["dt_ini_real"] = _parse_dt_flex(u_audit_all["Inicio Horario Visita Real"], fmt="%d/%m/%Y %H:%M:%S")
    u_audit_all["dt_fin_real"] = _parse_dt_flex(u_audit_all["Fecha Hora Salida"], fmt="%d/%m/%Y %H:%M:%S")
    u_audit_all["dt_apertura_puerta"] = (
        _parse_dt_flex(u_audit_all["Apertura Puerta Trasera"], fmt="%d/%m/%Y %H:%M:%S")
        if "Apertura Puerta Trasera" in u_audit_all.columns
        else pd.NaT
    )
    u_audit_all["dt_cierre_puerta"] = (
        _parse_dt_flex(u_audit_all["Cierre Puerta Trasera"], fmt="%d/%m/%Y %H:%M:%S")
        if "Cierre Puerta Trasera" in u_audit_all.columns
        else pd.NaT
    )
    for col_v_a in ["Total Bultos", "Formato Equivalentes", "Minutos Apertura y Cierre"]:
        u_audit_all[col_v_a + "_num"] = _to_float_safe(u_audit_all[col_v_a]) if col_v_a in u_audit_all.columns else np.nan
    audit_keep_cols = [
        c
        for c in [
            "Operacion",
            "Fecha_Reparto",
            "Hora Reparto",
            "Id Viaje",
            "Ref Externa Viaje",
            "Ref_Clean",
            "ref_valida",
            "Alerta_Duplicado",
            "Transportista",
            "Interno",
            "Dominio",
            "Tipo de Camion",
            "Tipo_Vehiculo",
            "Satelital",
            "Categoria",
            "Tipo de Zona",
            "cd_seq",
            "Tienda_Cod",
            "Zona",
            "Orden Visita Zona",
            "Orden Visita Tienda",
            "dt_ini_real",
            "dt_fin_real",
            "Tiempo de Estadia",
            "Cantidad Visitas",
            "Tiempo en Viaje",
            "KMS Parada_num",
            "Velocidad Real Calculada_num",
            "dt_apertura_puerta",
            "dt_cierre_puerta",
            "Minutos Apertura y Cierre_num",
            "Tiempo Retorno",
            "KMS Total Viaje_num",
            "KMS Retorno_num",
            "Total Bultos_num",
            "Formato Equivalentes_num",
            "Dist_Activacion_km",
            "visita_efectiva",
            "obs_no_visitada",
            "obs_sin_coord",
            "obs_perdida_gps",
            "obs_act_tarde",
            "obs_err_fin",
            "Observacion",
        ]
        if c in u_audit_all.columns
    ]
    audit_raw_u = u_audit_all[audit_keep_cols].copy()

    # 6. Preparacion de tablas base para Solapa 3 (Data Quality) y Solapa 4 (Tiempos)
    # IMPORTANTE: Ignoramos por completo la segunda fila de CD - Carga (retorno) y NO usamos
    # tiempos ni kms de retorno para excluir viajes de la base limpia.
    u_clean_num = u_valid.copy()
    for col_num in ["KMS Parada", "Velocidad Real Calculada", "KMS Total Viaje", "KMS Retorno"]:
        if col_num in u_clean_num.columns:
            u_clean_num[col_num + "_num"] = _to_float_safe(u_clean_num[col_num])
        else:
            u_clean_num[col_num + "_num"] = np.nan
    for col_time in ["Tiempo de Estadia", "Tiempo en Viaje", "Tiempo Retorno", "Cantidad Visitas"]:
        if col_time in u_clean_num.columns:
            u_clean_num[col_time] = _to_float_safe(u_clean_num[col_time])
        else:
            u_clean_num[col_time] = np.nan

    # Extraer Tiempo Retorno y KMS Retorno de cualquier fila del viaje (en el nuevo formato vienen en la última fila CD - Carga)
    kms_ret_col = (
        u_clean_num["KMS Retorno_num"]
        if "KMS Retorno_num" in u_clean_num.columns
        else pd.Series(np.nan, index=u_clean_num.index)
    )
    t_ret_col = (
        u_clean_num["Tiempo Retorno"]
        if "Tiempo Retorno" in u_clean_num.columns
        else pd.Series(np.nan, index=u_clean_num.index)
    )
    ret_kms_s = kms_ret_col.dropna().groupby(u_clean_num.loc[kms_ret_col.notna(), "Id Viaje"]).first()
    ret_t_s = t_ret_col.dropna().groupby(u_clean_num.loc[t_ret_col.notna(), "Id Viaje"]).first()

    # Identificar secuencia de CD - Carga: 1 = CD Origen (Carga), >1 = Fila retorno (se descarta tras rescatar retorno)
    u_clean_num["cd_seq"] = np.where(
        u_clean_num["Tipo de Zona"] == "CD - Carga",
        u_clean_num.groupby(["Id Viaje", "Tipo de Zona"]).cumcount() + 1,
        0,
    )
    u_clean_num = u_clean_num[~((u_clean_num["Tipo de Zona"] == "CD - Carga") & (u_clean_num["cd_seq"] > 1))].copy()
    u_clean_num["KMS_Retorno_num"] = u_clean_num["Id Viaje"].map(ret_kms_s).astype(float)
    u_clean_num["KMS Retorno_num"] = u_clean_num["KMS_Retorno_num"]
    u_clean_num["Tiempo Retorno"] = u_clean_num["Id Viaje"].map(ret_t_s).astype(float)

    u_clean_num = u_clean_num.merge(a_trans_map, on=["Operacion", "Ref_Clean"], how="left")
    u_clean_num["Transportista"] = u_clean_num["Transportista"].fillna("Sin dato WMS")
    u_clean_num["Dominio"] = u_clean_num["Dominio"].fillna("Sin dominio").astype(str).str.strip()
    u_clean_num["Dominio_Clean"] = u_clean_num["Dominio"].str.upper().str.replace(" ", "", regex=False)
    u_clean_num["Interno"] = u_clean_num["Interno"].fillna("S/D").astype(str).str.strip()
    u_clean_num["Tipo de Camion"] = u_clean_num["Tipo de Camion"].fillna("Sin dato").astype(str).str.strip()
    if not nomina_lut.empty:
        mapped_tv = u_clean_num["Dominio_Clean"].map(nomina_lut["Tipo_Vehiculo_Nom"]).fillna("")
        u_clean_num["Tipo_Vehiculo"] = np.where(mapped_tv != "", mapped_tv, u_clean_num["Tipo de Camion"])
        u_clean_num["Satelital"] = u_clean_num["Dominio_Clean"].map(nomina_lut["Satelital_Nom"]).fillna("Sin dato")
        u_clean_num["Empresa_Flota"] = u_clean_num["Dominio_Clean"].map(nomina_lut["Empresa_Nom"]).fillna("Sin dato")
        mapped_int_u = u_clean_num["Dominio_Clean"].map(nomina_lut["Interno_Nom"]).fillna("")
        u_clean_num["Transportista"] = _merge_trans_nomina(u_clean_num["Transportista"], mapped_int_u)
    else:
        u_clean_num["Tipo_Vehiculo"] = u_clean_num["Tipo de Camion"]
        u_clean_num["Satelital"] = "Sin dato"
        u_clean_num["Empresa_Flota"] = "Sin dato"

    for col_vol in ["Minutos Apertura y Cierre"]:
        if col_vol in u_clean_num.columns:
            u_clean_num[col_vol + "_num"] = _to_float_safe(u_clean_num[col_vol])
        else:
            u_clean_num[col_vol + "_num"] = np.nan

    # Parseo de timestamps de puerta trasera (ya vienen ajustados a hora local Argentina en el reporte)
    if "Apertura Puerta Trasera" in u_clean_num.columns:
        u_clean_num["dt_apertura_puerta"] = _parse_dt_flex(u_clean_num["Apertura Puerta Trasera"], fmt="%d/%m/%Y %H:%M:%S")
    else:
        u_clean_num["dt_apertura_puerta"] = pd.NaT

    if "Cierre Puerta Trasera" in u_clean_num.columns:
        u_clean_num["dt_cierre_puerta"] = _parse_dt_flex(u_clean_num["Cierre Puerta Trasera"], fmt="%d/%m/%Y %H:%M:%S")
    else:
        u_clean_num["dt_cierre_puerta"] = pd.NaT
    u_clean_num["Mes_Label"] = u_clean_num["Fecha_Reparto"].dt.strftime("%Y-%m").fillna("Sin fecha")
    u_clean_num["Semana_Sort"] = u_clean_num["Fecha_Reparto"].dt.to_period("W").dt.start_time
    u_clean_num["Semana_Label"] = np.where(
        u_clean_num["Semana_Sort"].notna(),
        "Sem " + u_clean_num["Semana_Sort"].dt.strftime("%d/%m"),
        "Sin semana",
    )

    # Parseo de timestamps reales para detectar solapamientos horarios entre tiendas consecutivas
    u_clean_num["dt_ini_real"] = _parse_dt_flex(
        u_clean_num["Inicio Horario Visita Real"], fmt="%d/%m/%Y %H:%M:%S"
    )
    u_clean_num["dt_fin_real"] = _parse_dt_flex(
        u_clean_num["Fecha Hora Salida"], fmt="%d/%m/%Y %H:%M:%S"
    )
    u_clean_num["prev_dt_fin_real"] = u_clean_num.groupby("Id Viaje")["dt_fin_real"].shift(1)

    # Completitud de CD Origen (1a fila CD - Carga) y de Todas las Tiendas por Id Viaje
    cd_orig_rows = u_clean_num[u_clean_num["Tipo de Zona"] == "CD - Carga"].copy()
    _ord_zona_cd = pd.to_numeric(cd_orig_rows["Orden Visita Zona"], errors="coerce") if "Orden Visita Zona" in cd_orig_rows.columns else pd.Series(1.0, index=cd_orig_rows.index)
    cd_orig_rows["_cd_ok"] = (
        cd_orig_rows["visita_efectiva"]
        & cd_orig_rows["Tiempo de Estadia"].notna()
        & (_ord_zona_cd.fillna(1.0) <= 1.0)
    )
    cd_orig_map = (
        cd_orig_rows.groupby("Id Viaje", as_index=False)
        .agg(
            CD_Origen_OK=("_cd_ok", "first"),
            Estadia_CD_Origen=("Tiempo de Estadia", "first"),
            Ini_CD_Origen=("Inicio Horario Visita Real", "first"),
            Fin_CD_Origen=("Fecha Hora Salida", "first"),
        )
    )

    is_st = u_clean_num["Tipo de Zona"].isin(["Tienda", "Sin zona"])
    st_sorted_for_last = u_clean_num[is_st].sort_values(["Id Viaje", "Orden Visita Tienda", "dt_fin_real"])
    st_last_map = (
        st_sorted_for_last.groupby("Id Viaje", as_index=False)
        .agg(
            Ult_Tienda_Cod=("Tienda_Cod", "last"),
            Fin_Ult_Tienda_Trip=("dt_fin_real", "last"),
        )
    )
    st_comp_map = (
        u_clean_num[is_st]
        .groupby("Id Viaje", as_index=False)
        .agg(
            Tiendas_Plan_Viaje=("Tienda_Cod", "count"),
            Tiendas_OK_Viaje=("visita_efectiva", lambda s: int(s.sum())),
            Sum_KMS_Paradas=("KMS Parada_num", "sum"),
        )
        .merge(st_last_map, on="Id Viaje", how="left")
    )
    st_comp_map["Todas_Tiendas_OK"] = (
        (st_comp_map["Tiendas_Plan_Viaje"] > 0)
        & (st_comp_map["Tiendas_Plan_Viaje"] == st_comp_map["Tiendas_OK_Viaje"])
    )

    # Tabla a nivel Viaje TMS (1 fila por Id Viaje)
    dq_trips = (
        u_clean_num.groupby("Id Viaje", as_index=False)
        .agg(
            Operacion=("Operacion", "first"),
            Fecha_Reparto=("Fecha_Reparto", "first"),
            Hora_Reparto=("Hora Reparto", "first"),
            Mes_Label=("Mes_Label", "first"),
            Semana_Sort=("Semana_Sort", "first"),
            Semana_Label=("Semana_Label", "first"),
            Ref_Clean=("Ref_Clean", "first"),
            Transportista=("Transportista", "first"),
            Dominio=("Dominio", "first"),
            Interno=("Interno", "first"),
            Tipo_Camion=("Tipo de Camion", "first"),
            Tipo_Vehiculo=("Tipo_Vehiculo", "first"),
            Satelital=("Satelital", "first"),
            Categoria=("Categoria", "first"),
            KMS_Total=("KMS Total Viaje_num", "first"),
            KMS_Retorno=("KMS Retorno_num", "first"),
            Tiempo_Retorno=("Tiempo Retorno", "first"),
            Dist_Activacion_km=("Dist_Activacion_km", "first"),
            obs_act_tarde=("obs_act_tarde", "max"),
            obs_err_fin=("obs_err_fin", "max"),
        )
        .merge(cd_orig_map, on="Id Viaje", how="left")
        .merge(st_comp_map, on="Id Viaje", how="left")
    )
    dq_trips["CD_Origen_OK"] = dq_trips["CD_Origen_OK"].fillna(False)
    dq_trips["Todas_Tiendas_OK"] = dq_trips["Todas_Tiendas_OK"].fillna(False)
    dq_trips["Tiendas_Plan_Viaje"] = dq_trips["Tiendas_Plan_Viaje"].fillna(0).astype(int)
    dq_trips["Tiendas_OK_Viaje"] = dq_trips["Tiendas_OK_Viaje"].fillna(0).astype(int)
    dq_trips["Viaje_Completo_Base"] = dq_trips["CD_Origen_OK"] & dq_trips["Todas_Tiendas_OK"]

    # Cálculo de Retorno Real entre 1ª y 2ª+ vuelta en el mismo día (Salida Última Tienda -> Entrada CD siguiente viaje)
    dq_trips["_dt_ini_cd_tmp"] = pd.to_datetime(dq_trips["Ini_CD_Origen"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    dq_trips["_dt_sort_ret"] = dq_trips["_dt_ini_cd_tmp"].fillna(
        pd.to_datetime(dq_trips["Fecha_Reparto"].dt.strftime("%Y-%m-%d") + " " + dq_trips["Hora_Reparto"].astype(str), errors="coerce")
    )
    ic_ret = _clean_int_str(dq_trips["Interno"]).fillna(dq_trips["Interno"].fillna("").astype(str).str.strip())
    dom_ret = dq_trips["Dominio"].fillna("S/D").astype(str).str.strip().str.upper().str.replace(" ", "", regex=False)
    dq_trips["_unit_ret_key"] = np.where(ic_ret.isin(["", "0", "S/D", "NAN", "None"]), dom_ret, ic_ret)

    dq_trips = dq_trips.sort_values(["Operacion", "Fecha_Reparto", "_unit_ret_key", "_dt_sort_ret"]).reset_index(drop=True)
    next_ref_s = dq_trips.groupby(["Operacion", "Fecha_Reparto", "_unit_ret_key"])["Ref_Clean"].shift(-1)
    next_ini_cd_s = dq_trips.groupby(["Operacion", "Fecha_Reparto", "_unit_ret_key"])["_dt_ini_cd_tmp"].shift(-1)

    has_next_vuelta = next_ref_s.notna() & (dq_trips["Ref_Clean"] != next_ref_s)
    dq_trips["Has_Next_Vuelta"] = has_next_vuelta
    t_ret_real_min = np.where(
        has_next_vuelta,
        (next_ini_cd_s - dq_trips["Fin_Ult_Tienda_Trip"]).dt.total_seconds() / 60.0,
        np.nan,
    )
    dq_trips["Tiempo_Retorno_Real_min"] = pd.Series(t_ret_real_min, index=dq_trips.index).round(1)
    dq_trips["Ref_Siguiente_Vuelta"] = np.where(has_next_vuelta, next_ref_s, np.nan)

    # Distancia de retorno asociada (directa UNIGIS > mediana histórica retorno tienda > mediana histórica ida tienda > KMS_Total directo)
    ret_unigis_lut = (
        dq_trips.dropna(subset=["KMS_Retorno", "Ult_Tienda_Cod"])
        .groupby(["Operacion", "Ult_Tienda_Cod"])["KMS_Retorno"]
        .median()
    )
    st_1ra_ida = u_clean_num[(u_clean_num["Tipo de Zona"] == "Tienda") & (u_clean_num["Orden Visita Tienda"] == 1)].copy()
    st_1ra_ida = st_1ra_ida[st_1ra_ida["KMS Parada_num"].fillna(0) >= 0.5]
    ida_unigis_lut = st_1ra_ida.groupby(["Operacion", "Tienda_Cod"])["KMS Parada_num"].median()

    pair_idx_ret = dq_trips.set_index(["Operacion", "Ult_Tienda_Cod"]).index
    kms_hist_ret_s = pd.Series(pair_idx_ret.map(ret_unigis_lut), index=dq_trips.index, dtype=float)
    kms_hist_ida_s = pd.Series(pair_idx_ret.map(ida_unigis_lut), index=dq_trips.index, dtype=float)
    kms_1tienda_s = pd.Series(
        np.where(dq_trips["Tiendas_Plan_Viaje"] == 1, dq_trips["KMS_Total"], np.nan),
        index=dq_trips.index,
        dtype=float,
    )
    dq_trips["KMS_Retorno_Est_km"] = (
        dq_trips["KMS_Retorno"]
        .fillna(kms_hist_ret_s)
        .fillna(kms_hist_ida_s)
        .fillna(kms_1tienda_s)
    ).round(2)
    dq_trips["Fuente_KMS_Retorno"] = np.select(
        [
            dq_trips["KMS_Retorno"].notna(),
            kms_hist_ret_s.notna(),
            kms_hist_ida_s.notna(),
            kms_1tienda_s.notna(),
        ],
        [
            "KMS Retorno UNIGIS directo",
            "Mediana hist. retorno tienda",
            "Mediana hist. ida CD->Tienda",
            "KMS Total viaje directo (1 tienda)",
        ],
        default="Sin referencia distancia",
    )
    dq_trips.drop(columns=["_dt_ini_cd_tmp", "_dt_sort_ret", "_unit_ret_key"], inplace=True)

    # Clasificar Tipo de Viaje segun cantidad de tiendas planificadas en Id Viaje
    dq_trips["Tipo_Viaje"] = np.select(
        [
            dq_trips["Tiendas_Plan_Viaje"] == 1,
            dq_trips["Tiendas_Plan_Viaje"] == 2,
            dq_trips["Tiendas_Plan_Viaje"] == 3,
            dq_trips["Tiendas_Plan_Viaje"] >= 4,
        ],
        [
            "1 tienda",
            "2 tiendas",
            "3 tiendas",
            "Rutas +3 tiendas",
        ],
        default="Sin tiendas",
    )

    trip_type_lut = dq_trips.set_index("Id Viaje")[["Tiendas_Plan_Viaje", "Tipo_Viaje"]]

    # Subtabla de Paradas en Tienda
    dq_stores = u_clean_num[u_clean_num["Tipo de Zona"] == "Tienda"][
        [
            "Operacion",
            "Fecha_Reparto",
            "Hora Reparto",
            "Mes_Label",
            "Semana_Sort",
            "Semana_Label",
            "Id Viaje",
            "Ref_Clean",
            "Transportista",
            "Dominio",
            "Interno",
            "Tipo de Camion",
            "Tipo_Vehiculo",
            "Satelital",
            "Tienda_Cod",
            "Orden Visita Tienda",
            "Categoria",
            "Inicio Horario Visita Real",
            "Fecha Hora Salida",
            "dt_ini_real",
            "dt_fin_real",
            "prev_dt_fin_real",
            "Tiempo de Estadia",
            "Tiempo en Viaje",
            "KMS Parada_num",
            "Velocidad Real Calculada_num",
            "Cantidad Visitas",
            "dt_apertura_puerta",
            "dt_cierre_puerta",
            "Minutos Apertura y Cierre_num",
            "visita_efectiva",
        ]
    ].copy()
    dq_stores["Tiendas_Plan_Viaje"] = dq_stores["Id Viaje"].map(trip_type_lut["Tiendas_Plan_Viaje"]).fillna(1).astype(int)
    dq_stores["Tipo_Viaje"] = dq_stores["Id Viaje"].map(trip_type_lut["Tipo_Viaje"]).fillna("1 tienda")
    _tkey_s = dq_stores["Tienda_Cod"].fillna("").astype(str).str.strip()
    if not zona_lut.empty:
        for _zcol in ["Localidad", "Provincia", "Region", "CR", "Formato", "Gestion"]:
            dq_stores[_zcol] = _tkey_s.map(zona_lut[_zcol]).fillna("Sin dato")
    else:
        for _zcol in ["Localidad", "Provincia", "Region", "CR", "Formato", "Gestion"]:
            dq_stores[_zcol] = "Sin dato"

    dq_cd_orig = dq_trips[dq_trips["CD_Origen_OK"]].copy()

    # Pre-cálculo inicial de bases limpias por defecto para que el cambio de filtros sea instantáneo (<5 ms)
    # A. Pre-cálculo Estadías limpias por defecto (Solapa 3)
    st_vis_def = dq_stores[dq_stores["visita_efectiva"]].copy()
    if not st_vis_def.empty:
        min_v_def = np.select(
            [
                st_vis_def["Tipo_Viaje"] == "1 tienda",
                st_vis_def["Tipo_Viaje"] == "2 tiendas",
                st_vis_def["Tipo_Viaje"] == "3 tiendas",
            ],
            [15.0, 10.0, 7.0],
            default=5.0,
        )
        is_lej_def = st_vis_def["Categoria"] == "Lejana"
        max_v_def = np.select(
            [
                (st_vis_def["Tipo_Viaje"] == "1 tienda") & (~is_lej_def),
                (st_vis_def["Tipo_Viaje"] == "1 tienda") & is_lej_def,
                (st_vis_def["Tipo_Viaje"] == "2 tiendas") & (~is_lej_def),
                (st_vis_def["Tipo_Viaje"] == "2 tiendas") & is_lej_def,
                (st_vis_def["Tipo_Viaje"] == "3 tiendas") & (~is_lej_def),
                (st_vis_def["Tipo_Viaje"] == "3 tiendas") & is_lej_def,
                (st_vis_def["Tipo_Viaje"] == "Rutas +3 tiendas") & (~is_lej_def),
                (st_vis_def["Tipo_Viaje"] == "Rutas +3 tiendas") & is_lej_def,
            ],
            [240.0, 360.0, 180.0, 300.0, 165.0, 270.0, 150.0, 240.0],
            default=240.0,
        )
        sol_def = (
            st_vis_def["dt_ini_real"].notna()
            & st_vis_def["prev_dt_fin_real"].notna()
            & (st_vis_def["dt_ini_real"] < st_vis_def["prev_dt_fin_real"] - pd.Timedelta(minutes=1))
        )
        ok_st_def = (
            (~(st_vis_def["Tiempo de Estadia"].isna() | (st_vis_def["Tiempo de Estadia"] < min_v_def)))
            & (~(st_vis_def["Tiempo de Estadia"] > max_v_def))
            & (~sol_def)
        )
        st_clean_default = st_vis_def[ok_st_def].copy()
        st_clean_default["Orden_Parada_Grupo"] = np.select(
            [
                st_clean_default["Orden Visita Tienda"] == 1,
                st_clean_default["Orden Visita Tienda"] == 2,
                st_clean_default["Orden Visita Tienda"] == 3,
                st_clean_default["Orden Visita Tienda"] >= 4,
            ],
            ["1ª Tienda", "2ª Tienda", "3ª Tienda", "4ª+ Tienda"],
            default="Sin orden",
        )
    else:
        st_clean_default = st_vis_def

    # B. Pre-cálculo Viajes y Jornadas por defecto (Solapa 5)
    has_sol_s5 = (
        dq_stores["dt_ini_real"].notna()
        & dq_stores["prev_dt_fin_real"].notna()
        & (dq_stores["dt_ini_real"] < dq_stores["prev_dt_fin_real"] - pd.Timedelta(minutes=1))
    )
    st_1ra_viaje = (
        dq_stores[(dq_stores["Orden Visita Tienda"] == 1) & (dq_stores["Tiempo en Viaje"].fillna(0) > 0)]
        .groupby("Id Viaje", as_index=False)["Tiempo en Viaje"]
        .first()
        .rename(columns={"Tiempo en Viaje": "Tiempo_Viaje_1ra_min"})
    )
    st_tt_def = (
        dq_stores.assign(_solape=has_sol_s5)
        .groupby("Id Viaje", as_index=False)
        .agg(
            Ini_Primera_Tienda=("dt_ini_real", "min"),
            Fin_Ultima_Tienda=("dt_fin_real", "max"),
            Suma_Estadia_Tiendas_min=("Tiempo de Estadia", "sum"),
            Min_Estadia_Tienda=("Tiempo de Estadia", "min"),
            Max_Estadia_Tienda=("Tiempo de Estadia", "max"),
            Tiene_Solape=("_solape", "any"),
        )
        .merge(st_1ra_viaje, on="Id Viaje", how="left")
    )
    trips_pre_s5 = dq_trips.merge(st_tt_def, on="Id Viaje", how="left")
    trips_pre_s5["_u_dt_ini_cd"] = pd.to_datetime(trips_pre_s5["Ini_CD_Origen"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    trips_pre_s5["_u_dt_fin_cd"] = pd.to_datetime(trips_pre_s5["Fin_CD_Origen"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    trips_pre_s5["_u_est_cd"] = pd.to_numeric(trips_pre_s5["Estadia_CD_Origen"], errors="coerce")
    if not sial_lut.empty:
        trips_pre_s5 = trips_pre_s5.merge(
            sial_lut[["Ref_Clean", "SIAL_dt_ini", "SIAL_dt_fin", "SIAL_Estadia_min"]],
            on="Ref_Clean",
            how="left",
        )
    else:
        trips_pre_s5["SIAL_dt_ini"] = pd.NaT
        trips_pre_s5["SIAL_dt_fin"] = pd.NaT
        trips_pre_s5["SIAL_Estadia_min"] = np.nan

    _sial_ok_s5 = (
        trips_pre_s5["SIAL_Estadia_min"].notna()
        & (trips_pre_s5["SIAL_Estadia_min"] >= 15.0)
        & (trips_pre_s5["SIAL_Estadia_min"] <= 480.0)
        & trips_pre_s5["SIAL_dt_ini"].notna()
        & trips_pre_s5["SIAL_dt_fin"].notna()
        & (
            trips_pre_s5["Ini_Primera_Tienda"].isna()
            | (trips_pre_s5["SIAL_dt_fin"] <= trips_pre_s5["Ini_Primera_Tienda"] + pd.Timedelta(minutes=1))
        )
    )
    trips_pre_s5["Fuente_CD_S5"] = np.where(
        _sial_ok_s5,
        "SIAL",
        np.where(trips_pre_s5["CD_Origen_OK"], "UNIGIS", "Sin dato"),
    )
    trips_pre_s5["CD_Origen_OK"] = _sial_ok_s5 | trips_pre_s5["CD_Origen_OK"]
    trips_pre_s5["dt_ini_cd"] = pd.to_datetime(
        np.where(_sial_ok_s5, trips_pre_s5["SIAL_dt_ini"], trips_pre_s5["_u_dt_ini_cd"]),
        errors="coerce",
    )
    trips_pre_s5["dt_fin_cd"] = pd.to_datetime(
        np.where(_sial_ok_s5, trips_pre_s5["SIAL_dt_fin"], trips_pre_s5["_u_dt_fin_cd"]),
        errors="coerce",
    )
    trips_pre_s5["Estadia_CD_Origen"] = np.where(
        _sial_ok_s5,
        trips_pre_s5["SIAL_Estadia_min"],
        trips_pre_s5["_u_est_cd"],
    )
    trips_pre_s5.drop(columns=["_u_dt_ini_cd", "_u_dt_fin_cd", "_u_est_cd", "SIAL_dt_ini", "SIAL_dt_fin", "SIAL_Estadia_min"], inplace=True)
    ic_pre = _clean_int_str(trips_pre_s5["Interno"]).fillna(trips_pre_s5["Interno"].fillna("").astype(str).str.strip())
    dom_pre = trips_pre_s5["Dominio"].fillna("S/D").astype(str).str.strip().str.upper()
    trips_pre_s5["Interno_Clean"] = np.where(ic_pre.isin(["", "0", "S/D", "NAN", "None"]), "S/D (" + dom_pre + ")", ic_pre)
    trips_pre_s5["Dominio_Clean"] = trips_pre_s5["Dominio"].fillna("").astype(str).str.strip().str.upper().str.replace(" ", "", regex=False)
    trips_pre_s5["Dominio_Valido"] = (~trips_pre_s5["Dominio_Clean"].isin(["", "SINDOMINIO", "XXX000", "XXXXXX", "NAN"])) & (~trips_pre_s5["Dominio_Clean"].str.startswith("XXX"))
    _cat_norm_s5 = trips_pre_s5["Categoria"].fillna("").astype(str).str.strip().str.upper()
    _kms_tot_s5 = pd.to_numeric(trips_pre_s5["KMS_Total"], errors="coerce").fillna(0.0)
    _is_lej_bool = (_cat_norm_s5 == "LEJANA") | (_kms_tot_s5 > 100.0)
    trips_pre_s5["Categoria"] = np.where(_is_lej_bool, "Lejana", "Cercana")
    trips_pre_s5["_is_lejana"] = _is_lej_bool.astype(int)

    def _compact_df(df_x: pd.DataFrame) -> pd.DataFrame:
        for c in df_x.columns:
            if pd.api.types.is_float_dtype(df_x[c]):
                df_x[c] = df_x[c].astype("float32")
            elif df_x[c].dtype == "int64":
                df_x[c] = df_x[c].astype("int32")
        return df_x

    master_trips = _compact_df(master_trips)
    stores_gps = _compact_df(stores_gps)
    dq_stores = _compact_df(dq_stores)
    dq_cd_orig = _compact_df(dq_cd_orig)
    dq_trips = _compact_df(dq_trips)
    trips_pre_s5 = _compact_df(trips_pre_s5)
    audit_raw_u = _compact_df(audit_raw_u)

    del df_a_raw, df_u_raw, df_a, df_u, u_valid, u_invalid, u_clean_num, st_clean_default, u_audit_all
    gc.collect()

    meta_filters = {
        "all_months": sorted([m for m in master_trips["Mes_Label"].unique() if m != "Sin fecha"]),
        "weeks_map": (
            master_trips[master_trips["Semana_Label"] != "Sin semana"][["Mes_Label", "Semana_Sort", "Semana_Label"]]
            .drop_duplicates()
            .sort_values("Semana_Sort")
        ),
        "min_date": master_trips["Fecha_Base"].dropna().min().date(),
        "max_date": master_trips["Fecha_Base"].dropna().max().date(),
        "all_ops": sorted(master_trips["Operacion"].dropna().unique().tolist()),
        "all_trans": sorted(master_trips["Transportista"].dropna().unique().tolist()),
    }

    _res_dict = {
        "master_trips": master_trips,
        "dup_detail": dup_detail,
        "invalid_detail": invalid_detail,
        "stores_gps": stores_gps,
        "dq_stores": dq_stores,
        "dq_cd_orig": dq_cd_orig,
        "dq_trips": dq_trips,
        "trips_pre_s5": trips_pre_s5,
        "audit_raw_u": audit_raw_u,
        "sial_lut": sial_lut,
        "meta_filters": meta_filters,
    }
    if HAS_PARQUET:
        try:
            os.makedirs(_sig_dir, exist_ok=True)
            for _dk in _df_keys:
                _res_dict[_dk].to_parquet(os.path.join(_sig_dir, f"{_dk}.parquet"), index=False)
            meta_filters["weeks_map"].to_parquet(os.path.join(_sig_dir, "weeks_map.parquet"), index=False)
            with open(_manifest_p, "w", encoding="utf-8") as _mf:
                json.dump(
                    {
                        "all_months": meta_filters["all_months"],
                        "min_date": str(meta_filters["min_date"]),
                        "max_date": str(meta_filters["max_date"]),
                        "all_ops": [int(x) if hasattr(x, "item") else x for x in meta_filters["all_ops"]],
                        "all_trans": meta_filters["all_trans"],
                    },
                    _mf,
                )
        except Exception:
            pass
    return _res_dict



def _add_clean_box_traces(
    fig: go.Figure,
    x_labels: list,
    series_list: list[pd.Series],
    colors: list[str],
    unit_suffix: str,
    use_tukey: bool = True,
    group_name: str = "",
    show_legend: bool = False,
    exclude_outliers: bool = False,
    group_idx: int = 0,
    n_groups: int = 1,
    cat_order_ref: list | None = None,
) -> tuple[float | None, float | None]:
    """Dibuja cajas limpias con bigotes Tukey (Q1/Q3 ± 1.5·IQR), puntos atípicos (outliers),
    marcador rombo rojo P90 y 1 sola tarjeta en español al apoyar el mouse.
    Si `exclude_outliers=True`, oculta los atípicos y devuelve los límites de los bigotes para hacer zoom en la caja."""
    w_min_all, w_max_all = [], []

    def _build_card(hi_w: float, p90_v: float, q3_v: float, mean_v: float, med_v: float, q1_v: float, lo_w: float, n_cnt: int, n_out: int) -> str:
        header = f"<b>{group_name}</b> (n={n_cnt:,})<br>" if (show_legend and group_name) else f"<b>Muestra: n={n_cnt:,}</b><br>"
        out_line = (
            f"Atípicos ocultos: <b>{n_out:,}</b><br>"
            if (n_out > 0 and exclude_outliers)
            else (f"Atípicos (outliers): <b>{n_out:,}</b><br>" if n_out > 0 else "")
        )
        return (
            f"{header}"
            f"Bigote Máximo: <b>{hi_w:.1f} {unit_suffix}</b><br>"
            f"Percentil 90 (P90): <b>{p90_v:.1f} {unit_suffix}</b><br>"
            f"Q3 (75%): <b>{q3_v:.1f} {unit_suffix}</b><br>"
            f"Media: <b>{mean_v:.1f} {unit_suffix}</b><br>"
            f"Mediana (50%): <b>{med_v:.1f} {unit_suffix}</b><br>"
            f"Q1 (25%): <b>{q1_v:.1f} {unit_suffix}</b><br>"
            f"Bigote Mínimo: <b>{lo_w:.1f} {unit_suffix}</b><br>"
            f"{out_line}"
        )

    def _sample_outliers(s_out: pd.Series, max_pts: int = 150) -> np.ndarray:
        vals_u = np.round(s_out.values, 1)
        if len(vals_u) <= max_pts:
            return vals_u
        qs = np.linspace(0, 100, max_pts)
        return np.round(np.percentile(vals_u, qs), 1)

    if show_legend and group_name:
        x_valid, lf_l, q1_l, med_l, q3_l, uf_l, mean_l, spans_l, cards_l = [], [], [], [], [], [], [], [], []
        out_gx, out_gy, p90_gx, p90_gy = [], [], [], []
        cat_to_idx = {c: i for i, c in enumerate(cat_order_ref)} if cat_order_ref else {}
        # Desplazamiento horizontal exacto para alinear outliers y P90 con cada sub-caja agrupada
        step_g = (1.0 - 0.18) / max(1, n_groups)
        x_offset = (group_idx - (n_groups - 1) / 2.0) * step_g

        for x_lbl, vals in zip(x_labels, series_list):
            s = vals.dropna()
            if len(s) == 0:
                continue
            q1_v, med_v, q3_v, p90_v = np.percentile(s, [25, 50, 75, 90])
            mean_v = float(s.mean())
            if use_tukey:
                iqr = q3_v - q1_v
                lo_w = max(float(s.min()), float(q1_v - 1.5 * iqr))
                hi_w = min(float(s.max()), float(q3_v + 1.5 * iqr))
                s_outliers = s[(s < lo_w) | (s > hi_w)]
                n_out = int(len(s_outliers))
            else:
                lo_w = float(s.min())
                hi_w = float(s.max())
                s_outliers = pd.Series(dtype=float)
                n_out = 0

            w_min_all.append(lo_w)
            w_max_all.append(hi_w)
            x_valid.append(x_lbl)
            lf_l.append(round(lo_w, 1))
            q1_l.append(round(q1_v, 1))
            med_l.append(round(med_v, 1))
            q3_l.append(round(q3_v, 1))
            uf_l.append(round(hi_w, 1))
            mean_l.append(round(mean_v, 1))
            spans_l.append(max(0.2, round(hi_w - lo_w, 1)))
            cards_l.append(_build_card(hi_w, p90_v, q3_v, mean_v, med_v, q1_v, lo_w, len(s), n_out))

            if x_lbl in cat_to_idx:
                x_num_pos = cat_to_idx[x_lbl] + x_offset
                if not exclude_outliers:
                    p90_gx.append(x_num_pos)
                    p90_gy.append(round(p90_v, 1))
                    if n_out > 0:
                        pts_y = _sample_outliers(s_outliers, max_pts=100)
                        out_gx.extend([x_num_pos] * len(pts_y))
                        out_gy.extend(pts_y.tolist())
                elif p90_v <= hi_w:
                    p90_gx.append(x_num_pos)
                    p90_gy.append(round(p90_v, 1))

        if not x_valid:
            return None, None
        col_hex = colors[0]
        fig.add_trace(
            go.Box(
                x=x_valid,
                lowerfence=lf_l,
                q1=q1_l,
                median=med_l,
                q3=q3_l,
                upperfence=uf_l,
                mean=mean_l,
                boxpoints=False,
                name=group_name,
                legendgroup=group_name,
                offsetgroup=group_name,
                showlegend=True,
                marker_color=col_hex,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Bar(
                x=x_valid,
                y=spans_l,
                base=lf_l,
                name=group_name,
                legendgroup=group_name,
                offsetgroup=group_name,
                showlegend=False,
                marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
                customdata=cards_l,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
        if out_gx and not exclude_outliers:
            fig.add_trace(
                go.Scatter(
                    x=out_gx,
                    y=out_gy,
                    xaxis="x2",
                    mode="markers",
                    name="Atípicos (Outliers)",
                    legendgroup="outliers_grp",
                    showlegend=(group_idx == 0),
                    marker=dict(symbol="circle-open", size=4.5, color=col_hex, opacity=0.60, line=dict(width=1.1)),
                    hovertemplate=f"<b>{group_name}</b><br>Valor atípico: <b>%{{y:.1f}} {unit_suffix}</b><extra></extra>",
                )
            )
        if p90_gx:
            fig.add_trace(
                go.Scatter(
                    x=p90_gx,
                    y=p90_gy,
                    xaxis="x2",
                    mode="markers",
                    name="P90 (Percentil 90)",
                    legendgroup="p90_grp",
                    showlegend=(group_idx == 0),
                    marker=dict(symbol="diamond", size=7, color="#dc2626", line=dict(width=1, color="#ffffff")),
                    hoverinfo="skip",
                )
            )
        return (min(w_min_all) if w_min_all else None), (max(w_max_all) if w_max_all else None)

    # Caso sin sub-corte: 1 caja por posición X + puntos atípicos (outliers) + rombo P90
    p90_x, p90_y = [], []
    out_x_all, out_y_all, out_col_all = [], [], []
    for idx_b, (x_lbl, vals) in enumerate(zip(x_labels, series_list)):
        s = vals.dropna()
        if len(s) == 0:
            continue
        q1_v, med_v, q3_v, p90_v = np.percentile(s, [25, 50, 75, 90])
        mean_v = float(s.mean())
        if use_tukey:
            iqr = q3_v - q1_v
            lo_w = max(float(s.min()), float(q1_v - 1.5 * iqr))
            hi_w = min(float(s.max()), float(q3_v + 1.5 * iqr))
            s_outliers = s[(s < lo_w) | (s > hi_w)]
            n_out = int(len(s_outliers))
        else:
            lo_w = float(s.min())
            hi_w = float(s.max())
            s_outliers = pd.Series(dtype=float)
            n_out = 0

        w_min_all.append(lo_w)
        w_max_all.append(hi_w)
        col_hex = colors[idx_b % len(colors)]
        card_txt = _build_card(hi_w, p90_v, q3_v, mean_v, med_v, q1_v, lo_w, len(s), n_out)

        if not exclude_outliers or p90_v <= hi_w:
            p90_x.append(x_lbl)
            p90_y.append(round(p90_v, 1))

        if n_out > 0 and not exclude_outliers:
            pts_y = _sample_outliers(s_outliers)
            out_x_all.extend([x_lbl] * len(pts_y))
            out_y_all.extend(pts_y.tolist())
            out_col_all.extend([col_hex] * len(pts_y))

        fig.add_trace(
            go.Box(
                x=[x_lbl],
                lowerfence=[round(lo_w, 1)],
                q1=[round(q1_v, 1)],
                median=[round(med_v, 1)],
                q3=[round(q3_v, 1)],
                upperfence=[round(hi_w, 1)],
                mean=[round(mean_v, 1)],
                boxpoints=False,
                width=0.52,
                name="",
                showlegend=False,
                marker_color=col_hex,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Bar(
                x=[x_lbl],
                y=[max(0.2, round(hi_w - lo_w, 1))],
                base=[round(lo_w, 1)],
                width=0.52,
                name="",
                showlegend=False,
                marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
                customdata=[card_txt],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    if out_x_all and not exclude_outliers:
        fig.add_trace(
            go.Scatter(
                x=out_x_all,
                y=out_y_all,
                mode="markers",
                name="Atípicos (Outliers)",
                showlegend=True,
                marker=dict(
                    symbol="circle-open",
                    size=5,
                    color=out_col_all,
                    opacity=0.65,
                    line=dict(width=1.2),
                ),
                hovertemplate=f"<b>%{{x}}</b><br>Valor atípico: <b>%{{y:.1f}} {unit_suffix}</b><extra></extra>",
            )
        )
    if p90_x:
        fig.add_trace(
            go.Scatter(
                x=p90_x,
                y=p90_y,
                mode="markers",
                name="P90 (Percentil 90)",
                showlegend=True,
                marker=dict(symbol="diamond", size=8, color="#dc2626", line=dict(width=1, color="#ffffff")),
                hoverinfo="skip",
            )
        )
    return (min(w_min_all) if w_min_all else None), (max(w_max_all) if w_max_all else None)


@st.cache_data(show_spinner=False, max_entries=8)
def _build_grouped_boxplot_cached(
    df_clean: pd.DataFrame,
    df_tot: pd.DataFrame | None,
    val_col: str,
    dim_col: str,
    sub_col: str | None,
    unit_suffix: str,
    y_title: str,
    use_tukey: bool,
    chart_title: str | None = None,
    y_range: tuple | None = None,
    y_dtick: float | None = None,
    fixed_dim_order: tuple | None = None,
    fixed_sub_order: tuple | None = None,
    compute_summary_table: bool = False,
    nice_dim_name: str = "",
    summary_mode: str = "estadias",
    exclude_outliers: bool = False,
):
    """Construye y cachea en RAM (hasta 128 combinaciones) la figura Plotly y su tabla resumen."""
    if df_clean.empty:
        return go.Figure(), pd.DataFrame()

    is_temp = dim_col in {"Evol_Mes", "Evol_Semana", "Evol_Dia"}
    if fixed_dim_order is not None:
        cat_order = [c for c in fixed_dim_order if c in df_clean[dim_col].unique()]
    elif dim_col in {"Evol_Mes", "Evol_Dia"} and "_p_sort" in df_clean.columns:
        cat_order = df_clean[["_p_sort", dim_col]].drop_duplicates().sort_values("_p_sort")[dim_col].tolist()
    elif dim_col == "Evol_Semana" and "Semana_Sort" in df_clean.columns:
        cat_order = df_clean[["Semana_Sort", dim_col]].drop_duplicates().sort_values("Semana_Sort")[dim_col].tolist()
    elif dim_col == "Operacion":
        cat_order = sorted(df_clean[dim_col].unique().tolist())
    else:
        cat_order = (
            df_clean.groupby(dim_col)[val_col]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )

    fig = go.Figure()
    palette = ["#1d4ed8", "#d97706", "#16a34a", "#7c3aed", "#dc2626", "#0891b2", "#475569"]
    whisker_mins, whisker_maxs = [], []

    if sub_col is None:
        x_lbls, s_list, c_list = [], [], []
        for idx_c, cv in enumerate(cat_order):
            vals = df_clean[df_clean[dim_col] == cv][val_col].dropna()
            if len(vals) == 0:
                continue
            x_lbls.append(f"{cv}<br>(n={len(vals):,})" if is_temp else f"{cv} (n={len(vals):,})")
            s_list.append(vals)
            c_list.append("#1d4ed8" if is_temp else palette[idx_c % len(palette)])
        w_lo, w_hi = _add_clean_box_traces(
            fig,
            x_lbls,
            s_list,
            c_list,
            unit_suffix=unit_suffix,
            use_tukey=use_tukey,
            show_legend=False,
            exclude_outliers=exclude_outliers,
        )
        if w_lo is not None:
            whisker_mins.append(w_lo)
        if w_hi is not None:
            whisker_maxs.append(w_hi)
        fig.update_layout(barmode="overlay", showlegend=True)
    else:
        if fixed_sub_order is not None:
            sub_vals = [s for s in fixed_sub_order if s in df_clean[sub_col].unique()]
        elif sub_col == "Tipo_Viaje":
            sub_vals = [s for s in ("1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas") if s in df_clean[sub_col].unique()]
        elif sub_col == "Vueltas_Label":
            sub_vals = [s for s in ("1 Vuelta", "2 Vueltas", "3 Vueltas") if s in df_clean[sub_col].unique()]
        elif sub_col == "Rotacion_Vuelta":
            sub_vals = [s for s in ("Rotación 1", "Rotación 2+") if s in df_clean[sub_col].unique()]
        else:
            sub_vals = sorted(df_clean[sub_col].unique().tolist())
        for idx_s, sv in enumerate(sub_vals):
            sub_df = df_clean[df_clean[sub_col] == sv]
            xc, ser_sub = [], []
            for cv in cat_order:
                v_sub = sub_df[sub_df[dim_col] == cv][val_col].dropna()
                if len(v_sub) == 0:
                    continue
                xc.append(cv)
                ser_sub.append(v_sub)
            w_lo, w_hi = _add_clean_box_traces(
                fig,
                xc,
                ser_sub,
                [palette[idx_s % len(palette)]],
                unit_suffix=unit_suffix,
                use_tukey=use_tukey,
                group_name=sv,
                show_legend=True,
                exclude_outliers=exclude_outliers,
                group_idx=idx_s,
                n_groups=len(sub_vals),
                cat_order_ref=cat_order,
            )
            if w_lo is not None:
                whisker_mins.append(w_lo)
            if w_hi is not None:
                whisker_maxs.append(w_hi)
        fig.update_layout(
            boxmode="group",
            barmode="group",
            xaxis=dict(categoryorder="array", categoryarray=cat_order),
            xaxis2=dict(
                overlaying="x",
                range=[-0.5, len(cat_order) - 0.5],
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                fixedrange=True,
            ),
            showlegend=True,
        )

    yaxis_cfg = dict(title=y_title)
    if exclude_outliers and whisker_maxs:
        lo_bound = min(whisker_mins) if whisker_mins else 0.0
        hi_bound = max(whisker_maxs)
        pad_y = max(1.0, (hi_bound - lo_bound) * 0.12)
        yaxis_cfg["range"] = [max(0.0, lo_bound - pad_y * 0.4), hi_bound + pad_y]
        yaxis_cfg["zeroline"] = True
        yaxis_cfg["zerolinecolor"] = "#cbd5e1"
    else:
        if y_range is not None:
            yaxis_cfg["range"] = list(y_range)
            yaxis_cfg["zeroline"] = True
            yaxis_cfg["zerolinecolor"] = "#cbd5e1"
        if y_dtick is not None:
            yaxis_cfg["dtick"] = y_dtick

    fig.update_layout(
        title=chart_title if chart_title else None,
        boxgap=0.18,
        boxgroupgap=0.10,
        bargap=0.18,
        bargroupgap=0.10,
        height=420,
        margin=dict(l=20, r=20, t=42 if chart_title else 35, b=20),
        yaxis=yaxis_cfg,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, traceorder="normal"),
        xaxis=dict(tickangle=-35 if len(cat_order) > 12 else 0),
        hovermode="closest",
    )

    df_res = pd.DataFrame()
    if compute_summary_table:
        grp_cols = [dim_col] if sub_col is None else [dim_col, sub_col]
        tot_map = df_tot.groupby(grp_cols).size().to_dict() if df_tot is not None else {}
        rows = []
        for keys, grp in df_clean.groupby(grp_cols):
            if not isinstance(keys, tuple):
                keys = (keys,)
            lk = keys[0] if len(keys) == 1 else keys
            n_tot = int(tot_map.get(lk, len(grp)))
            n_ok = int(len(grp))
            pct_rep = round((n_ok / n_tot * 100), 1) if n_tot > 0 else 100.0
            s_val = grp[val_col]
            rd = {nice_dim_name: keys[0]}
            if sub_col is not None:
                rd[sub_col] = keys[1]

            if summary_mode == "estadias":
                rd.update(
                    {
                        "Tiendas Totales": n_tot,
                        "Tiendas Limpias": n_ok,
                        "% Represent.": pct_rep,
                        "P25 (min)": round(float(np.percentile(s_val, 25)), 0),
                        "Mediana (min)": round(float(s_val.median()), 0),
                        "P75 (min)": round(float(np.percentile(s_val, 75)), 0),
                        "P90 (min)": round(float(np.percentile(s_val, 90)), 0),
                        "Media (min)": round(float(s_val.mean()), 1),
                    }
                )
            elif summary_mode == "viajes":
                rd.update(
                    {
                        "Viajes Totales": n_tot,
                        "Viajes OK": n_ok,
                        "% Represent.": pct_rep,
                        "Mediana KMS": round(float(grp["KMS_Total"].median()), 1),
                        "Med. Estadía CD (hs)": round(float(grp["Tiempo_CD_hs"].median()), 2),
                        "Med. Tiempo en Viaje (hs)": round(float(grp["Tiempo_Ruta_hs"].median()), 2),
                        "Med. Estadía Tiendas (hs)": round(float(grp["Tiempo_Tiendas_hs"].median()), 2),
                        "P25 Duración Total (hs)": round(float(np.percentile(s_val, 25)), 2),
                        "Mediana Duración Total (hs)": round(float(s_val.median()), 2),
                        "P75 Duración Total (hs)": round(float(np.percentile(s_val, 75)), 2),
                        "P90 Duración Total (hs)": round(float(np.percentile(s_val, 90)), 2),
                    }
                )
            rows.append(rd)
        df_res = pd.DataFrame(rows)
        if not df_res.empty and nice_dim_name in df_res.columns:
            df_res["_ord"] = df_res[nice_dim_name].map({v: i for i, v in enumerate(cat_order)})
            df_res = df_res.sort_values("_ord").drop(columns=["_ord"])

    return fig, df_res


def _build_faceted_category_boxplot(
    df_clean: pd.DataFrame,
    val_col: str,
    dim_col: str,
    unit_suffix: str,
    y_title: str,
    use_tukey: bool = True,
    fixed_dim_order: tuple | None = None,
    exclude_outliers: bool = False,
) -> go.Figure:
    """Dibuja 2 paneles lado a lado (Cercana a la izquierda y Lejana a la derecha), cada uno con su
    propio eje Y independiente para que las rutas Cercanas no queden aplastadas por la escala de las Lejanas."""
    if df_clean.empty:
        return go.Figure()

    is_temp = dim_col in {"Evol_Mes", "Evol_Semana", "Evol_Dia"}
    if fixed_dim_order is not None:
        cat_order = [c for c in fixed_dim_order if c in df_clean[dim_col].unique()]
    elif dim_col in {"Evol_Mes", "Evol_Dia"} and "_p_sort" in df_clean.columns:
        cat_order = df_clean[["_p_sort", dim_col]].drop_duplicates().sort_values("_p_sort")[dim_col].tolist()
    elif dim_col == "Evol_Semana" and "Semana_Sort" in df_clean.columns:
        cat_order = df_clean[["Semana_Sort", dim_col]].drop_duplicates().sort_values("Semana_Sort")[dim_col].tolist()
    elif dim_col == "Operacion":
        cat_order = sorted(df_clean[dim_col].unique().tolist())
    else:
        cat_order = (
            df_clean.groupby(dim_col)[val_col]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("🔵 Ruta Cercana", "🟠 Ruta Lejana"),
        horizontal_spacing=0.09,
    )

    for col_idx, (cat_name, col_hex) in enumerate([("Cercana", "#1d4ed8"), ("Lejana", "#d97706")], start=1):
        sub_c = df_clean[df_clean["Categoria"] == cat_name]
        w_mins, w_maxs = [], []
        p90_x, p90_y = [], []
        out_x, out_y = [], []

        for cv in cat_order:
            s = sub_c[sub_c[dim_col] == cv][val_col].dropna()
            if len(s) == 0:
                continue
            q1_v, med_v, q3_v, p90_v = np.percentile(s, [25, 50, 75, 90])
            mean_v = float(s.mean())
            if use_tukey:
                iqr = q3_v - q1_v
                lo_w = max(float(s.min()), float(q1_v - 1.5 * iqr))
                hi_w = min(float(s.max()), float(q3_v + 1.5 * iqr))
                s_out = s[(s < lo_w) | (s > hi_w)]
                n_out = int(len(s_out))
            else:
                lo_w = float(s.min())
                hi_w = float(s.max())
                s_out = pd.Series(dtype=float)
                n_out = 0

            w_mins.append(lo_w)
            w_maxs.append(hi_w)
            x_lbl = f"{cv}<br>(n={len(s):,})" if is_temp else f"{cv} (n={len(s):,})"
            out_line = (
                f"Atípicos ocultos: <b>{n_out:,}</b><br>"
                if (n_out > 0 and exclude_outliers)
                else (f"Atípicos (outliers): <b>{n_out:,}</b><br>" if n_out > 0 else "")
            )
            card_txt = (
                f"<b>{cat_name} — {cv}</b> (n={len(s):,})<br>"
                f"Bigote Máximo: <b>{hi_w:.1f} {unit_suffix}</b><br>"
                f"Percentil 90 (P90): <b>{p90_v:.1f} {unit_suffix}</b><br>"
                f"Q3 (75%): <b>{q3_v:.1f} {unit_suffix}</b><br>"
                f"Media: <b>{mean_v:.1f} {unit_suffix}</b><br>"
                f"Mediana (50%): <b>{med_v:.1f} {unit_suffix}</b><br>"
                f"Q1 (25%): <b>{q1_v:.1f} {unit_suffix}</b><br>"
                f"Bigote Mínimo: <b>{lo_w:.1f} {unit_suffix}</b><br>"
                f"{out_line}"
            )

            if not exclude_outliers or p90_v <= hi_w:
                p90_x.append(x_lbl)
                p90_y.append(round(p90_v, 1))
            if n_out > 0 and not exclude_outliers:
                vals_u = np.round(s_out.values, 1)
                pts_y = vals_u if len(vals_u) <= 120 else np.round(np.percentile(vals_u, np.linspace(0, 100, 120)), 1)
                out_x.extend([x_lbl] * len(pts_y))
                out_y.extend(pts_y.tolist())

            fig.add_trace(
                go.Box(
                    x=[x_lbl],
                    lowerfence=[round(lo_w, 1)],
                    q1=[round(q1_v, 1)],
                    median=[round(med_v, 1)],
                    q3=[round(q3_v, 1)],
                    upperfence=[round(hi_w, 1)],
                    mean=[round(mean_v, 1)],
                    boxpoints=False,
                    width=0.52,
                    name=cat_name,
                    showlegend=False,
                    marker_color=col_hex,
                    hoverinfo="skip",
                ),
                row=1,
                col=col_idx,
            )
            fig.add_trace(
                go.Bar(
                    x=[x_lbl],
                    y=[max(0.2, round(hi_w - lo_w, 1))],
                    base=[round(lo_w, 1)],
                    width=0.52,
                    name=cat_name,
                    showlegend=False,
                    marker=dict(color="rgba(0,0,0,0)", line=dict(width=0)),
                    customdata=[card_txt],
                    hovertemplate="%{customdata}<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )

        if out_x and not exclude_outliers:
            fig.add_trace(
                go.Scatter(
                    x=out_x,
                    y=out_y,
                    mode="markers",
                    name="Atípicos (Outliers)",
                    legendgroup="outliers_fac",
                    showlegend=(col_idx == 1),
                    marker=dict(symbol="circle-open", size=4.8, color="#475569", opacity=0.60, line=dict(width=1.1)),
                    hovertemplate=f"<b>%{{x}}</b><br>Valor atípico: <b>%{{y:.1f}} {unit_suffix}</b><extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
        if p90_x:
            fig.add_trace(
                go.Scatter(
                    x=p90_x,
                    y=p90_y,
                    mode="markers",
                    name="P90 (Percentil 90)",
                    legendgroup="p90_fac",
                    showlegend=(col_idx == 1),
                    marker=dict(symbol="diamond", size=7.5, color="#dc2626", line=dict(width=1, color="#ffffff")),
                    hoverinfo="skip",
                ),
                row=1,
                col=col_idx,
            )

        if exclude_outliers and w_maxs:
            lo_b = min(w_mins) if w_mins else 0.0
            hi_b = max(w_maxs)
            pad_y = max(0.5, (hi_b - lo_b) * 0.12)
            fig.update_yaxes(range=[max(0.0, lo_b - pad_y * 0.4), hi_b + pad_y], row=1, col=col_idx)

    fig.update_yaxes(title_text=y_title, row=1, col=1)
    fig.update_yaxes(title_text=y_title, row=1, col=2)
    fig.update_layout(
        barmode="overlay",
        height=430,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        hovermode="closest",
    )
    return fig



def _render_searchable_dataframe(
    df: pd.DataFrame,
    key: str,
    placeholder: str = "",
    column_config: dict | None = None,
):
    st.dataframe(df, use_container_width=True, hide_index=True, column_config=column_config)


def build_audit_excel(df_gap, df_solo_tms, df_store_diff, df_dup, df_inv) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_gap.to_excel(writer, sheet_name="1_Viajes_Solo_WMS_Gap", index=False)
        df_solo_tms.to_excel(writer, sheet_name="2_Viajes_Solo_TMS", index=False)
        df_store_diff.to_excel(writer, sheet_name="3_Diferencias_Tiendas", index=False)
        df_dup.to_excel(writer, sheet_name="4_Alerta_Ref_Duplicadas", index=False)
        df_inv.to_excel(writer, sheet_name="5_Alerta_Ref_Invalidas", index=False)
        for ws in writer.sheets.values():
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_gps_audit_excel(df_geo, df_fleet, df_sin_coord, df_raw_fails, df_cd_sin_dato=None) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_geo.to_excel(writer, sheet_name="1_Tiendas_Geocerca", index=False)
        df_fleet.to_excel(writer, sheet_name="2_Unidades_Viajes_Ciegos", index=False)
        df_sin_coord.to_excel(writer, sheet_name="3_Tiendas_Sin_Coordenadas", index=False)
        df_raw_fails.to_excel(writer, sheet_name="4_Detalle_Paradas_Sin_GPS", index=False)
        if df_cd_sin_dato is not None:
            df_cd_sin_dato.to_excel(writer, sheet_name="5_CD_Origen_Sin_Dato", index=False)
        for ws in writer.sheets.values():
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_estadias_excel(df_seg, df_rank, df_clean_st) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_seg.to_excel(writer, sheet_name="1_Resumen_Segmentos", index=False)
        df_rank.to_excel(writer, sheet_name="2_Ranking_Tiendas", index=False)
        df_clean_st.to_excel(writer, sheet_name="3_Base_Limpia_Estadias", index=False)
        for ws in writer.sheets.values():
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_camiones_excel(df_vp, df_vs, df_vr, df_vr_u, df_mat_est, df_rank_int, df_tramos_clean) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_vp.to_excel(writer, sheet_name="1_Vel_Entre_Tiendas", index=False)
        df_vs.to_excel(writer, sheet_name="2_Vel_Deposito_Salida", index=False)
        df_vr.to_excel(writer, sheet_name="3_Vel_Retorno_Real_2V", index=False)
        df_vr_u.to_excel(writer, sheet_name="4_Vel_Retorno_UNIGIS", index=False)
        df_mat_est.to_excel(writer, sheet_name="5_Estadias_CD_x_Camion", index=False)
        df_rank_int.to_excel(writer, sheet_name="6_Ranking_Internos", index=False)
        df_tramos_clean.to_excel(writer, sheet_name="7_Base_Limpia_Tramos", index=False)
        for ws in writer.sheets.values():
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
    return output.getvalue()


def build_viajes_jornadas_excel(df_v_res, df_j_res, df_v_clean, df_j_clean, df_j_excl) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_v_res.to_excel(writer, sheet_name="1_Resumen_Viajes", index=False)
        df_j_res.to_excel(writer, sheet_name="2_Resumen_Jornadas", index=False)
        df_v_clean.to_excel(writer, sheet_name="3_Base_Limpia_Viajes_OK", index=False)
        df_j_clean.to_excel(writer, sheet_name="4_Base_Limpia_Jornadas", index=False)
        df_j_excl.to_excel(writer, sheet_name="5_Jornadas_Excluidas_Audit", index=False)
        for ws in writer.sheets.values():
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.auto_filter.ref = ws.dimensions
    return output.getvalue()



@st.cache_data(show_spinner=False, max_entries=8)
def _clean_estadias_cached(
    df_in: pd.DataFrame,
    min_est_directo: int,
    min_est_comp: int,
    min_est_rutas: int,
    min_min100b_phys: float,
    max_est_cerc: int,
    max_est_lej: int,
    excl_solape_s3: bool,
):
    st_all_vis = df_in[df_in["visita_efectiva"]].copy()
    if st_all_vis.empty:
        return st_all_vis, {"corta": 0, "phys": 0, "larga": 0, "solape": 0, "tot": 0, "plan_tot": int(len(df_in))}

    min_est_vec_s3 = np.select(
        [
            st_all_vis["Tipo_Viaje"] == "1 tienda",
            st_all_vis["Tipo_Viaje"] == "2 tiendas",
            st_all_vis["Tipo_Viaje"] == "3 tiendas",
        ],
        [float(min_est_directo), float(min_est_comp), round((float(min_est_comp) + float(min_est_rutas)) / 2.0, 1)],
        default=float(min_est_rutas),
    )

    is_lej_s3 = st_all_vis["Categoria"] == "Lejana"
    max_est_vec_s3 = np.select(
        [
            (st_all_vis["Tipo_Viaje"] == "1 tienda") & (~is_lej_s3),
            (st_all_vis["Tipo_Viaje"] == "1 tienda") & is_lej_s3,
            (st_all_vis["Tipo_Viaje"] == "2 tiendas") & (~is_lej_s3),
            (st_all_vis["Tipo_Viaje"] == "2 tiendas") & is_lej_s3,
            (st_all_vis["Tipo_Viaje"] == "3 tiendas") & (~is_lej_s3),
            (st_all_vis["Tipo_Viaje"] == "3 tiendas") & is_lej_s3,
            (st_all_vis["Tipo_Viaje"] == "Rutas +3 tiendas") & (~is_lej_s3),
            (st_all_vis["Tipo_Viaje"] == "Rutas +3 tiendas") & is_lej_s3,
        ],
        [
            float(max_est_cerc),
            float(max_est_lej),
            round(float(max_est_cerc) * 0.75, 0),
            round(float(max_est_lej) * 0.8333, 0),
            round(float(max_est_cerc) * 0.6875, 0),
            round(float(max_est_lej) * 0.75, 0),
            round(float(max_est_cerc) * 0.625, 0),
            round(float(max_est_lej) * 0.6667, 0),
        ],
        default=float(max_est_cerc),
    )

    r_phys_s3 = pd.Series(False, index=st_all_vis.index)
    r_corta_s3 = st_all_vis["Tiempo de Estadia"].isna() | (st_all_vis["Tiempo de Estadia"] < min_est_vec_s3)
    r_larga_s3 = st_all_vis["Tiempo de Estadia"] > max_est_vec_s3
    r_solape_s3 = (
        (
            st_all_vis["dt_ini_real"].notna()
            & st_all_vis["prev_dt_fin_real"].notna()
            & (st_all_vis["dt_ini_real"] < st_all_vis["prev_dt_fin_real"] - pd.Timedelta(minutes=1))
        )
        if excl_solape_s3
        else pd.Series(False, index=st_all_vis.index)
    )

    st_clean = st_all_vis[(~r_corta_s3) & (~r_larga_s3) & (~r_phys_s3) & (~r_solape_s3)].copy()
    st_clean["Orden_Parada_Grupo"] = np.select(
        [
            st_clean["Orden Visita Tienda"] == 1,
            st_clean["Orden Visita Tienda"] == 2,
            st_clean["Orden Visita Tienda"] == 3,
            st_clean["Orden Visita Tienda"] >= 4,
        ],
        ["1ª Tienda", "2ª Tienda", "3ª Tienda", "4ª+ Tienda"],
        default="Sin orden",
    )
    stats = {
        "plan_tot": int(len(df_in)),
        "tot": int(len(st_all_vis)),
        "corta": int(r_corta_s3.sum()),
        "phys": int(r_phys_s3.sum()),
        "larga": int(r_larga_s3.sum()),
        "solape": int(r_solape_s3.sum()),
    }
    return st_clean, stats


@st.cache_data(show_spinner=False, max_entries=8)
def _rank_tiendas_s3_cached(
    df_all_s3: pd.DataFrame,
    st_clean_s3: pd.DataFrame,
    min_vis_rk: int,
    filtro_cds_rk: tuple,
    filtro_tv_rk: str,
    filtro_cat_rk: str,
) -> pd.DataFrame:
    cols_out = [
        "CD",
        "Tienda",
        "Tipo Viaje Ppal.",
        "Categoría",
        "Visitas Totales",
        "Visitas Limpias",
        "% Represent.",
        "Mediana Est. (min)",
        "P90 Est. (min)",
        "Mediana del Segmento (min)",
        "Demora Extra (min)",
        "Base Segmento (Tiendas / Registros)",
    ]
    if st_clean_s3.empty:
        return pd.DataFrame(columns=cols_out)

    # Calcular Mediana del Segmento a nivel global del período (antes de filtrar por CD puntual)
    seg_ref = (
        st_clean_s3.assign(_pair=st_clean_s3["Operacion"].astype(str) + "_" + st_clean_s3["Tienda_Cod"].astype(str))
        .groupby(["Tipo_Viaje", "Categoria"], as_index=False)
        .agg(
            Mediana_Seg=("Tiempo de Estadia", "median"),
            Tiendas_Seg=("_pair", "nunique"),
            Paradas_Seg=("Tiempo de Estadia", "count"),
        )
    )
    seg_ref["Base_Seg_Str"] = (
        seg_ref["Tiendas_Seg"].map(lambda x: f"{int(x):,}".replace(",", "."))
        + " tiendas ("
        + seg_ref["Paradas_Seg"].map(lambda x: f"{int(x):,}".replace(",", "."))
        + " par.)"
    )

    # Conteo de Visitas Totales (todas las paradas en el periodo/filtros, antes de limpieza de estadía)
    tot_base = df_all_s3.copy()
    if filtro_cds_rk:
        _cds_rk_set = set(str(x) for x in filtro_cds_rk)
        tot_base = tot_base[tot_base["Operacion"].astype(int).astype(str).isin(_cds_rk_set)]
    if filtro_tv_rk != "Todos":
        tot_base = tot_base[tot_base["Tipo_Viaje"] == filtro_tv_rk]
    if filtro_cat_rk != "Todas":
        tot_base = tot_base[tot_base["Categoria"] == filtro_cat_rk]
    tot_cnt_df = (
        tot_base.groupby(["Operacion", "Tienda_Cod"], as_index=False)
        .size()
        .rename(columns={"size": "Visitas_Totales"})
    )

    rk_base = st_clean_s3.copy()
    if filtro_cds_rk:
        _cds_rk_set2 = set(str(x) for x in filtro_cds_rk)
        rk_base = rk_base[rk_base["Operacion"].astype(int).astype(str).isin(_cds_rk_set2)]
    if filtro_tv_rk != "Todos":
        rk_base = rk_base[rk_base["Tipo_Viaje"] == filtro_tv_rk]
    if filtro_cat_rk != "Todas":
        rk_base = rk_base[rk_base["Categoria"] == filtro_cat_rk]
    if rk_base.empty:
        return pd.DataFrame(columns=cols_out)

    rk_base = rk_base.merge(seg_ref[["Tipo_Viaje", "Categoria", "Mediana_Seg", "Base_Seg_Str"]], on=["Tipo_Viaje", "Categoria"], how="left")

    g_cnt = rk_base.groupby(["Operacion", "Tienda_Cod"]).size()
    valid_pairs = g_cnt[g_cnt >= min_vis_rk].index
    if len(valid_pairs) == 0:
        return pd.DataFrame(columns=cols_out)

    rk_sub = rk_base.set_index(["Operacion", "Tienda_Cod"]).loc[valid_pairs].reset_index()

    agg_main = rk_sub.groupby(["Operacion", "Tienda_Cod"], as_index=False).agg(
        Visitas_Limpias=("Tiempo de Estadia", "count"),
        Mediana_Est=("Tiempo de Estadia", "median"),
        P90_Est=("Tiempo de Estadia", lambda s: float(np.percentile(s.dropna(), 90))),
        Med_Seg_Val=("Mediana_Seg", "mean"),
        Base_Seg_Main=("Base_Seg_Str", lambda s: s.value_counts().index[0]),
        Tipo_Viaje_Ppal=("Tipo_Viaje", lambda s: s.value_counts().index[0]),
        Categoria_Ppal=("Categoria", lambda s: s.value_counts().index[0]),
    )
    agg_main = agg_main.merge(tot_cnt_df, on=["Operacion", "Tienda_Cod"], how="left")
    agg_main["Visitas_Totales"] = agg_main["Visitas_Totales"].fillna(agg_main["Visitas_Limpias"]).astype(int)

    agg_main["CD"] = agg_main["Operacion"].astype(int).astype(str)
    agg_main["Tienda"] = agg_main["Tienda_Cod"].astype(str)
    agg_main["Tipo Viaje Ppal."] = agg_main["Tipo_Viaje_Ppal"]
    agg_main["Categoría"] = agg_main["Categoria_Ppal"]
    agg_main["Visitas Totales"] = agg_main["Visitas_Totales"]
    agg_main["Visitas Limpias"] = agg_main["Visitas_Limpias"].astype(int)
    agg_main["% Represent."] = np.where(
        agg_main["Visitas Totales"] > 0,
        (agg_main["Visitas Limpias"] / agg_main["Visitas Totales"] * 100).round(1),
        100.0,
    )
    agg_main["Mediana Est. (min)"] = agg_main["Mediana_Est"].round(0)
    agg_main["P90 Est. (min)"] = agg_main["P90_Est"].round(0)
    agg_main["Mediana del Segmento (min)"] = agg_main["Med_Seg_Val"].round(1)
    agg_main["Base Segmento (Tiendas / Registros)"] = agg_main["Base_Seg_Main"]
    agg_main["Demora Extra (min)"] = (agg_main["Mediana_Est"] - agg_main["Med_Seg_Val"]).round(1)

    return agg_main[cols_out].sort_values("Demora Extra (min)", ascending=False).reset_index(drop=True)



@st.cache_data(show_spinner=False, max_entries=8)
def _rank_internos_s4_cached(
    df_all_s3: pd.DataFrame,
    st_clean_s3: pd.DataFrame,
    tr_clean_all: pd.DataFrame,
    min_vis_int: int,
    filtro_cd_int: str,
    filtro_tv_int: str,
    filtro_tpv_int: str = "Todos",
) -> pd.DataFrame:
    cols_out = [
        "CD",
        "Interno",
        "Dominio",
        "Tipo Camión",
        "Tipo Viaje Ppal.",
        "Satelital",
        "Tiendas Totales",
        "Tiendas Limpias",
        "% Represent.",
        "Mediana Est. (min)",
        "P90 Est. (min)",
        "Mediana Segmento (min)",
        "Base Segmento (Internos / Tiendas)",
        "Demora Extra (min)",
        "Vel. Entre Tiendas (km/h)",
    ]
    if st_clean_s3.empty:
        return pd.DataFrame(columns=cols_out)

    # Identificador operativo de unidad: Interno de UNIGIS si es válido; si es S/D/0, usa Dominio
    def _unit_id(df_x: pd.DataFrame) -> pd.Series:
        ic = _clean_int_str(df_x["Interno"]).fillna(df_x["Interno"].fillna("").astype(str).str.strip())
        dom = df_x["Dominio"].fillna("S/D").astype(str).str.strip().str.upper()
        return np.where(ic.isin(["", "0", "S/D", "NAN", "None"]), "S/D (" + dom + ")", ic)

    st_c = st_clean_s3.copy()
    st_c["_unit"] = _unit_id(st_c)
    st_c["Tipo_Vehiculo"] = st_c["Tipo_Vehiculo"].fillna("Sin dato").astype(str)
    st_c["Tipo_Viaje"] = st_c["Tipo_Viaje"].fillna("1 tienda").astype(str)

    # Referencia exacta por Segmento = Tipo de Camión × Tipo de Viaje (a nivel global del período filtrado)
    seg_ref = (
        st_c.assign(_pair=st_c["Operacion"].astype(str) + "_" + st_c["_unit"].astype(str))
        .groupby(["Tipo_Vehiculo", "Tipo_Viaje"], as_index=False)
        .agg(
            Mediana_Seg=("Tiempo de Estadia", "median"),
            Units_Seg=("_pair", "nunique"),
            Paradas_Seg=("Tiempo de Estadia", "count"),
        )
    )
    seg_ref["Base_Seg_Str"] = (
        seg_ref["Units_Seg"].map(lambda x: f"{int(x):,}".replace(",", "."))
        + " int. ("
        + seg_ref["Paradas_Seg"].map(lambda x: f"{int(x):,}".replace(",", "."))
        + " tiendas)"
    )

    # Tiendas Totales por unidad
    tot_b = df_all_s3.copy()
    tot_b["_unit"] = _unit_id(tot_b)
    if filtro_cd_int != "Todos":
        tot_b = tot_b[tot_b["Operacion"].astype(int).astype(str) == str(filtro_cd_int)]
    if filtro_tv_int != "Todos":
        tot_b = tot_b[tot_b["Tipo_Vehiculo"].fillna("Sin dato").astype(str) == filtro_tv_int]
    if filtro_tpv_int != "Todos":
        tot_b = tot_b[tot_b["Tipo_Viaje"].fillna("1 tienda").astype(str) == filtro_tpv_int]
    tot_cnt = (
        tot_b.groupby(["Operacion", "_unit"], as_index=False)
        .size()
        .rename(columns={"size": "Paradas_Totales"})
    )

    rk_b = st_c.copy()
    if filtro_cd_int != "Todos":
        rk_b = rk_b[rk_b["Operacion"].astype(int).astype(str) == str(filtro_cd_int)]
    if filtro_tv_int != "Todos":
        rk_b = rk_b[rk_b["Tipo_Vehiculo"] == filtro_tv_int]
    if filtro_tpv_int != "Todos":
        rk_b = rk_b[rk_b["Tipo_Viaje"] == filtro_tpv_int]
    if rk_b.empty:
        return pd.DataFrame(columns=cols_out)

    rk_b = rk_b.merge(
        seg_ref[["Tipo_Vehiculo", "Tipo_Viaje", "Mediana_Seg", "Base_Seg_Str"]],
        on=["Tipo_Vehiculo", "Tipo_Viaje"],
        how="left",
    )

    g_cnt = rk_b.groupby(["Operacion", "_unit"]).size()
    valid_u = g_cnt[g_cnt >= min_vis_int].index
    if len(valid_u) == 0:
        return pd.DataFrame(columns=cols_out)

    rk_sub = rk_b.set_index(["Operacion", "_unit"]).loc[valid_u].reset_index()

    agg_u = rk_sub.groupby(["Operacion", "_unit"], as_index=False).agg(
        Dominio=("Dominio", lambda s: " / ".join(sorted(s.dropna().astype(str).unique()))),
        Tipo_Camion=("Tipo_Vehiculo", lambda s: s.value_counts().index[0]),
        Tipo_Viaje_Ppal=("Tipo_Viaje", lambda s: s.value_counts().index[0]),
        Satelital=("Satelital", lambda s: s.value_counts().index[0]),
        Paradas_Limpias=("Tiempo de Estadia", "count"),
        Mediana_Est=("Tiempo de Estadia", "median"),
        P90_Est=("Tiempo de Estadia", lambda s: float(np.percentile(s.dropna(), 90))),
        Med_Seg_Val=("Mediana_Seg", "mean"),
        Base_Seg_Main=("Base_Seg_Str", lambda s: s.value_counts().index[0]),
    )
    agg_u = agg_u.merge(tot_cnt, on=["Operacion", "_unit"], how="left")
    agg_u["Paradas_Totales"] = agg_u["Paradas_Totales"].fillna(agg_u["Paradas_Limpias"]).astype(int)

    # Velocidad mediana entre paradas por unidad
    if not tr_clean_all.empty:
        tr_u = tr_clean_all[tr_clean_all["Tramo_Tipo"] == "Entre Tiendas (Tienda -> Tienda)"].copy()
        if not tr_u.empty:
            tr_u["_unit"] = _unit_id(tr_u)
            vel_u = (
                tr_u.groupby(["Operacion", "_unit"], as_index=False)["Vel_Calculada"]
                .median()
                .rename(columns={"Vel_Calculada": "_vel_med"})
            )
            agg_u = agg_u.merge(vel_u, on=["Operacion", "_unit"], how="left")
        else:
            agg_u["_vel_med"] = np.nan
    else:
        agg_u["_vel_med"] = np.nan

    agg_u["CD"] = agg_u["Operacion"].astype(int).astype(str)
    agg_u["Interno"] = agg_u["_unit"].astype(str)
    agg_u["Tipo Camión"] = agg_u["Tipo_Camion"]
    agg_u["Tipo Viaje Ppal."] = agg_u["Tipo_Viaje_Ppal"]
    agg_u["Tiendas Totales"] = agg_u["Paradas_Totales"]
    agg_u["Tiendas Limpias"] = agg_u["Paradas_Limpias"].astype(int)
    agg_u["% Represent."] = np.where(
        agg_u["Tiendas Totales"] > 0,
        (agg_u["Tiendas Limpias"] / agg_u["Tiendas Totales"] * 100).round(1),
        100.0,
    )
    agg_u["Mediana Est. (min)"] = agg_u["Mediana_Est"].round(0)
    agg_u["P90 Est. (min)"] = agg_u["P90_Est"].round(0)
    agg_u["Mediana Segmento (min)"] = agg_u["Med_Seg_Val"].round(1)
    agg_u["Base Segmento (Internos / Tiendas)"] = agg_u["Base_Seg_Main"]
    agg_u["Demora Extra (min)"] = (agg_u["Mediana_Est"] - agg_u["Med_Seg_Val"]).round(1)
    agg_u["Vel. Entre Tiendas (km/h)"] = agg_u["_vel_med"].round(1)

    return agg_u[cols_out].sort_values("Demora Extra (min)", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=8)
def _filter_all_datasets_cached(
    _data_dict: dict,
    d_start: pd.Timestamp,
    d_end: pd.Timestamp,
    selected_ops_t: tuple,
    selected_months_t: tuple,
    selected_weeks_t: tuple,
    selected_trans_t: tuple,
    filter_ops_active: bool = True,
):
    master = _data_dict["master_trips"]
    dup_detail = _data_dict["dup_detail"]
    invalid_detail = _data_dict["invalid_detail"]
    stores_gps = _data_dict["stores_gps"]
    dq_stores = _data_dict["dq_stores"]
    dq_cd_orig = _data_dict["dq_cd_orig"]
    dq_trips = _data_dict["dq_trips"]

    ops_set = set(selected_ops_t)
    mask_base = (master["Fecha_Base"] >= d_start) & (master["Fecha_Base"] <= d_end)
    if filter_ops_active:
        mask_base = mask_base & (master["Operacion"].isin(ops_set))
    if selected_months_t:
        mask_base = mask_base & (master["Mes_Label"].isin(set(selected_months_t)))
    if selected_weeks_t:
        mask_base = mask_base & (master["Semana_Label"].isin(set(selected_weeks_t)))
    if selected_trans_t:
        mask_base = mask_base & (master["Transportista"].isin(set(selected_trans_t)))
    df_filt = master[mask_base]

    mask_dup = (dup_detail["Fecha_Reparto"] >= d_start) & (dup_detail["Fecha_Reparto"] <= d_end)
    mask_inv = (invalid_detail["Fecha_Reparto"] >= d_start) & (invalid_detail["Fecha_Reparto"] <= d_end)
    if filter_ops_active:
        mask_dup = mask_dup & (dup_detail["Operacion"].isin(ops_set))
        mask_inv = mask_inv & (invalid_detail["Operacion"].isin(ops_set))
    if selected_months_t:
        m_set = set(selected_months_t)
        mask_dup = mask_dup & (dup_detail["Fecha_Reparto"].dt.strftime("%Y-%m").isin(m_set))
        mask_inv = mask_inv & (invalid_detail["Fecha_Reparto"].dt.strftime("%Y-%m").isin(m_set))
    if selected_weeks_t:
        w_set = set(selected_weeks_t)
        dup_sem = "Sem " + dup_detail["Fecha_Reparto"].dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
        inv_sem = "Sem " + invalid_detail["Fecha_Reparto"].dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
        mask_dup = mask_dup & (dup_sem.isin(w_set))
        mask_inv = mask_inv & (inv_sem.isin(w_set))
    dup_filt = dup_detail[mask_dup]
    inv_filt = invalid_detail[mask_inv]

    m_set_sub = set(selected_months_t) if selected_months_t else None
    w_set_sub = set(selected_weeks_t) if selected_weeks_t else None
    t_set_sub = set(selected_trans_t) if selected_trans_t else None

    def _f_sub(df_in: pd.DataFrame) -> pd.DataFrame:
        m = (df_in["Fecha_Reparto"] >= d_start) & (df_in["Fecha_Reparto"] <= d_end)
        if filter_ops_active:
            m = m & (df_in["Operacion"].isin(ops_set))
        if m_set_sub is not None:
            m = m & (df_in["Mes_Label"].isin(m_set_sub))
        if w_set_sub is not None:
            m = m & (df_in["Semana_Label"].isin(w_set_sub))
        if t_set_sub is not None:
            m = m & (df_in["Transportista"].isin(t_set_sub))
        return df_in[m]

    return (
        df_filt,
        dup_filt,
        inv_filt,
        _f_sub(stores_gps),
        _f_sub(dq_stores),
        _f_sub(dq_cd_orig),
        _f_sub(dq_trips),
        _f_sub(_data_dict["trips_pre_s5"]),
    )


@st.cache_data(show_spinner=False, max_entries=8)
def _clean_tramos_s4_cached(
    dq_stores_filt: pd.DataFrame,
    dq_trips_filt: pd.DataFrame,
    min_vel_v: float,
    max_vel_v: float,
    min_dist_v: float,
    max_ret_cerc_v: int,
    excl_solape_v: bool,
    solo_consecutivos_v: bool,
):
    tr_st = dq_stores_filt[dq_stores_filt["visita_efectiva"]].copy()
    tr_st["Tramo_Tipo"] = np.where(
        tr_st["Orden Visita Tienda"] == 1,
        "Salida Depósito (CD -> 1ª Tienda)",
        "Entre Tiendas (Tienda -> Tienda)",
    )

    r_dist_v = tr_st["KMS Parada_num"].isna() | (tr_st["KMS Parada_num"] < float(min_dist_v))
    r_time_v = tr_st["Tiempo en Viaje"].isna() | (tr_st["Tiempo en Viaje"] <= 0)
    vel_calc_raw = np.where(
        tr_st["Tiempo en Viaje"].fillna(0) > 0,
        tr_st["KMS Parada_num"].fillna(0) / (tr_st["Tiempo en Viaje"].fillna(0) / 60.0),
        0.0,
    )
    r_vel_v = (vel_calc_raw < float(min_vel_v)) | (vel_calc_raw > float(max_vel_v))
    r_solape_v = (
        (
            tr_st["dt_ini_real"].notna()
            & tr_st["prev_dt_fin_real"].notna()
            & (tr_st["dt_ini_real"] < tr_st["prev_dt_fin_real"] - pd.Timedelta(minutes=1))
        )
        if excl_solape_v
        else pd.Series(False, index=tr_st.index)
    )

    if solo_consecutivos_v:
        all_st_ordered = dq_stores_filt.sort_values(["Id Viaje", "dt_ini_real"]).copy()
        all_st_ordered["_prev_vis_ok"] = all_st_ordered.groupby("Id Viaje")["visita_efectiva"].shift(1)
        prev_ok_aligned = all_st_ordered["_prev_vis_ok"].reindex(tr_st.index)
        r_salto_v = (tr_st["Orden Visita Tienda"] > 1) & (prev_ok_aligned == False)
    else:
        r_salto_v = pd.Series(False, index=tr_st.index)

    tr_clean_all = tr_st[(~r_dist_v) & (~r_time_v) & (~r_vel_v) & (~r_solape_v) & (~r_salto_v)].copy()
    tr_clean_all["Vel_Calculada"] = (
        tr_clean_all["KMS Parada_num"] / (tr_clean_all["Tiempo en Viaje"] / 60.0)
    ).round(1)

    max_ret_vec_v = np.where(dq_trips_filt["Categoria"] == "Lejana", max_ret_cerc_v * 2, max_ret_cerc_v)

    # A. Retorno REAL medido entre vueltas (Salida Última Tienda -> Entrada CD del siguiente viaje del mismo Interno/día)
    t_real_ret = dq_trips_filt["Tiempo_Retorno_Real_min"] if "Tiempo_Retorno_Real_min" in dq_trips_filt.columns else pd.Series(np.nan, index=dq_trips_filt.index)
    kms_est_ret = dq_trips_filt["KMS_Retorno_Est_km"] if "KMS_Retorno_Est_km" in dq_trips_filt.columns else dq_trips_filt["KMS_Retorno"]
    tr_ret_real = dq_trips_filt[
        (kms_est_ret.fillna(0) >= float(min_dist_v))
        & (t_real_ret.fillna(0) >= 5.0)
        & (t_real_ret.fillna(0) <= max_ret_vec_v)
    ].copy()
    tr_ret_real["Tiempo_Retorno_Real_min"] = t_real_ret.loc[tr_ret_real.index]
    tr_ret_real["KMS_Retorno_Est_km"] = kms_est_ret.loc[tr_ret_real.index]
    tr_ret_real["Vel_Retorno_Real"] = (tr_ret_real["KMS_Retorno_Est_km"] / (tr_ret_real["Tiempo_Retorno_Real_min"] / 60.0)).round(1)
    tr_ret_real_clean = tr_ret_real[
        (tr_ret_real["Vel_Retorno_Real"] >= float(min_vel_v)) & (tr_ret_real["Vel_Retorno_Real"] <= float(max_vel_v))
    ].copy()

    # B. Retorno Reportado UNIGIS (cuando UNIGIS cerró el viaje en depósito y reportó Tiempo Retorno + KMS Retorno)
    tr_ret_u = dq_trips_filt[
        (~dq_trips_filt["obs_err_fin"])
        & (dq_trips_filt["KMS_Retorno"].fillna(0) >= float(min_dist_v))
        & (dq_trips_filt["Tiempo_Retorno"].fillna(0) > 0)
        & (dq_trips_filt["Tiempo_Retorno"].fillna(0) <= max_ret_vec_v)
    ].copy()
    tr_ret_u["Vel_Retorno_UNIGIS"] = (tr_ret_u["KMS_Retorno"] / (tr_ret_u["Tiempo_Retorno"] / 60.0)).round(1)
    tr_ret_u_clean = tr_ret_u[
        (tr_ret_u["Vel_Retorno_UNIGIS"] >= float(min_vel_v)) & (tr_ret_u["Vel_Retorno_UNIGIS"] <= float(max_vel_v))
    ].copy()

    return tr_st, tr_clean_all, tr_ret_real_clean, tr_ret_u_clean


@st.cache_data(show_spinner=False, max_entries=8)
def _eval_viajes_jornadas_s5_cached(
    trips_pre_filt: pd.DataFrame,
    cd_std_items: tuple,
    min_cd_j: int,
    max_cd_real_j: int,
    max_dist_act_km: float,
    min_dur_v: float,
    max_dur_v: float,
    min_dur_j: float,
    max_dur_j: float,
):
    cd_std_map = dict(cd_std_items)
    med_std_fallback = float(np.mean(list(cd_std_map.values()))) if cd_std_map else 90.0
    trips_eval_s5 = trips_pre_filt.copy()
    trips_eval_s5["Estadia_CD_Std_min"] = (
        trips_eval_s5["Operacion"].map(cd_std_map).fillna(med_std_fallback)
    )

    cd_real_ok = (
        trips_eval_s5["CD_Origen_OK"]
        & trips_eval_s5["dt_ini_cd"].notna()
        & (trips_eval_s5["Estadia_CD_Origen"].fillna(-1) >= float(min_cd_j))
        & (trips_eval_s5["Estadia_CD_Origen"].fillna(9999) <= float(max_cd_real_j))
    )

    # Usa salida real de CD (dt_fin_cd) o, si falto el sello de salida CD, reconstruye con el tiempo real de viaje a la 1a tienda
    t_1ra_ser = (
        trips_eval_s5["Tiempo_Viaje_1ra_min"]
        if "Tiempo_Viaje_1ra_min" in trips_eval_s5.columns
        else pd.Series(np.nan, index=trips_eval_s5.index)
    )
    salida_cd_real_o_tramo = trips_eval_s5["dt_fin_cd"].fillna(
        trips_eval_s5["Ini_Primera_Tienda"] - pd.to_timedelta(t_1ra_ser, unit="m")
    )
    dt_ini_cd_imputado = salida_cd_real_o_tramo - pd.to_timedelta(
        trips_eval_s5["Estadia_CD_Std_min"], unit="m"
    )

    trips_eval_s5["Duracion_Viaje_Real_hs"] = np.where(
        trips_eval_s5["Todas_Tiendas_OK"].fillna(False),
        ((trips_eval_s5["Fin_Ultima_Tienda"] - trips_eval_s5["dt_ini_cd"]).dt.total_seconds() / 3600.0).round(2),
        np.nan,
    )

    trips_eval_s5["CD_Imputado"] = ~cd_real_ok
    trips_eval_s5["dt_ini_cd_Ajust"] = pd.to_datetime(
        np.where(cd_real_ok, trips_eval_s5["dt_ini_cd"], dt_ini_cd_imputado),
        errors="coerce",
    )
    trips_eval_s5["Estadia_CD_Ajust_min"] = np.where(
        cd_real_ok,
        trips_eval_s5["Estadia_CD_Origen"],
        trips_eval_s5["Estadia_CD_Std_min"],
    )
    trips_eval_s5["Duracion_Viaje_Ajust_hs"] = np.where(
        trips_eval_s5["Todas_Tiendas_OK"].fillna(False),
        ((trips_eval_s5["Fin_Ultima_Tienda"] - trips_eval_s5["dt_ini_cd_Ajust"]).dt.total_seconds() / 3600.0).round(2),
        np.nan,
    )

    min_st_trip_lim = np.select(
        [
            trips_eval_s5["Tipo_Viaje"] == "1 tienda",
            trips_eval_s5["Tipo_Viaje"] == "2 tiendas",
            trips_eval_s5["Tipo_Viaje"] == "3 tiendas",
        ],
        [15.0, 10.0, 7.0],
        default=5.0,
    )
    max_st_trip_lim = np.where(trips_eval_s5["Categoria"] == "Lejana", 600.0, 480.0)
    cond_tiendas_y_kms_ok = (
        trips_eval_s5["Todas_Tiendas_OK"]
        & (trips_eval_s5["Min_Estadia_Tienda"].fillna(0) >= min_st_trip_lim)
        & (trips_eval_s5["Max_Estadia_Tienda"].fillna(9999) <= max_st_trip_lim)
        & (~trips_eval_s5["Tiene_Solape"].fillna(True))
        & (trips_eval_s5["KMS_Total"].fillna(0) > 0)
        & (trips_eval_s5["KMS_Total"].fillna(0) <= 1500)
    )

    # Control de distancia de activacion desde el CD para viajes con estadia imputada
    act_dist_ok = (
        (trips_eval_s5["Dist_Activacion_km"].fillna(0.0) <= float(max_dist_act_km))
        if float(max_dist_act_km) < 900.0
        else pd.Series(True, index=trips_eval_s5.index)
    )

    trips_eval_s5["CD_Real_OK_Flag"] = cd_real_ok
    trips_eval_s5["Tiendas_y_KMS_OK_Flag"] = cond_tiendas_y_kms_ok
    trips_eval_s5["Act_Dist_OK_Flag"] = act_dist_ok

    trips_eval_s5["Viaje_OK_Real"] = (
        cond_tiendas_y_kms_ok
        & cd_real_ok
        & (trips_eval_s5["Duracion_Viaje_Real_hs"].fillna(0) >= float(min_dur_v))
        & (trips_eval_s5["Duracion_Viaje_Real_hs"].fillna(0) <= float(max_dur_v))
    )
    trips_eval_s5["Viaje_OK_Ajust"] = (
        cond_tiendas_y_kms_ok
        & trips_eval_s5["dt_ini_cd_Ajust"].notna()
        & (cd_real_ok | act_dist_ok)
        & (trips_eval_s5["Duracion_Viaje_Ajust_hs"].fillna(0) >= float(min_dur_v))
        & (trips_eval_s5["Duracion_Viaje_Ajust_hs"].fillna(0) <= float(max_dur_v))
    )



    valid_fleet_all = trips_eval_s5[trips_eval_s5["Dominio_Valido"]].copy()

    def _build_j(df_fleet: pd.DataFrame, ok_col: str, ini_col: str, dur_v_col: str) -> pd.DataFrame:
        if df_fleet.empty:
            return pd.DataFrame()
        df_f2 = df_fleet.copy()
        df_f2["_seg_corto"] = (
            df_f2["Tipo_Viaje"].astype(str).replace({"1 tienda": "1T", "2 tiendas": "2T", "3 tiendas": "3T", "Rutas +3 tiendas": "Rutas+3"})
            + " "
            + df_f2["Categoria"].astype(str)
        )
        df_f2["_salida_cd_trip"] = df_f2["dt_fin_cd"].fillna(
            df_f2[ini_col] + pd.to_timedelta(df_f2["Estadia_CD_Ajust_min"].fillna(0.0), unit="m")
        )
        df_f2 = df_f2.sort_values(["Operacion", "Fecha_Reparto", "Dominio_Clean", ini_col]).reset_index(drop=True)
        j_df = (
            df_f2.groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"], as_index=False)
            .agg(
                Dominio=("Dominio", "first"),
                Interno=("Interno", "first"),
                Interno_Clean=("Interno_Clean", "first"),
                Tipo_Vehiculo=("Tipo_Vehiculo", "first"),
                Transportista=("Transportista", "first"),
                Mes_Label=("Mes_Label", "first"),
                Semana_Sort=("Semana_Sort", "first"),
                Semana_Label=("Semana_Label", "first"),
                Tiene_Lejana=("_is_lejana", "max"),
                Tiene_Cercana=("_is_lejana", lambda s: int((s == 0).any())),
                Viajes_Plan_Dia=("Id Viaje", "count"),
                Viajes_OK_Dia=(ok_col, "sum"),
                Viajes_Imputados_Dia=("CD_Imputado", "sum"),
                Inicio_Jornada=(ini_col, "min"),
                Salida_CD_1er_Viaje=("_salida_cd_trip", "first"),
                Fin_Jornada=("Fin_Ultima_Tienda", "max"),
                Suma_Horas_Viajes=(dur_v_col, "sum"),
                KMS_Dia=("KMS_Total", "sum"),
                Tiendas_Dia=("Tiendas_Plan_Viaje", "sum"),
                Detalle_Viajes_Dia=("_seg_corto", lambda s: " + ".join(s.tolist())),
                Refs_Viajes_Dia=("Ref_Clean", lambda s: " | ".join(s.dropna().astype(str).tolist())),
            )
        )
        j_df["Categoria_Jornada"] = np.select(
            [
                (j_df["Tiene_Lejana"] == 1) & (j_df["Tiene_Cercana"] == 1),
                j_df["Tiene_Lejana"] == 1,
            ],
            ["Mixta", "Lejana"],
            default="Cercana",
        )
        j_df["Viajes_OK_Dia"] = j_df["Viajes_OK_Dia"].astype(int)
        j_df["Viajes_Imputados_Dia"] = j_df["Viajes_Imputados_Dia"].astype(int)
        j_df["Todos_Viajes_OK"] = j_df["Viajes_Plan_Dia"] == j_df["Viajes_OK_Dia"]
        _raw_dj_hs = ((j_df["Fin_Jornada"] - j_df["Inicio_Jornada"]).dt.total_seconds() / 3600.0).round(2)
        j_df["Duracion_Jornada_hs"] = np.where(
            j_df["Todos_Viajes_OK"].fillna(False) & (_raw_dj_hs.fillna(-1.0) > 0.0),
            _raw_dj_hs,
            np.nan,
        )
        j_df["Entre_Vueltas_hs"] = (
            (j_df["Duracion_Jornada_hs"] - j_df["Suma_Horas_Viajes"]).clip(lower=0.0).round(2)
        )
        j_df["Jornada_Limpia"] = (
            j_df["Todos_Viajes_OK"]
            & (j_df["Duracion_Jornada_hs"].fillna(0) >= float(min_dur_j))
            & (j_df["Duracion_Jornada_hs"].fillna(0) <= float(max_dur_j))
        )
        return j_df

    jornadas_real_all = _build_j(valid_fleet_all, "Viaje_OK_Real", "dt_ini_cd", "Duracion_Viaje_Real_hs")
    jornadas_ajust_all = _build_j(valid_fleet_all, "Viaje_OK_Ajust", "dt_ini_cd_Ajust", "Duracion_Viaje_Ajust_hs")

    return trips_eval_s5, jornadas_real_all, jornadas_ajust_all


# -----------------------------------------------------------------------------
# CARGA AUTOMATICA DE DATOS (SILENCIOSA PARA PRIORIZAR FILTROS EN SIDEBAR)
# -----------------------------------------------------------------------------
default_drive_url = ""
try:
    default_drive_url = st.secrets.get("DRIVE_FOLDER_URL", "")
except Exception:
    default_drive_url = ""

repo_a, repo_u, repo_n, repo_z, repo_s = find_repo_excel_files()
has_repo_files = repo_a is not None and repo_u is not None

amrepa_bytes = None
unigis_bytes = None
nomina_bytes = None
zona_bytes = None
sial_bytes = None
fuente_label = ""

# Prioridad 1: Base persistente en GitHub | Prioridad 2: Google Drive Secret | Prioridad 3: Manual
if has_repo_files:
    with open(repo_a, "rb") as fa:
        amrepa_bytes = fa.read()
    with open(repo_u, "rb") as fu:
        unigis_bytes = fu.read()
    fuente_label = f"`{os.path.basename(repo_a)}` + `{os.path.basename(repo_u)}`"
    if repo_n is not None:
        with open(repo_n, "rb") as fn:
            nomina_bytes = fn.read()
        fuente_label += f" + `{os.path.basename(repo_n)}`"
    if repo_z is not None:
        with open(repo_z, "rb") as fz:
            zona_bytes = fz.read()
        fuente_label += f" + `{os.path.basename(repo_z)}`"
    if repo_s is not None:
        with open(repo_s, "rb") as fs:
            sial_bytes = fs.read()
        fuente_label += f" + `{os.path.basename(repo_s)}`"
elif default_drive_url:
    try:
        amrepa_bytes, unigis_bytes, nomina_bytes, name_a, name_u, name_n = fetch_from_drive_folder(default_drive_url)
        fuente_label = f"Drive (`{name_a}` + `{name_u}`" + (f" + `{name_n}`)" if name_n else ")")
    except Exception:
        pass

# Si se subieron archivos manuales en el expander inferior, toman prioridad temporal
if "manual_a" in st.session_state and st.session_state["manual_a"] is not None:
    amrepa_bytes = st.session_state["manual_a"]
if "manual_u" in st.session_state and st.session_state["manual_u"] is not None:
    unigis_bytes = st.session_state["manual_u"]
if "manual_n" in st.session_state and st.session_state["manual_n"] is not None:
    nomina_bytes = st.session_state["manual_n"]
if "manual_z" in st.session_state and st.session_state["manual_z"] is not None:
    zona_bytes = st.session_state["manual_z"]
if "manual_s" in st.session_state and st.session_state["manual_s"] is not None:
    sial_bytes = st.session_state["manual_s"]

if amrepa_bytes is None or unigis_bytes is None:
    st.title("🚚 Estadística de Camión")
    st.warning("No se detectaron archivos base. Cargalos desde el menú lateral.")
    up_a = st.sidebar.file_uploader("Archivo WMS (AMREPA.xlsx)", type=["xlsx"])
    up_u = st.sidebar.file_uploader("Reporte TMS (UNIGIS Detalle.xlsx)", type=["xlsx"])
    up_n = st.sidebar.file_uploader("Nómina Flota (Nomina.xlsx - opcional)", type=["xlsx"])
    if up_a and up_u:
        st.session_state["manual_a"] = up_a.getvalue()
        st.session_state["manual_u"] = up_u.getvalue()
        if up_n:
            st.session_state["manual_n"] = up_n.getvalue()
        st.rerun()
    st.stop()

data = load_and_process_data(amrepa_bytes, unigis_bytes, nomina_bytes, zona_bytes, sial_bytes)
amrepa_bytes = unigis_bytes = nomina_bytes = zona_bytes = sial_bytes = None
gc.collect()
master = data["master_trips"]

# -----------------------------------------------------------------------------
# SIDEBAR: FILTROS GLOBALES EN FORMULARIO POR LOTE (CERO RECARGAS INTERMEDIAS)
# -----------------------------------------------------------------------------
st.sidebar.header("🔎 Filtros Globales")

meta_f = data.get("meta_filters")
if meta_f is not None:
    all_months = meta_f["all_months"]
    weeks_map_df = meta_f["weeks_map"]
    min_date = meta_f["min_date"]
    max_date = meta_f["max_date"]
    all_ops = meta_f["all_ops"]
    all_trans = meta_f["all_trans"]
else:
    all_months = sorted([m for m in master["Mes_Label"].unique() if m != "Sin fecha"])
    weeks_map_df = (
        master[master["Semana_Label"] != "Sin semana"][["Mes_Label", "Semana_Sort", "Semana_Label"]]
        .drop_duplicates()
        .sort_values("Semana_Sort")
    )
    min_date = master["Fecha_Base"].dropna().min().date()
    max_date = master["Fecha_Base"].dropna().max().date()
    all_ops = sorted(master["Operacion"].dropna().unique().tolist())
    all_trans = sorted(master["Transportista"].dropna().unique().tolist())

all_weeks = weeks_map_df["Semana_Label"].drop_duplicates().tolist()

with st.sidebar.form("form_filtros_globales", border=False):
    selected_months = st.multiselect(
        "Mes",
        options=all_months,
        default=[],
        placeholder="Todos los meses",
    )
    selected_weeks = st.multiselect(
        "Semana",
        options=all_weeks,
        default=[],
        placeholder="Todas las semanas",
    )
    date_range = st.date_input(
        "Rango Fecha Reparto",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    selected_ops_raw = st.multiselect(
        "Operación (CD)",
        options=all_ops,
        default=[],
        placeholder="Todos los CDs",
    )
    selected_trans = st.multiselect(
        "Transportista (opcional)",
        options=all_trans,
        default=[],
        placeholder="Todos los transportistas",
    )
    st.form_submit_button("✅ Aplicar Filtros", use_container_width=True)

if isinstance(date_range, tuple) and len(date_range) == 2:
    d_start, d_end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    d_start = d_end = pd.to_datetime(date_range)

filter_ops_active = bool(selected_ops_raw) and (len(selected_ops_raw) < len(all_ops))
selected_ops = selected_ops_raw if filter_ops_active else all_ops

(
    df_filt,
    dup_filt,
    inv_filt,
    gps_filt,
    dq_stores_filt,
    dq_cd_filt,
    dq_trips_filt,
    trips_pre_filt,
) = _filter_all_datasets_cached(
    data,
    d_start,
    d_end,
    tuple(selected_ops),
    tuple(selected_months),
    tuple(selected_weeks),
    tuple(selected_trans),
    filter_ops_active=filter_ops_active,
)

# Seccion colapsada al final del sidebar para carga manual / info de base
st.sidebar.divider()
with st.sidebar.expander("⚙️ Base de Datos / Carga Manual", expanded=False):
    st.caption(f"Fuente activa: {fuente_label} · Motor v123")
    up_a_alt = st.file_uploader("Reemplazar AMREPA (.xlsx)", type=["xlsx"], key="up_a_alt")
    up_u_alt = st.file_uploader("Reemplazar UNIGIS (.xlsx)", type=["xlsx"], key="up_u_alt")
    up_n_alt = st.file_uploader("Cargar / Reemplazar Nómina Flota (.xlsx)", type=["xlsx"], key="up_n_alt")
    up_z_alt = st.file_uploader("Cargar / Reemplazar Zona de Supervisión (.xlsx)", type=["xlsx"], key="up_z_alt")
    up_s_alt = st.file_uploader("Cargar / Reemplazar Ingreso y salida por SIAL (.xlsx)", type=["xlsx"], key="up_s_alt")
    if up_a_alt is not None:
        st.session_state["manual_a"] = up_a_alt.getvalue()
    if up_u_alt is not None:
        st.session_state["manual_u"] = up_u_alt.getvalue()
    if up_n_alt is not None:
        st.session_state["manual_n"] = up_n_alt.getvalue()
    if up_z_alt is not None:
        st.session_state["manual_z"] = up_z_alt.getvalue()
    if up_s_alt is not None:
        st.session_state["manual_s"] = up_s_alt.getvalue()
    if st.button("Restaurar base original"):
        st.session_state["manual_a"] = None
        st.session_state["manual_u"] = None
        st.session_state["manual_n"] = None
        st.session_state["manual_z"] = None
        st.session_state["manual_s"] = None
        st.rerun()

# -----------------------------------------------------------------------------
# CABECERA PRINCIPAL Y NAVEGACION POR SOLAPAS
# -----------------------------------------------------------------------------
st.title("🚚 Estadística de Camión")
st.caption(
    f"Período activo: **{d_start.strftime('%d/%m/%Y')}** al **{d_end.strftime('%d/%m/%Y')}** | "
    f"CDs: **{', '.join(map(str, selected_ops))}** | Todos los filtros laterales actualizan todas las vistas."
)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "📊 1. Conciliación Macro (WMS vs. TMS)",
        "📍 2. Visitas GPS y Geocercas",
        "🏪 3. Estadías en Tienda",
        "🚛 4. Camiones",
        "🛣️ 5. Viajes",
        "📅 6. Jornadas y Rotación",
        "🛡️ 7. Auditoría Diaria",
    ]
)

# =============================================================================
# SOLAPA 1: VISION MACRO - CONCILIACION WMS VS TMS
# =============================================================================
with tab1:
    st.subheader("Conciliación Macro: Despachos WMS (AMREPA) vs. Viajes TMS (UNIGIS)")

    viajes_wms = int((df_filt["_merge"].isin(["both", "left_only"])).sum())
    viajes_tms = int((df_filt["_merge"].isin(["both", "right_only"])).sum())
    viajes_match = int((df_filt["_merge"] == "both").sum())
    viajes_gap = int((df_filt["_merge"] == "left_only").sum())

    pct_cob_viajes = (viajes_match / viajes_wms * 100) if viajes_wms > 0 else 0.0

    wms_only_trips = df_filt[df_filt["_merge"].isin(["both", "left_only"])]
    matched_only = df_filt[df_filt["_merge"] == "both"]
    gap_only_trips = df_filt[df_filt["_merge"] == "left_only"]

    tiendas_wms_total = int(wms_only_trips["Tiendas_WMS"].sum())
    tiendas_ambos_match = int(matched_only["Tiendas_Match"].sum())
    tiendas_faltan_viaje = int(gap_only_trips["Tiendas_WMS"].sum())
    tiendas_faltan_match = int(matched_only["Cant_Tiendas_Faltan_TMS"].sum())
    tiendas_faltan_total = tiendas_faltan_viaje + tiendas_faltan_match

    tiendas_wms_en_match = int(matched_only["Tiendas_WMS"].sum())
    pct_cob_tiendas_global = (
        (tiendas_ambos_match / tiendas_wms_total * 100) if tiendas_wms_total > 0 else 0.0
    )
    pct_cob_tiendas_match = (
        (tiendas_ambos_match / tiendas_wms_en_match * 100) if tiendas_wms_en_match > 0 else 0.0
    )

    cant_dup_refs = int(dup_filt["Ref_Clean"].nunique())
    cant_inv_trips = int(inv_filt["Id Viaje"].nunique())

    def _fmt_int(val: int) -> str:
        return f"{val:,}".replace(",", ".")

    def _fmt_pct(val: float) -> str:
        return f"{val:.2f}%".replace(".", ",")

    def _kpi_card_html(title: str, value: str, line1: str, line1_color: str = "#475569", line2: str = "") -> str:
        line2_html = (
            f'<div style="font-size:12px; color:#64748b; margin-top:2px; line-height:1.3;">{line2}</div>'
            if line2
            else ""
        )
        return f"""
        <div style="background-color:#f8f9fb; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; height:100%;">
            <div style="font-size:12.5px; font-weight:600; color:#475569; margin-bottom:4px;">{title}</div>
            <div style="font-size:28px; font-weight:700; color:#0f172a; line-height:1.15; margin-bottom:6px;">{value}</div>
            <div style="font-size:12.5px; font-weight:600; color:{line1_color}; line-height:1.3;">{line1}</div>
            {line2_html}
        </div>
        """

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1.15, 1.45, 1.05])
    with c1:
        st.markdown(
            _kpi_card_html(
                "Viajes Despachados (WMS)",
                _fmt_int(viajes_wms),
                "Base AMREPA",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _kpi_card_html(
                "Viajes Válidos (TMS)",
                _fmt_int(viajes_tms),
                f"{_fmt_int(viajes_match)} matcheados",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _kpi_card_html(
                "% Cobertura Viajes",
                _fmt_pct(pct_cob_viajes),
                f"Faltan {_fmt_int(viajes_gap)} viajes en TMS",
                "#dc2626" if viajes_gap > 0 else "#16a34a",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            _kpi_card_html(
                "% Cobertura Tiendas",
                _fmt_pct(pct_cob_tiendas_global),
                f"Faltan {_fmt_int(tiendas_faltan_total)} tiendas en TMS:",
                "#dc2626" if tiendas_faltan_total > 0 else "#16a34a",
                f"• <b>{_fmt_int(tiendas_faltan_viaje)}</b> por viaje caído &nbsp;|&nbsp; <b>{_fmt_int(tiendas_faltan_match)}</b> en viaje activo",
            ),
            unsafe_allow_html=True,
        )
    with c5:
        st.markdown(
            _kpi_card_html(
                "Alertas Integridad TMS",
                _fmt_int(cant_dup_refs + cant_inv_trips),
                f"{cant_dup_refs} duplicadas | {cant_inv_trips} inválidas",
                "#d97706" if (cant_dup_refs + cant_inv_trips) > 0 else "#475569",
            ),
            unsafe_allow_html=True,
        )

    st.divider()

    # -------------------------------------------------------------------------
    # BLOQUE A: TABLA RESUMEN POR OPERACION (ALINEADA CON TARJETA UNIFICADA)
    # -------------------------------------------------------------------------
    st.markdown("### 1. Resumen por Operación (Centro de Distribución)")

    rows_op = []
    for op in sorted(df_filt["Operacion"].dropna().unique()):
        sub = df_filt[df_filt["Operacion"] == op]
        v_wms = int(sub["_merge"].isin(["both", "left_only"]).sum())
        v_tms = int(sub["_merge"].isin(["both", "right_only"]).sum())
        v_match = int((sub["_merge"] == "both").sum())
        v_gap = int((sub["_merge"] == "left_only").sum())
        v_solo_tms = int((sub["_merge"] == "right_only").sum())
        cob_v = (v_match / v_wms * 100) if v_wms > 0 else 0.0

        sub_wms_all = sub[sub["_merge"].isin(["both", "left_only"])]
        sub_m = sub[sub["_merge"] == "both"]
        sub_g = sub[sub["_merge"] == "left_only"]

        t_wms_tot = int(sub_wms_all["Tiendas_WMS"].sum())
        t_ambos = int(sub_m["Tiendas_Match"].sum())
        t_faltan_v = int(sub_g["Tiendas_WMS"].sum())
        t_faltan_m = int(sub_m["Cant_Tiendas_Faltan_TMS"].sum())
        cob_t_glob = (t_ambos / t_wms_tot * 100) if t_wms_tot > 0 else 0.0

        rows_op.append(
            {
                "CD": str(int(op)),
                "Viajes WMS": v_wms,
                "Viajes TMS": v_tms,
                "Match": v_match,
                "Gap WMS": v_gap,
                "Solo TMS": v_solo_tms,
                "% Cob. Viajes": round(cob_v, 2),
                "Tiendas WMS": t_wms_tot,
                "En TMS": t_ambos,
                "Faltan x Viaje": t_faltan_v,
                "Faltan x Tienda": t_faltan_m,
                "% Cob. Tiendas": round(cob_t_glob, 2),
            }
        )

    df_resumen_op = pd.DataFrame(rows_op)
    if not df_resumen_op.empty:
        total_row = pd.DataFrame(
            [
                {
                    "CD": "TOTAL",
                    "Viajes WMS": df_resumen_op["Viajes WMS"].sum(),
                    "Viajes TMS": df_resumen_op["Viajes TMS"].sum(),
                    "Match": df_resumen_op["Match"].sum(),
                    "Gap WMS": df_resumen_op["Gap WMS"].sum(),
                    "Solo TMS": df_resumen_op["Solo TMS"].sum(),
                    "% Cob. Viajes": round(pct_cob_viajes, 2),
                    "Tiendas WMS": df_resumen_op["Tiendas WMS"].sum(),
                    "En TMS": df_resumen_op["En TMS"].sum(),
                    "Faltan x Viaje": df_resumen_op["Faltan x Viaje"].sum(),
                    "Faltan x Tienda": df_resumen_op["Faltan x Tienda"].sum(),
                    "% Cob. Tiendas": round(pct_cob_tiendas_global, 2),
                }
            ]
        )
        df_resumen_op_display = pd.concat([df_resumen_op, total_row], ignore_index=True)

        st.dataframe(
            df_resumen_op_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "CD": st.column_config.TextColumn("CD", width="small"),
                "Viajes WMS": st.column_config.NumberColumn("Viajes WMS", format="%d", width="small"),
                "Viajes TMS": st.column_config.NumberColumn("Viajes TMS", format="%d", width="small"),
                "Match": st.column_config.NumberColumn("Match", format="%d", width="small"),
                "Gap WMS": st.column_config.NumberColumn("Gap WMS", format="%d", width="small"),
                "Solo TMS": st.column_config.NumberColumn("Solo TMS", format="%d", width="small"),
                "% Cob. Viajes": st.column_config.ProgressColumn(
                    "% Cob. Viajes",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                    width="small",
                ),
                "Tiendas WMS": st.column_config.NumberColumn("Tiendas WMS", format="%d", width="small"),
                "En TMS": st.column_config.NumberColumn("En TMS", format="%d", width="small"),
                "Faltan x Viaje": st.column_config.NumberColumn("Faltan x Viaje", format="%d", width="small"),
                "Faltan x Tienda": st.column_config.NumberColumn("Faltan x Tienda", format="%d", width="small"),
                "% Cob. Tiendas": st.column_config.ProgressColumn(
                    "% Cob. Tiendas",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                    width="small",
                ),
            },
        )

    st.divider()

    @_ui_fragment
    def _render_t1_temporal_fragment():
        # -------------------------------------------------------------------------
        # BLOQUE B: EVOLUCION TEMPORAL DINAMICA (DIA / SEMANA / MES Y ALMACEN)
        # -------------------------------------------------------------------------
        st.markdown("### 2. Evolución Temporal de Cobertura y Brechas")

        ctrl1, ctrl2 = st.columns([1, 1.5])
        with ctrl1:
            gran_tiempo = st.radio(
                "Agrupar eje temporal por:",
                options=["Día", "Semana", "Mes"],
                index=1,
                horizontal=True,
            )
        with ctrl2:
            modo_vista = st.radio(
                "Modo de visualización:",
                options=[
                    "Consolidado (Barras + Línea %)",
                    "Abierto por Almacén (Mapa de Calor %)",
                ],
                index=0,
                horizontal=True,
            )

        df_time = df_filt[df_filt["_merge"].isin(["both", "left_only"])].copy()

        # Drill-down inteligente cuando se elige vista por Dia
        if gran_tiempo == "Día" and not df_time.empty:
            semanas_disp = (
                df_time[["Semana_Sort", "Semana_Label"]]
                .drop_duplicates()
                .sort_values("Semana_Sort")["Semana_Label"]
                .tolist()
            )
            default_sems = semanas_disp[-2:] if len(semanas_disp) >= 2 else semanas_disp

            d_col1, d_col2 = st.columns([2, 1])
            with d_col1:
                sems_elegidas = st.multiselect(
                    "Drill-down — Seleccioná semana(s) para abrir por día (por defecto últimas 2):",
                    options=semanas_disp,
                    default=default_sems,
                    placeholder="Todas las semanas",
                )
            with d_col2:
                st.write("")
                excluir_guardias = st.checkbox(
                    "Ocultar domingos/feriados (<30 viajes)",
                    value=False,
                    help="Evita caídas visuales artificiales en días de guardia con muy pocos despachos.",
                )

            if sems_elegidas:
                df_time = df_time[df_time["Semana_Label"].isin(sems_elegidas)].copy()

            if excluir_guardias and not df_time.empty:
                day_vols = df_time.groupby(df_time["Fecha_Base"].dt.floor("D"))["Ref_Clean"].transform("count")
                df_time = df_time[day_vols >= 30].copy()

        dias_es = {0: "Lun", 1: "Mar", 2: "Mié", 3: "Jue", 4: "Vie", 5: "Sáb", 6: "Dom"}
        if gran_tiempo == "Día":
            df_time["Periodo_Sort"] = df_time["Fecha_Base"].dt.floor("D")
            df_time["Periodo"] = (
                df_time["Periodo_Sort"].dt.dayofweek.map(dias_es)
                + " "
                + df_time["Periodo_Sort"].dt.strftime("%d/%m")
            )
        elif gran_tiempo == "Semana":
            df_time["Periodo_Sort"] = df_time["Semana_Sort"]
            df_time["Periodo"] = df_time["Semana_Label"]
        else:
            df_time["Periodo_Sort"] = df_time["Fecha_Base"].dt.to_period("M").apply(lambda p: p.start_time)
            df_time["Periodo"] = df_time["Periodo_Sort"].dt.strftime("%Y-%m")

        if df_time.empty:
            st.info("No hay viajes despachados en el rango y filtros seleccionados.")
        elif modo_vista == "Consolidado (Barras + Línea %)":
            agg_t = (
                df_time.groupby(["Periodo_Sort", "Periodo"], as_index=False)
                .agg(
                    Viajes_WMS=("Ref_Clean", "count"),
                    Match=("_merge", lambda s: int((s == "both").sum())),
                    Gap_Solo_WMS=("_merge", lambda s: int((s == "left_only").sum())),
                )
                .sort_values("Periodo_Sort")
            )
            agg_t["Pct_Cobertura"] = np.where(
                agg_t["Viajes_WMS"] > 0,
                (agg_t["Match"] / agg_t["Viajes_WMS"] * 100).round(2),
                0.0,
            )

            n_pts = len(agg_t)
            show_text_labels = n_pts <= 16

            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Bar(
                    x=agg_t["Periodo"],
                    y=agg_t["Match"],
                    name="Viajes En Ambos (WMS + TMS)",
                    marker_color="#1d4ed8",
                    hovertemplate="<b>%{x}</b><br>En Ambos: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig.add_trace(
                go.Bar(
                    x=agg_t["Periodo"],
                    y=agg_t["Gap_WMS"] if "Gap_WMS" in agg_t else agg_t["Gap_Solo_WMS"],
                    name="Gap Solo WMS (Sin UNIGIS)",
                    marker_color="#dc2626",
                    hovertemplate="<b>%{x}</b><br>Gap Solo WMS: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=agg_t["Periodo"],
                    y=agg_t["Pct_Cobertura"],
                    name="% Cobertura TMS",
                    mode="lines+markers",
                    line=dict(color="#f59e0b", width=3.5),
                    marker=dict(
                        size=10 if show_text_labels else 7,
                        color="#f59e0b",
                        line=dict(width=2, color="#0f172a"),
                    ),
                    hovertemplate="<b>%{x}</b><br>Cobertura: %{y:.2f}%<extra></extra>",
                ),
                secondary_y=True,
            )

            # Etiquetas con fondo blanco de alto contraste sobre la linea
            if show_text_labels:
                for row_t in agg_t.itertuples(index=False):
                    fig.add_annotation(
                        x=row_t.Periodo,
                        y=row_t.Pct_Cobertura,
                        yref="y2",
                        text=f"<b>{row_t.Pct_Cobertura:.1f}%</b>",
                        showarrow=False,
                        yshift=18,
                        font=dict(color="#0f172a", size=11),
                        bgcolor="rgba(255, 255, 255, 0.92)",
                        bordercolor="#f59e0b",
                        borderwidth=1.2,
                        borderpad=3,
                    )

            # Linea objetivo 98% correctamente ubicada en y=98 del eje derecho
            fig.add_shape(
                type="line",
                xref="paper",
                x0=0,
                x1=1,
                yref="y2",
                y0=98,
                y1=98,
                line=dict(color="#334155", width=1.5, dash="dot"),
            )
            fig.add_annotation(
                xref="paper",
                x=0.99,
                yref="y2",
                y=98,
                text="Objetivo 98%",
                showarrow=False,
                yshift=-12,
                xanchor="right",
                font=dict(color="#334155", size=11),
                bgcolor="rgba(255, 255, 255, 0.85)",
            )

            fig.update_layout(
                barmode="stack",
                height=450 if gran_tiempo == "Día" else 420,
                margin=dict(l=20, r=20, t=35, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, traceorder="normal"),
                hovermode="x unified",
                xaxis=dict(
                    rangeslider=dict(visible=(gran_tiempo == "Día" and n_pts > 14), thickness=0.06),
                    tickangle=-35 if n_pts > 14 else 0,
                ),
            )
            fig.update_yaxes(title_text="Cantidad de Viajes", secondary_y=False)
            fig.update_yaxes(
                title_text="% Cobertura TMS",
                range=[0, 114],
                dtick=20,
                showgrid=False,
                secondary_y=True,
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            agg_op_t = (
                df_time.groupby(["Operacion", "Periodo_Sort", "Periodo"], as_index=False)
                .agg(
                    Viajes_WMS=("Ref_Clean", "count"),
                    Match=("_merge", lambda s: int((s == "both").sum())),
                    Gap=("_merge", lambda s: int((s == "left_only").sum())),
                )
                .sort_values(["Operacion", "Periodo_Sort"])
            )
            agg_op_t["Pct_Cobertura"] = np.where(
                agg_op_t["Viajes_WMS"] > 0,
                (agg_op_t["Match"] / agg_op_t["Viajes_WMS"] * 100).round(1),
                np.nan,
            )
            agg_op_t["Operacion_Str"] = "CD " + agg_op_t["Operacion"].astype(str)

            ordered_periods = (
                agg_op_t[["Periodo_Sort", "Periodo"]]
                .drop_duplicates()
                .sort_values("Periodo_Sort")["Periodo"]
                .tolist()
            )
            ordered_ops = sorted(agg_op_t["Operacion_Str"].unique().tolist())

            piv_pct = agg_op_t.pivot(index="Operacion_Str", columns="Periodo", values="Pct_Cobertura").reindex(
                index=ordered_ops, columns=ordered_periods
            )
            piv_wms = agg_op_t.pivot(index="Operacion_Str", columns="Periodo", values="Viajes_WMS").reindex(
                index=ordered_ops, columns=ordered_periods
            )
            piv_gap = agg_op_t.pivot(index="Operacion_Str", columns="Periodo", values="Gap").reindex(
                index=ordered_ops, columns=ordered_periods
            )

            show_cell_text = len(ordered_periods) <= 22
            text_matrix = np.where(
                piv_pct.notna(),
                piv_pct.map(lambda v: f"{v:.1f}%" if pd.notna(v) else ""),
                "S/D",
            )
            customdata = np.dstack([piv_wms.fillna(0).values, piv_gap.fillna(0).values])

            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=piv_pct.values,
                    x=ordered_periods,
                    y=ordered_ops,
                    text=text_matrix if show_cell_text else None,
                    texttemplate="%{text}" if show_cell_text else None,
                    textfont=dict(size=11),
                    xgap=2,
                    ygap=2,
                    colorscale="RdYlGn",
                    zmin=40,
                    zmax=100,
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{y} — %{x}</b><br>"
                        "Cobertura TMS: %{z:.1f}%<br>"
                        "Viajes WMS: %{customdata[0]:,.0f}<br>"
                        "Gap sin TMS: %{customdata[1]:,.0f}<extra></extra>"
                    ),
                    colorbar=dict(title="% Cob."),
                )
            )
            fig_hm.update_layout(
                height=390,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title=f"Período ({gran_tiempo})",
                yaxis_title="Almacén / Operación",
                xaxis=dict(tickangle=-35 if len(ordered_periods) > 14 else 0),
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        st.divider()


    _render_t1_temporal_fragment()

    # -------------------------------------------------------------------------
    # BLOQUE C: DETALLE DE AUDITORIA Y ALERTAS DE INTEGRIDAD (FECHAS SIN 00:00)
    # -------------------------------------------------------------------------
    st.markdown("### 3. Auditoría de Brechas y Alertas de Integridad")

    df_gap_export = (
        df_filt[df_filt["_merge"] == "left_only"][
            ["Operacion", "Fecha_Base", "Ref_Clean", "Transportista", "Tiendas_WMS", "Set_Tiendas_WMS"]
        ]
        .copy()
        .sort_values(["Operacion", "Fecha_Base", "Ref_Clean"])
    )
    df_gap_export["Fecha Reparto"] = df_gap_export["Fecha_Base"].dt.strftime("%d/%m/%Y").fillna("")
    df_gap_export["Tiendas Despachadas WMS"] = df_gap_export["Set_Tiendas_WMS"].apply(lambda x: ", ".join(x))
    df_gap_export = df_gap_export[
        ["Operacion", "Fecha Reparto", "Ref_Clean", "Transportista", "Tiendas_WMS", "Tiendas Despachadas WMS"]
    ].rename(
        columns={
            "Ref_Clean": "Ref Externa Viaje",
            "Tiendas_WMS": "Cant. Tiendas WMS",
        }
    )

    df_store_diff_export = (
        df_filt[
            (df_filt["_merge"] == "both")
            & ((df_filt["Cant_Tiendas_Faltan_TMS"] > 0) | (df_filt["Cant_Tiendas_Extra_TMS"] > 0))
        ][
            [
                "Operacion",
                "Fecha_Base",
                "Ref_Clean",
                "Transportista",
                "Tiendas_WMS",
                "Tiendas_TMS",
                "Lista_Faltan_TMS",
                "Lista_Extra_TMS",
            ]
        ]
        .copy()
        .sort_values(["Operacion", "Fecha_Base", "Ref_Clean"])
    )
    df_store_diff_export["Fecha Reparto"] = df_store_diff_export["Fecha_Base"].dt.strftime("%d/%m/%Y").fillna("")
    df_store_diff_export = df_store_diff_export[
        [
            "Operacion",
            "Fecha Reparto",
            "Ref_Clean",
            "Transportista",
            "Tiendas_WMS",
            "Tiendas_TMS",
            "Lista_Faltan_TMS",
            "Lista_Extra_TMS",
        ]
    ].rename(
        columns={
            "Ref_Clean": "Ref Externa Viaje",
            "Tiendas_WMS": "Cant. Tiendas WMS",
            "Tiendas_TMS": "Cant. Tiendas TMS",
            "Lista_Faltan_TMS": "Tiendas en WMS pero NO en TMS",
            "Lista_Extra_TMS": "Tiendas en TMS pero NO en WMS",
        }
    )

    dup_display = dup_filt.copy()
    dup_display["Fecha Reparto"] = dup_display["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
    dup_display = dup_display[
        [
            "Operacion",
            "Fecha Reparto",
            "Hora Reparto",
            "Ref_Clean",
            "Id Viaje",
            "Dominio",
            "Tipo de Camion",
            "Tiendas_Planificadas",
            "Tiendas_Con_Visita_GPS",
        ]
    ].rename(
        columns={
            "Ref_Clean": "Ref Externa Viaje",
            "Tiendas_Planificadas": "Tiendas Plan.",
            "Tiendas_Con_Visita_GPS": "Con Visita GPS",
        }
    )

    inv_display = inv_filt.copy()
    inv_display["Fecha Reparto"] = inv_display["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
    inv_display = inv_display[
        [
            "Operacion",
            "Fecha Reparto",
            "Hora Reparto",
            "Id Viaje",
            "Dominio",
            "Tipo de Camion",
            "Ref_Externa_Original",
            "Tiendas_Planificadas",
            "Observacion_Principal",
        ]
    ].rename(
        columns={
            "Ref_Externa_Original": "Ref Externa Original",
            "Tiendas_Planificadas": "Tiendas Plan.",
            "Observacion_Principal": "Observación",
        }
    )

    df_solo_tms_export = (
        df_filt[df_filt["_merge"] == "right_only"][
            ["Operacion", "Fecha_Base", "Ref_Clean", "Ids_Viaje", "Dominio", "Tipo_Camion", "Tiendas_TMS", "Set_Tiendas_TMS"]
        ]
        .copy()
        .sort_values(["Operacion", "Fecha_Base", "Ref_Clean"])
    )
    df_solo_tms_export["Fecha Reparto"] = df_solo_tms_export["Fecha_Base"].dt.strftime("%d/%m/%Y").fillna("")
    df_solo_tms_export["Tiendas en TMS"] = df_solo_tms_export["Set_Tiendas_TMS"].apply(lambda x: ", ".join(x))
    df_solo_tms_export = df_solo_tms_export[
        ["Operacion", "Fecha Reparto", "Ref_Clean", "Ids_Viaje", "Dominio", "Tipo_Camion", "Tiendas_TMS", "Tiendas en TMS"]
    ].rename(
        columns={
            "Ref_Clean": "Ref Externa Viaje",
            "Ids_Viaje": "Id Viaje UNIGIS",
            "Tipo_Camion": "Tipo Camión",
            "Tiendas_TMS": "Cant. Tiendas TMS",
        }
    )

    if st.button("⚙️ Preparar Auditoría Completa en Excel (.xlsx)", key="prep_xl_t1"):
        st.session_state["_xl_t1_bytes"] = build_audit_excel(
            df_gap_export, df_solo_tms_export, df_store_diff_export, dup_display, inv_display
        )
    if st.session_state.get("_xl_t1_bytes"):
        st.download_button(
            label="📥 Descargar Auditoría Completa en Excel (.xlsx)",
            data=st.session_state["_xl_t1_bytes"],
            file_name="Auditoria_Conciliacion_WMS_TMS.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_xl_t1",
        )

    sub_t1, sub_t_solo_tms, sub_t2, sub_t3 = st.tabs(
        [
            f"🚨 Viajes Faltantes en TMS ({len(df_gap_export)})",
            f"🚛 Viajes Solo en TMS ({len(df_solo_tms_export)})",
            f"🏪 Diferencias de Tiendas ({len(df_store_diff_export)})",
            f"⚠️ Alertas Calidad UNIGIS ({cant_dup_refs} dup | {cant_inv_trips} inv.)",
        ]
    )

    with sub_t1:
        st.caption("Viajes despachados en AMREPA (WMS) que no ingresaron o no matchearon en UNIGIS.")
        _render_searchable_dataframe(df_gap_export, key="t1_gap", placeholder="🔍 Buscar viaje, CD, transportista o tienda...")

    with sub_t_solo_tms:
        st.caption("Viajes con referencia válida presentes en UNIGIS (TMS) que no figuran en el corte de AMREPA (WMS).")
        _render_searchable_dataframe(df_solo_tms_export, key="t1_solo_tms", placeholder="🔍 Buscar viaje, dominio, CD o tienda...")

    with sub_t2:
        st.caption("Viajes que sí existen en ambos sistemas, pero difieren en las tiendas asignadas.")
        _render_searchable_dataframe(df_store_diff_export, key="t1_store_diff", placeholder="🔍 Buscar viaje, CD, transportista o tienda...")

    with sub_t3:
        st.markdown("**A. Ref Externa Viaje duplicadas en múltiples `Id Viaje` (ambos conservados como alerta)**")
        _render_searchable_dataframe(dup_display, key="t1_dup", placeholder="🔍 Buscar Ref Externa, Id Viaje, dominio o CD...")

        st.markdown("**B. Viajes descartados de UNIGIS por `Ref Externa Viaje` vacía o con formato inválido**")
        _render_searchable_dataframe(inv_display, key="t1_inv", placeholder="🔍 Buscar Id Viaje, dominio, observación o CD...")

# =============================================================================
# PLACEHOLDERS PARA PROXIMAS SOLAPAS
# =============================================================================
with tab2:
    st.subheader("Auditoría de Visitas GPS y Geocercas (Paradas en Tienda TMS)")

    tot_paradas = len(gps_filt)
    paradas_ok = int((gps_filt["Diagnostico_GPS"] == "Visitada (OK)").sum())
    paradas_ciego = int((gps_filt["Diagnostico_GPS"] == "Viaje Ciego (GPS/Unidad)").sum())
    paradas_geo = int((gps_filt["Diagnostico_GPS"] == "Falla Geocerca (Parcial)").sum())
    paradas_sin_coord = int((gps_filt["Diagnostico_GPS"] == "Sin coordenadas").sum())
    paradas_sin_dato = paradas_ciego + paradas_geo + paradas_sin_coord

    viajes_gps_tot = int(gps_filt["Id Viaje"].nunique())
    viajes_ciegos_cnt = int(
        gps_filt[gps_filt["Diagnostico_GPS"] == "Viaje Ciego (GPS/Unidad)"]["Id Viaje"].nunique()
    )
    viajes_100_ok_cnt = int(
        gps_filt.groupby("Id Viaje")["Diagnostico_GPS"]
        .apply(lambda s: int((s == "Visitada (OK)").sum()) == len(s))
        .sum()
    )

    act_tarde_df = gps_filt[gps_filt["obs_act_tarde"]]
    paradas_act_tarde_cnt = int(len(act_tarde_df))
    pct_paradas_act_tarde = (paradas_act_tarde_cnt / tot_paradas * 100) if tot_paradas > 0 else 0.0
    viajes_act_tarde_cnt = int(act_tarde_df["Id Viaje"].nunique())
    viajes_act_tarde_ok_cnt = int(
        act_tarde_df.groupby("Id Viaje")["Diagnostico_GPS"]
        .apply(lambda s: int((s == "Visitada (OK)").sum()) == len(s))
        .sum()
    )
    viajes_act_tarde_fail_cnt = viajes_act_tarde_cnt - viajes_act_tarde_ok_cnt

    geo_only_df = gps_filt[gps_filt["Diagnostico_GPS"] == "Falla Geocerca (Parcial)"]
    paradas_geo_act_ok = int((~geo_only_df["obs_act_tarde"]).sum())
    paradas_geo_act_tarde = int(geo_only_df["obs_act_tarde"].sum())

    pct_efec_gps = (paradas_ok / tot_paradas * 100) if tot_paradas > 0 else 0.0
    pct_ciego = (paradas_ciego / tot_paradas * 100) if tot_paradas > 0 else 0.0
    pct_geo = (paradas_geo / tot_paradas * 100) if tot_paradas > 0 else 0.0

    g1, g2, g3, g4, g5 = st.columns([1.0, 1.45, 1.25, 1.30, 1.20])
    with g1:
        st.markdown(
            _kpi_card_html(
                "Tiendas Planificadas",
                _fmt_int(tot_paradas),
                f"En {_fmt_int(viajes_gps_tot)} viajes TMS",
                "#475569",
                f"<b>{_fmt_int(viajes_100_ok_cnt)}</b> viajes con 100% GPS",
            ),
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            _kpi_card_html(
                "% Efectividad GPS (Paradas)",
                _fmt_pct(pct_efec_gps),
                f"{_fmt_int(paradas_ok)} visitas OK | {_fmt_int(paradas_sin_dato)} sin dato:",
                "#16a34a" if pct_efec_gps >= 90 else "#d97706",
                f"• <b>{_fmt_int(paradas_ciego)}</b> viaje ciego | <b>{_fmt_int(paradas_geo)}</b> geozona | <b>{_fmt_int(paradas_sin_coord)}</b> s/coord.",
            ),
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            _kpi_card_html(
                "Falla GPS / Unidad (Paradas)",
                _fmt_int(paradas_ciego),
                f"{_fmt_pct(pct_ciego)} del total de tiendas",
                "#dc2626" if paradas_ciego > 0 else "#16a34a",
                f"En <b>{_fmt_int(viajes_ciegos_cnt)}</b> viajes con 0% tiendas GPS",
            ),
            unsafe_allow_html=True,
        )
    with g4:
        st.markdown(
            _kpi_card_html(
                "Falla Geozona (Paradas)",
                _fmt_int(paradas_geo),
                f"{_fmt_pct(pct_geo)} del total de tiendas",
                "#d97706" if paradas_geo > 0 else "#16a34a",
                f"<b>{_fmt_int(paradas_geo_act_ok)}</b> activ. OK | <b>{_fmt_int(paradas_geo_act_tarde)}</b> activ. tarde",
            ),
            unsafe_allow_html=True,
        )
    with g5:
        st.markdown(
            _kpi_card_html(
                "Activación Tarde (Paradas)",
                _fmt_int(paradas_act_tarde_cnt),
                f"{_fmt_pct(pct_paradas_act_tarde)} del total de tiendas",
                "#475569",
                f"En <b>{_fmt_int(viajes_act_tarde_cnt)}</b> viajes (>5 km CD): <b>{_fmt_int(viajes_act_tarde_ok_cnt)}</b> OK | <b>{_fmt_int(viajes_act_tarde_fail_cnt)}</b> c/ pérdida",
            ),
            unsafe_allow_html=True,
        )

    st.divider()

    # -------------------------------------------------------------------------
    # BLOQUE 1: EFECTIVIDAD GPS POR OPERACION (CD)
    # -------------------------------------------------------------------------
    st.markdown("### 1. Efectividad GPS, Geozonas e Interfaz por Operación (CD)")

    rows_gps_op = []
    for op in sorted(gps_filt["Operacion"].dropna().unique()):
        sub = gps_filt[gps_filt["Operacion"] == op]
        v_tot = int(sub["Id Viaje"].nunique())
        v_ciegos = int(sub[sub["Diagnostico_GPS"] == "Viaje Ciego (GPS/Unidad)"]["Id Viaje"].nunique())
        v_act = int(sub[sub["obs_act_tarde"]]["Id Viaje"].nunique())
        v_err = int(sub[sub["obs_err_fin"]]["Id Viaje"].nunique())

        p_tot = len(sub)
        p_ok = int((sub["Diagnostico_GPS"] == "Visitada (OK)").sum())
        p_ciego = int((sub["Diagnostico_GPS"] == "Viaje Ciego (GPS/Unidad)").sum())
        p_geo = int((sub["Diagnostico_GPS"] == "Falla Geocerca (Parcial)").sum())
        p_sc = int((sub["Diagnostico_GPS"] == "Sin coordenadas").sum())
        efec = (p_ok / p_tot * 100) if p_tot > 0 else 0.0

        rows_gps_op.append(
            {
                "CD": str(int(op)),
                "Viajes TMS": v_tot,
                "Viajes Ciegos": v_ciegos,
                "Activ. Tarde": v_act,
                "Error Cierre": v_err,
                "Tiendas Plan.": p_tot,
                "Visitadas OK": p_ok,
                "Falla GPS": p_ciego,
                "Falla Geozona": p_geo,
                "Sin Coord.": p_sc,
                "% Efectividad GPS": round(efec, 2),
            }
        )

    df_gps_op = pd.DataFrame(rows_gps_op)
    if not df_gps_op.empty:
        tot_gps_row = pd.DataFrame(
            [
                {
                    "CD": "TOTAL",
                    "Viajes TMS": df_gps_op["Viajes TMS"].sum(),
                    "Viajes Ciegos": df_gps_op["Viajes Ciegos"].sum(),
                    "Activ. Tarde": df_gps_op["Activ. Tarde"].sum(),
                    "Error Cierre": df_gps_op["Error Cierre"].sum(),
                    "Tiendas Plan.": df_gps_op["Tiendas Plan."].sum(),
                    "Visitadas OK": df_gps_op["Visitadas OK"].sum(),
                    "Falla GPS": df_gps_op["Falla GPS"].sum(),
                    "Falla Geozona": df_gps_op["Falla Geozona"].sum(),
                    "Sin Coord.": df_gps_op["Sin Coord."].sum(),
                    "% Efectividad GPS": round(pct_efec_gps, 2),
                }
            ]
        )
        df_gps_op_disp = pd.concat([df_gps_op, tot_gps_row], ignore_index=True)

        st.dataframe(
            df_gps_op_disp,
            use_container_width=True,
            hide_index=True,
            column_config={
                "CD": st.column_config.TextColumn("CD", width="small"),
                "Viajes TMS": st.column_config.NumberColumn("Viajes TMS", format="%d", width="small"),
                "Viajes Ciegos": st.column_config.NumberColumn("Viajes Ciegos", format="%d", width="small"),
                "Activ. Tarde": st.column_config.NumberColumn("Activ. Tarde", format="%d", width="small"),
                "Error Cierre": st.column_config.NumberColumn("Error Cierre", format="%d", width="small"),
                "Tiendas Plan.": st.column_config.NumberColumn("Tiendas Plan.", format="%d", width="small"),
                "Visitadas OK": st.column_config.NumberColumn("Visitadas OK", format="%d", width="small"),
                "Falla GPS": st.column_config.NumberColumn("Falla GPS", format="%d", width="small"),
                "Falla Geozona": st.column_config.NumberColumn("Falla Geozona", format="%d", width="small"),
                "Sin Coord.": st.column_config.NumberColumn("Sin Coord.", format="%d", width="small"),
                "% Efectividad GPS": st.column_config.ProgressColumn(
                    "% Efectividad GPS",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100,
                    width="medium",
                ),
            },
        )

    st.divider()

    @_ui_fragment
    def _render_t2_temporal_fragment():
        # -------------------------------------------------------------------------
        # BLOQUE 2: EVOLUCION TEMPORAL DE EFECTIVIDAD GPS
        # -------------------------------------------------------------------------
        st.markdown("### 2. Evolución Temporal de Efectividad GPS y Fallas")

        gctrl1, gctrl2 = st.columns([1, 1.5])
        with gctrl1:
            gran_gps = st.radio(
                "Agrupar eje temporal por:",
                options=["Día", "Semana", "Mes"],
                index=1,
                horizontal=True,
                key="gran_gps",
            )
        with gctrl2:
            modo_gps = st.radio(
                "Modo de visualización:",
                options=[
                    "Consolidado (Barras por Causa + Línea %)",
                    "Abierto por Almacén (Mapa de Calor %)",
                ],
                index=0,
                horizontal=True,
                key="modo_gps",
            )

        df_gps_time = gps_filt.copy()
        ops_t2_chart_disp = (
            sorted(df_gps_time["Operacion"].dropna().astype(int).unique().tolist())
            if not df_gps_time.empty
            else []
        )
        default_ops_t2_chart = [op for op in ops_t2_chart_disp if op not in (504, 508)]
        if not default_ops_t2_chart:
            default_ops_t2_chart = ops_t2_chart_disp

        ops_t2_chart_sel = st.multiselect(
            "CDs incluidos en los gráficos de esta solapa (por defecto excluye CD 504 y CD 508):",
            options=ops_t2_chart_disp,
            default=default_ops_t2_chart,
            format_func=lambda x: f"CD {x}",
            placeholder="Seleccioná al menos un CD",
            key="s2_chart_ops_excl_sel",
        )
        if ops_t2_chart_sel and not df_gps_time.empty:
            df_gps_time = df_gps_time[df_gps_time["Operacion"].isin(ops_t2_chart_sel)].copy()
        elif not ops_t2_chart_sel:
            df_gps_time = df_gps_time.iloc[0:0].copy()

        if gran_gps == "Día" and not df_gps_time.empty:
            sems_gps_disp = (
                df_gps_time[["Semana_Sort", "Semana_Label"]]
                .drop_duplicates()
                .sort_values("Semana_Sort")["Semana_Label"]
                .tolist()
            )
            def_sems_gps = sems_gps_disp[-2:] if len(sems_gps_disp) >= 2 else sems_gps_disp

            gd1, gd2 = st.columns([2, 1])
            with gd1:
                sems_gps_sel = st.multiselect(
                    "Drill-down — Seleccioná semana(s) para abrir por día (por defecto últimas 2):",
                    options=sems_gps_disp,
                    default=def_sems_gps,
                    placeholder="Todas las semanas",
                    key="sems_gps_sel",
                )
            with gd2:
                st.write("")
                exc_guardias_gps = st.checkbox(
                    "Ocultar domingos/feriados (<50 tiendas)",
                    value=False,
                    key="exc_guardias_gps",
                )

            if sems_gps_sel:
                df_gps_time = df_gps_time[df_gps_time["Semana_Label"].isin(sems_gps_sel)].copy()
            if exc_guardias_gps and not df_gps_time.empty:
                d_cnts = df_gps_time.groupby(df_gps_time["Fecha_Reparto"].dt.floor("D"))["Id Viaje"].transform("count")
                df_gps_time = df_gps_time[d_cnts >= 50].copy()

        if gran_gps == "Día":
            df_gps_time["Periodo_Sort"] = df_gps_time["Fecha_Reparto"].dt.floor("D")
            df_gps_time["Periodo"] = (
                df_gps_time["Periodo_Sort"].dt.dayofweek.map(dias_es)
                + " "
                + df_gps_time["Periodo_Sort"].dt.strftime("%d/%m")
            )
        elif gran_gps == "Semana":
            df_gps_time["Periodo_Sort"] = df_gps_time["Semana_Sort"]
            df_gps_time["Periodo"] = df_gps_time["Semana_Label"]
        else:
            df_gps_time["Periodo_Sort"] = df_gps_time["Fecha_Reparto"].dt.to_period("M").apply(lambda p: p.start_time)
            df_gps_time["Periodo"] = df_gps_time["Periodo_Sort"].dt.strftime("%Y-%m")

        if df_gps_time.empty:
            st.info("No hay tiendas registradas en el rango y filtros seleccionados.")
        elif modo_gps == "Consolidado (Barras por Causa + Línea %)":
            agg_gt = (
                df_gps_time.groupby(["Periodo_Sort", "Periodo"], as_index=False)
                .agg(
                    Total=("Diagnostico_GPS", "count"),
                    OK=("Diagnostico_GPS", lambda s: int((s == "Visitada (OK)").sum())),
                    Geocerca=("Diagnostico_GPS", lambda s: int((s == "Falla Geocerca (Parcial)").sum())),
                    Ciego=("Diagnostico_GPS", lambda s: int((s == "Viaje Ciego (GPS/Unidad)").sum())),
                    SinCoord=("Diagnostico_GPS", lambda s: int((s == "Sin coordenadas").sum())),
                )
                .sort_values("Periodo_Sort")
            )
            agg_gt["Pct_OK"] = np.where(
                agg_gt["Total"] > 0,
                (agg_gt["OK"] / agg_gt["Total"] * 100).round(2),
                0.0,
            )

            n_pts_g = len(agg_gt)
            show_lbl_g = n_pts_g <= 16

            fig_g = make_subplots(specs=[[{"secondary_y": True}]])
            fig_g.add_trace(
                go.Bar(
                    x=agg_gt["Periodo"],
                    y=agg_gt["OK"],
                    name="Visitadas OK",
                    marker_color="#1d4ed8",
                    hovertemplate="<b>%{x}</b><br>Visitadas OK: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_g.add_trace(
                go.Bar(
                    x=agg_gt["Periodo"],
                    y=agg_gt["Geocerca"],
                    name="Falla Geocerca (Parcial)",
                    marker_color="#f59e0b",
                    hovertemplate="<b>%{x}</b><br>Falla Geocerca: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_g.add_trace(
                go.Bar(
                    x=agg_gt["Periodo"],
                    y=agg_gt["Ciego"],
                    name="Viaje Ciego (GPS/Unidad)",
                    marker_color="#dc2626",
                    hovertemplate="<b>%{x}</b><br>Viaje Ciego: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_g.add_trace(
                go.Bar(
                    x=agg_gt["Periodo"],
                    y=agg_gt["SinCoord"],
                    name="Sin Coordenadas",
                    marker_color="#64748b",
                    hovertemplate="<b>%{x}</b><br>Sin Coordenadas: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_g.add_trace(
                go.Scatter(
                    x=agg_gt["Periodo"],
                    y=agg_gt["Pct_OK"],
                    name="% Efectividad GPS",
                    mode="lines+markers",
                    line=dict(color="#16a34a", width=3.5),
                    marker=dict(
                        size=10 if show_lbl_g else 7,
                        color="#16a34a",
                        line=dict(width=2, color="#0f172a"),
                    ),
                    hovertemplate="<b>%{x}</b><br>Efectividad GPS: %{y:.2f}%<extra></extra>",
                ),
                secondary_y=True,
            )

            if show_lbl_g:
                for rt in agg_gt.itertuples(index=False):
                    fig_g.add_annotation(
                        x=rt.Periodo,
                        y=rt.Pct_OK,
                        yref="y2",
                        text=f"<b>{rt.Pct_OK:.1f}%</b>",
                        showarrow=False,
                        yshift=18,
                        font=dict(color="#0f172a", size=11),
                        bgcolor="rgba(255, 255, 255, 0.92)",
                        bordercolor="#16a34a",
                        borderwidth=1.2,
                        borderpad=3,
                    )

            fig_g.add_shape(
                type="line",
                xref="paper",
                x0=0,
                x1=1,
                yref="y2",
                y0=95,
                y1=95,
                line=dict(color="#334155", width=1.5, dash="dot"),
            )
            fig_g.add_annotation(
                xref="paper",
                x=0.99,
                yref="y2",
                y=95,
                text="Objetivo 95%",
                showarrow=False,
                yshift=-12,
                xanchor="right",
                font=dict(color="#334155", size=11),
                bgcolor="rgba(255, 255, 255, 0.85)",
            )

            fig_g.update_layout(
                barmode="stack",
                height=450 if gran_gps == "Día" else 420,
                margin=dict(l=20, r=20, t=35, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, traceorder="normal"),
                hovermode="x unified",
                xaxis=dict(
                    rangeslider=dict(visible=(gran_gps == "Día" and n_pts_g > 14), thickness=0.06),
                    tickangle=-35 if n_pts_g > 14 else 0,
                ),
            )
            fig_g.update_yaxes(title_text="Cantidad de Tiendas", secondary_y=False)
            fig_g.update_yaxes(
                title_text="% Efectividad GPS",
                range=[0, 114],
                dtick=20,
                showgrid=False,
                secondary_y=True,
            )
            st.plotly_chart(fig_g, use_container_width=True)

        else:
            agg_gop = (
                df_gps_time.groupby(["Operacion", "Periodo_Sort", "Periodo"], as_index=False)
                .agg(
                    Total=("Diagnostico_GPS", "count"),
                    OK=("Diagnostico_GPS", lambda s: int((s == "Visitada (OK)").sum())),
                    Fallas=("Diagnostico_GPS", lambda s: int((s != "Visitada (OK)").sum())),
                )
                .sort_values(["Operacion", "Periodo_Sort"])
            )
            agg_gop["Pct_OK"] = np.where(
                agg_gop["Total"] > 0,
                (agg_gop["OK"] / agg_gop["Total"] * 100).round(1),
                np.nan,
            )
            agg_gop["Operacion_Str"] = "CD " + agg_gop["Operacion"].astype(str)

            ord_per_g = (
                agg_gop[["Periodo_Sort", "Periodo"]]
                .drop_duplicates()
                .sort_values("Periodo_Sort")["Periodo"]
                .tolist()
            )
            ord_ops_g = sorted(agg_gop["Operacion_Str"].unique().tolist())

            piv_g_pct = agg_gop.pivot(index="Operacion_Str", columns="Periodo", values="Pct_OK").reindex(
                index=ord_ops_g, columns=ord_per_g
            )
            piv_g_tot = agg_gop.pivot(index="Operacion_Str", columns="Periodo", values="Total").reindex(
                index=ord_ops_g, columns=ord_per_g
            )
            piv_g_fal = agg_gop.pivot(index="Operacion_Str", columns="Periodo", values="Fallas").reindex(
                index=ord_ops_g, columns=ord_per_g
            )

            show_txt_hm_g = len(ord_per_g) <= 22
            txt_mat_g = np.where(
                piv_g_pct.notna(),
                piv_g_pct.map(lambda v: f"{v:.1f}%" if pd.notna(v) else ""),
                "S/D",
            )
            cdata_g = np.dstack([piv_g_tot.fillna(0).values, piv_g_fal.fillna(0).values])

            fig_hm_g = go.Figure(
                data=go.Heatmap(
                    z=piv_g_pct.values,
                    x=ord_per_g,
                    y=ord_ops_g,
                    text=txt_mat_g if show_txt_hm_g else None,
                    texttemplate="%{text}" if show_txt_hm_g else None,
                    textfont=dict(size=11),
                    xgap=2,
                    ygap=2,
                    colorscale="RdYlGn",
                    zmin=50,
                    zmax=100,
                    customdata=cdata_g,
                    hovertemplate=(
                        "<b>%{y} — %{x}</b><br>"
                        "Efectividad GPS: %{z:.1f}%<br>"
                        "Tiendas Plan.: %{customdata[0]:,.0f}<br>"
                        "Sin Dato GPS: %{customdata[1]:,.0f}<extra></extra>"
                    ),
                    colorbar=dict(title="% GPS"),
                )
            )
            fig_hm_g.update_layout(
                height=390,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title=f"Período ({gran_gps})",
                yaxis_title="Almacén / Operación",
                xaxis=dict(tickangle=-35 if len(ord_per_g) > 14 else 0),
            )
            st.plotly_chart(fig_hm_g, use_container_width=True)

        st.divider()


    _render_t2_temporal_fragment()

    @_ui_fragment
    def _render_t2_rankings_fragment():
        # -------------------------------------------------------------------------
        # BLOQUE 3: RANKINGS ACCIONABLES (GEOCERCAS, UNIDADES CIEGAS, SIN COORD.)
        # -------------------------------------------------------------------------
        st.markdown("### 3. Diagnóstico Accionable: Geocercas vs. Unidades Sin Señal")

        # 3A. Ranking de Tiendas por Falla de Geozona (con apertura de Activacion Tarde)
        gps_tiendas_only = gps_filt[gps_filt["Tipo de Zona"] == "Tienda"].copy()
        gps_tiendas_only["_geo_ok_act"] = (
            (gps_tiendas_only["Diagnostico_GPS"] == "Falla Geocerca (Parcial)")
            & (~gps_tiendas_only["obs_act_tarde"])
        )
        gps_tiendas_only["_geo_tarde_act"] = (
            (gps_tiendas_only["Diagnostico_GPS"] == "Falla Geocerca (Parcial)")
            & (gps_tiendas_only["obs_act_tarde"])
        )

        st_rank_all = (
            gps_tiendas_only.groupby(["Operacion", "Tienda_Cod"], as_index=False)
            .agg(
                Paradas_Plan=("Diagnostico_GPS", "count"),
                Visitadas_OK=("Diagnostico_GPS", lambda s: int((s == "Visitada (OK)").sum())),
                Falla_Geozona_Pura=("_geo_ok_act", "sum"),
                Falla_Con_Act_Tarde=("_geo_tarde_act", "sum"),
                Falla_Geocerca=("Diagnostico_GPS", lambda s: int((s == "Falla Geocerca (Parcial)").sum())),
                Falla_Viaje_Ciego=("Diagnostico_GPS", lambda s: int((s == "Viaje Ciego (GPS/Unidad)").sum())),
                Reentradas_Geocerca=("Cantidad Visitas", lambda s: int((s > 1).sum())),
            )
        )
        st_rank_all["% Falla Geozona (Activ. OK)"] = np.where(
            st_rank_all["Paradas_Plan"] > 0,
            (st_rank_all["Falla_Geozona_Pura"] / st_rank_all["Paradas_Plan"] * 100).round(1),
            0.0,
        )
        st_rank_all["% Efectividad OK"] = np.where(
            st_rank_all["Paradas_Plan"] > 0,
            (st_rank_all["Visitadas_OK"] / st_rank_all["Paradas_Plan"] * 100).round(1),
            0.0,
        )
        st_rank_all = st_rank_all.sort_values(
            ["Falla_Geozona_Pura", "% Falla Geozona (Activ. OK)", "Paradas_Plan"],
            ascending=[False, False, False],
        ).rename(
            columns={
                "Operacion": "CD",
                "Tienda_Cod": "Tienda",
                "Paradas_Plan": "Tiendas Plan.",
                "Visitadas_OK": "Visitadas OK",
                "Falla_Geozona_Pura": "Falla Geozona (Activ. OK)",
                "Falla_Con_Act_Tarde": "Falla c/ Activ. Tarde",
                "Falla_Geocerca": "Falla Parcial Total",
                "Falla_Viaje_Ciego": "Falla Viaje Ciego",
                "Reentradas_Geocerca": "Re-entradas (>1)",
            }
        )

        # 3B. Ranking de Unidades (Dominio) por Viajes Ciegos (con Tipo Vehiculo y Satelital de Nomina)
        dom_trip_lvl = (
            gps_filt.groupby(
                ["Operacion", "Dominio", "Interno", "Tipo_Vehiculo", "Satelital", "Transportista", "Id Viaje"],
                as_index=False,
            )
            .agg(
                Paradas=("Diagnostico_GPS", "count"),
                Visitadas=("Diagnostico_GPS", lambda s: int((s == "Visitada (OK)").sum())),
                Es_Ciego=("Visitadas_En_IdViaje", lambda s: int(s.iloc[0] == 0)),
            )
        )
        dom_rank_all = (
            dom_trip_lvl.groupby(
                ["Operacion", "Dominio", "Interno", "Tipo_Vehiculo", "Satelital", "Transportista"],
                as_index=False,
            )
            .agg(
                Viajes_TMS=("Id Viaje", "nunique"),
                Viajes_Ciegos=("Es_Ciego", "sum"),
                Paradas_Plan=("Paradas", "sum"),
                Paradas_OK=("Visitadas", "sum"),
            )
        )
        dom_rank_all["% Viajes Ciegos"] = np.where(
            dom_rank_all["Viajes_TMS"] > 0,
            (dom_rank_all["Viajes_Ciegos"] / dom_rank_all["Viajes_TMS"] * 100).round(1),
            0.0,
        )
        dom_rank_all["% Efectividad GPS"] = np.where(
            dom_rank_all["Paradas_Plan"] > 0,
            (dom_rank_all["Paradas_OK"] / dom_rank_all["Paradas_Plan"] * 100).round(1),
            0.0,
        )
        dom_rank_all = dom_rank_all.sort_values(
            ["Viajes_Ciegos", "% Viajes Ciegos", "Viajes_TMS"], ascending=[False, False, False]
        ).rename(
            columns={
                "Operacion": "CD",
                "Tipo_Vehiculo": "Tipo Vehículo",
                "Viajes_TMS": "Viajes TMS",
                "Viajes_Ciegos": "Viajes Ciegos",
                "Paradas_Plan": "Tiendas Plan.",
                "Paradas_OK": "Tiendas OK",
            }
        )

        # 3C. Tiendas Sin Coordenadas (agrupado por Tienda única para coincidir 1:1 con KPI)
        sin_coord_tbl = (
            gps_filt[gps_filt["Diagnostico_GPS"] == "Sin coordenadas"]
            .groupby("Tienda_Cod", as_index=False)
            .agg(
                CDs=("Operacion", lambda s: " / ".join(sorted(s.dropna().astype(int).astype(str).unique()))),
                Paradas_Afectadas=("Id Viaje", "count"),
                Viajes_Unicos=("Ref_Clean", "nunique"),
                Primera_Fecha=("Fecha_Reparto", "min"),
                Ultima_Fecha=("Fecha_Reparto", "max"),
            )
            .sort_values(["Paradas_Afectadas", "Tienda_Cod"], ascending=[False, True])
        )
        if not sin_coord_tbl.empty:
            sin_coord_tbl["Primera Fecha"] = sin_coord_tbl["Primera_Fecha"].dt.strftime("%d/%m/%Y").fillna("")
            sin_coord_tbl["Última Fecha"] = sin_coord_tbl["Ultima_Fecha"].dt.strftime("%d/%m/%Y").fillna("")
            sin_coord_tbl = sin_coord_tbl[
                ["Tienda_Cod", "CDs", "Paradas_Afectadas", "Viajes_Unicos", "Primera Fecha", "Última Fecha"]
            ].rename(
                columns={
                    "Tienda_Cod": "Tienda",
                    "CDs": "CD(s)",
                    "Paradas_Afectadas": "Tiendas Afectadas",
                    "Viajes_Unicos": "Viajes Únicos",
                }
            )
        else:
            sin_coord_tbl = pd.DataFrame(
                columns=["Tienda", "CD(s)", "Tiendas Afectadas", "Viajes Únicos", "Primera Fecha", "Última Fecha"]
            )

        # 3D. Detalle de tiendas sin GPS para consulta puntual y exportacion
        raw_fails_df = gps_filt[gps_filt["Diagnostico_GPS"] != "Visitada (OK)"].copy()
        raw_fails_df["Causa_Parada"] = np.select(
            [
                raw_fails_df["Diagnostico_GPS"] == "Sin coordenadas",
                raw_fails_df["Diagnostico_GPS"] == "Viaje Ciego (GPS/Unidad)",
                (raw_fails_df["Diagnostico_GPS"] == "Falla Geocerca (Parcial)") & (~raw_fails_df["obs_act_tarde"]),
                (raw_fails_df["Diagnostico_GPS"] == "Falla Geocerca (Parcial)") & (raw_fails_df["obs_act_tarde"]),
            ],
            [
                "Sin coordenadas",
                "Viaje Ciego (GPS/Unidad)",
                "Falla Geozona (Activ. OK)",
                "Por Activ. Tarde (>5 km)",
            ],
            default=raw_fails_df["Diagnostico_GPS"],
        )
        raw_fails_df = raw_fails_df.sort_values(["Fecha_Reparto", "Operacion", "Ref_Clean"], ascending=[False, True, True])
        raw_fails_df["Fecha Reparto"] = raw_fails_df["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
        raw_fails_df["Dist. Activ. (km)"] = raw_fails_df["Dist_Activacion_km"].round(2)

        raw_fails_export = raw_fails_df[
            [
                "Operacion",
                "Fecha Reparto",
                "Hora Reparto",
                "Ref_Clean",
                "Id Viaje",
                "Transportista",
                "Dominio",
                "Tipo_Vehiculo",
                "Tienda_Cod",
                "Dist. Activ. (km)",
                "Diagnostico_GPS",
                "Causa_Parada",
            ]
        ].rename(
            columns={
                "Operacion": "CD",
                "Ref_Clean": "Ref Externa Viaje",
                "Tipo_Vehiculo": "Tipo Vehículo",
                "Tienda_Cod": "Tienda",
                "Diagnostico_GPS": "Categoría Gráfico",
                "Causa_Parada": "Causa Raíz",
            }
        )

        # 3E. Auditoria de Salidas en CD Origen (1a fila CD - Carga)
        # Si el camion tuvo GPS en tiendas (Tiendas_OK_Viaje > 0) pero no marco estadia en CD,
        # significa que ya habia cruzado el limite de la zona del CD al llegar la activacion.
        cd_audit_df = dq_trips_filt.copy()
        cd_audit_df["Causa_CD"] = np.select(
            [
                cd_audit_df["CD_Origen_OK"],
                cd_audit_df["Tiendas_OK_Viaje"] == 0,
                (cd_audit_df["Tiendas_OK_Viaje"] > 0) & cd_audit_df["obs_act_tarde"],
                (cd_audit_df["Tiendas_OK_Viaje"] > 0)
                & (~cd_audit_df["obs_act_tarde"])
                & (cd_audit_df["Dist_Activacion_km"].fillna(0) > 0.5),
            ],
            [
                "Con Estadía CD (OK)",
                "Viaje Ciego (0% GPS en todo el viaje)",
                "Activación Tarde (>5 km — etiq. UNIGIS)",
                "Activación Tarde (0,5 a 5 km del CD)",
            ],
            default="Activación Tarde (<=0,5 km — fuera de barrera)",
        )

        cd_sin_dato_df = cd_audit_df[~cd_audit_df["CD_Origen_OK"]].copy()
        cd_sin_dato_export = cd_sin_dato_df[
            [
                "Operacion",
                "Fecha_Reparto",
                "Hora_Reparto",
                "Ref_Clean",
                "Id Viaje",
                "Dominio",
                "Tipo_Vehiculo",
                "Dist_Activacion_km",
                "Tiendas_OK_Viaje",
                "Tiendas_Plan_Viaje",
                "Causa_CD",
            ]
        ].copy().sort_values(["Operacion", "Fecha_Reparto", "Ref_Clean"])
        cd_sin_dato_export["Fecha Reparto"] = cd_sin_dato_export["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
        cd_sin_dato_export["Dist. Activación (km)"] = cd_sin_dato_export["Dist_Activacion_km"].round(2)
        cd_sin_dato_export = cd_sin_dato_export[
            [
                "Operacion",
                "Fecha Reparto",
                "Hora_Reparto",
                "Ref_Clean",
                "Id Viaje",
                "Dominio",
                "Tipo_Vehiculo",
                "Dist. Activación (km)",
                "Tiendas_OK_Viaje",
                "Tiendas_Plan_Viaje",
                "Causa_CD",
            ]
        ].rename(
            columns={
                "Operacion": "CD",
                "Hora_Reparto": "Hora Reparto",
                "Ref_Clean": "Ref Externa Viaje",
                "Tipo_Vehiculo": "Tipo Vehículo",
                "Tiendas_OK_Viaje": "Tiendas OK",
                "Tiendas_Plan_Viaje": "Tiendas Plan.",
                "Causa_CD": "Causa Sin Dato CD",
            }
        )

        if st.button("⚙️ Preparar Auditoría GPS y Geocercas en Excel (.xlsx)", key="prep_xl_t2"):
            st.session_state["_xl_t2_bytes"] = build_gps_audit_excel(
                st_rank_all, dom_rank_all, sin_coord_tbl, raw_fails_export, cd_sin_dato_export
            )
        if st.session_state.get("_xl_t2_bytes"):
            st.download_button(
                label="📥 Descargar Auditoría GPS, Geocercas y CD Origen en Excel (.xlsx)",
                data=st.session_state["_xl_t2_bytes"],
                file_name="Auditoria_GPS_y_Geocercas.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_xl_t2",
            )

        cant_geo_rec_pairs = int((st_rank_all["Falla Geozona (Activ. OK)"] >= 2).sum())
        cant_dom_ciegos = int((dom_rank_all["Viajes Ciegos"] > 0).sum())

        gtab1, gtab2, gtab3, gtab4 = st.tabs(
            [
                f"🗺️ Tiendas a Revisar Geozona ({cant_geo_rec_pairs} recurrentes)",
                f"📡 Unidades Sin Señal GPS ({cant_dom_ciegos})",
                f"🏭 Salidas en CD Origen ({len(cd_sin_dato_df):,} sin dato)",
                f"📌 Sin Coordenadas ({len(sin_coord_tbl)}) e Interfaz TMS",
            ]
        )

        with gtab1:
            st.caption(
                "Apertura completa de cada tienda: Tiendas Plan. = Visitadas OK + Falla Geozona (polígono) + "
                "Por Activ. Tarde (>5 km CD) + Falla Viaje Ciego (unidad sin GPS en todo el viaje)."
            )
            gc1, gc2 = st.columns(2)
            with gc1:
                min_fallas_geo = st.number_input(
                    "Mínimo de fallas de geozona (2 = recurrentes):",
                    min_value=1,
                    max_value=50,
                    value=2,
                    step=1,
                    key="min_fallas_geo",
                )
            with gc2:
                min_paradas_geo = st.number_input(
                    "Mínimo de tiendas planificadas en la tienda:",
                    min_value=1,
                    max_value=100,
                    value=5,
                    step=1,
                    key="min_paradas_geo",
                )

            st_geo_sub = st_rank_all[
                (st_rank_all["Falla Geozona (Activ. OK)"] >= min_fallas_geo)
                & (st_rank_all["Tiendas Plan."] >= min_paradas_geo)
            ].copy()
            st_geo_sub["% Falla Geozona"] = np.where(
                st_geo_sub["Tiendas Plan."] > 0,
                (st_geo_sub["Falla Geozona (Activ. OK)"] / st_geo_sub["Tiendas Plan."] * 100).round(1),
                0.0,
            )
            st_geo_view = (
                st_geo_sub[
                    [
                        "CD",
                        "Tienda",
                        "Tiendas Plan.",
                        "Visitadas OK",
                        "Falla Geozona (Activ. OK)",
                        "Falla c/ Activ. Tarde",
                        "Falla Viaje Ciego",
                        "Re-entradas (>1)",
                        "% Falla Geozona",
                    ]
                ]
                .sort_values(["Falla Geozona (Activ. OK)", "% Falla Geozona"], ascending=[False, False])
                .rename(
                    columns={
                        "Falla Geozona (Activ. OK)": "Falla Geozona",
                        "Falla c/ Activ. Tarde": "Por Activ. Tarde",
                    }
                )
            )

            _render_searchable_dataframe(
                st_geo_view,
                key="t2_geo",
                placeholder="🔍 Buscar CD o código de tienda...",
                column_config={
                    "CD": st.column_config.TextColumn("CD", width="small"),
                    "Tienda": st.column_config.TextColumn("Tienda", width="small"),
                    "Tiendas Plan.": st.column_config.NumberColumn("Tiendas Plan.", format="%d", width="small"),
                    "Visitadas OK": st.column_config.NumberColumn("Visitadas OK", format="%d", width="small"),
                    "Falla Geozona": st.column_config.NumberColumn("Falla Geozona", format="%d", width="small"),
                    "Por Activ. Tarde": st.column_config.NumberColumn("Por Activ. Tarde", format="%d", width="small"),
                    "Falla Viaje Ciego": st.column_config.NumberColumn("Falla Viaje Ciego", format="%d", width="small"),
                    "Re-entradas (>1)": st.column_config.NumberColumn("Re-entradas (>1)", format="%d", width="small"),
                    "% Falla Geozona": st.column_config.ProgressColumn(
                        "% Falla Geozona",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                        width="medium",
                    ),
                },
            )

            with st.expander("🔍 Ver detalle puntual de tiendas sin visita (filtrable por Fecha exacta, ej. Sáb 21/11)", expanded=False):
                fechas_disp_gps = sorted(
                    raw_fails_df["Fecha_Reparto"].dropna().dt.floor("D").unique(),
                    reverse=True,
                )
                fechas_str_opts = ["Todas"] + [pd.Timestamp(f).strftime("%d/%m/%Y") for f in fechas_disp_gps]
                df_col1, df_col2 = st.columns([1.2, 1.5])
                with df_col1:
                    fecha_puntual_sel = st.selectbox(
                        "Filtrar por Fecha Reparto:",
                        options=fechas_str_opts,
                        index=0,
                        key="s2_fecha_puntual_sel",
                    )
                with df_col2:
                    causa_puntual_sel = st.selectbox(
                        "Filtrar por Categoría / Causa:",
                        options=[
                            "Todas",
                            "Falla Geocerca (Parcial) — Total gráfico",
                            "Falla Geozona (Activ. OK)",
                            "Por Activ. Tarde (>5 km)",
                            "Viaje Ciego (GPS/Unidad)",
                            "Sin coordenadas",
                        ],
                        index=1,
                        key="s2_causa_puntual_sel",
                    )

                det_view = raw_fails_export.copy()
                if fecha_puntual_sel != "Todas":
                    det_view = det_view[det_view["Fecha Reparto"] == fecha_puntual_sel]
                if causa_puntual_sel == "Falla Geocerca (Parcial) — Total gráfico":
                    det_view = det_view[det_view["Categoría Gráfico"] == "Falla Geocerca (Parcial)"]
                elif causa_puntual_sel != "Todas":
                    det_view = det_view[det_view["Causa Raíz"] == causa_puntual_sel]

                st.caption(f"Mostrando **{len(det_view):,}** tiendas que coinciden con el filtro seleccionado.")
                st.dataframe(det_view, use_container_width=True, hide_index=True)

        with gtab2:
            st.caption(
                "Unidades (patentes) con viajes donde ninguna tienda registró entrada a geocerca (0% señal GPS en el recorrido)."
            )
            min_viajes_gps = st.number_input(
                "Mínimo de viajes realizados por la patente:",
                min_value=1,
                max_value=100,
                value=5,
                step=1,
                key="min_viajes_gps",
            )
            fleet_view = dom_rank_all[
                (dom_rank_all["Viajes TMS"] >= min_viajes_gps) & (dom_rank_all["Viajes Ciegos"] > 0)
            ]

            _render_searchable_dataframe(
                fleet_view,
                key="t2_fleet",
                placeholder="🔍 Buscar patente/dominio, interno, satelital o transportista...",
                column_config={
                    "% Viajes Ciegos": st.column_config.ProgressColumn(
                        "% Viajes Ciegos",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                        width="small",
                    ),
                    "% Efectividad GPS": st.column_config.ProgressColumn(
                        "% Efectividad GPS",
                        format="%.1f%%",
                        min_value=0,
                        max_value=100,
                        width="small",
                    ),
                },
            )

        with gtab3:
            st.caption(
                "Auditoría de captura GPS en la salida del depósito (1ª fila `CD - Carga`). "
                "Cuando la interfaz batch activa el viaje después de que el camión cruzó el límite de la geozona del CD (incluso a 100 m del centroide), "
                "UNIGIS no puede registrar la estadía de carga."
            )
            tot_cd_v = len(cd_audit_df)
            ok_cd_v = int(cd_audit_df["CD_Origen_OK"].sum())
            sin_cd_v = tot_cd_v - ok_cd_v
            pct_cd_ok_v = (ok_cd_v / tot_cd_v * 100) if tot_cd_v > 0 else 0.0

            c_cd_ciego = int((cd_audit_df["Causa_CD"] == "Viaje Ciego (0% GPS en todo el viaje)").sum())
            c_cd_act5 = int((cd_audit_df["Causa_CD"] == "Activación Tarde (>5 km — etiq. UNIGIS)").sum())
            c_cd_act05 = int((cd_audit_df["Causa_CD"] == "Activación Tarde (0,5 a 5 km del CD)").sum())
            c_cd_act_cerca = int((cd_audit_df["Causa_CD"] == "Activación Tarde (<=0,5 km — fuera de barrera)").sum())
            c_cd_act_tot = c_cd_act5 + c_cd_act05 + c_cd_act_cerca

            ck1, ck2, ck3 = st.columns([1.0, 1.65, 1.05])
            with ck1:
                st.markdown(
                    _kpi_card_html(
                        "Con Estadía en CD (OK)",
                        _fmt_int(ok_cd_v),
                        f"{_fmt_pct(pct_cd_ok_v)} de {_fmt_int(tot_cd_v)} viajes",
                        "#16a34a",
                        "Activado dentro de la geozona del CD",
                    ),
                    unsafe_allow_html=True,
                )
            with ck2:
                st.markdown(
                    _kpi_card_html(
                        "Sin Dato por Activación Tarde (Salió del CD)",
                        _fmt_int(c_cd_act_tot),
                        f"{_fmt_pct((c_cd_act_tot / tot_cd_v * 100) if tot_cd_v else 0)} (GPS OK en tiendas, pero activado fuera del CD):",
                        "#d97706",
                        f"• <b>{_fmt_int(c_cd_act_cerca)}</b> <=0,5 km | <b>{_fmt_int(c_cd_act05)}</b> 0,5-5 km | <b>{_fmt_int(c_cd_act5)}</b> >5 km",
                    ),
                    unsafe_allow_html=True,
                )
            with ck3:
                st.markdown(
                    _kpi_card_html(
                        "Viaje Ciego (0% GPS)",
                        _fmt_int(c_cd_ciego),
                        f"{_fmt_pct((c_cd_ciego / tot_cd_v * 100) if tot_cd_v else 0)} sin señal GPS",
                        "#dc2626",
                        "Sin registro en CD ni en tiendas",
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("**Resumen por Operación (CD Origen)**")
            rows_cd_orig_op = []
            for op_c, grp_c in cd_audit_df.groupby("Operacion"):
                vt = len(grp_c)
                vok = int(grp_c["CD_Origen_OK"].sum())
                vsin = vt - vok
                v_act_cerca = int((grp_c["Causa_CD"] == "Activación Tarde (<=0,5 km — fuera de barrera)").sum())
                v_act_05 = int((grp_c["Causa_CD"] == "Activación Tarde (0,5 a 5 km del CD)").sum())
                v_act_5 = int((grp_c["Causa_CD"] == "Activación Tarde (>5 km — etiq. UNIGIS)").sum())
                rows_cd_orig_op.append(
                    {
                        "CD": str(int(op_c)),
                        "Viajes TMS": vt,
                        "Con Estadía CD": vok,
                        "Sin Dato CD": vsin,
                        "Act. Tarde (<=0,5 km)": v_act_cerca,
                        "Act. Tarde (0,5-5 km)": v_act_05,
                        "Act. Tarde (>5 km)": v_act_5,
                        "Viaje Ciego": int((grp_c["Causa_CD"] == "Viaje Ciego (0% GPS en todo el viaje)").sum()),
                        "% Captura CD": round((vok / vt * 100) if vt > 0 else 0.0, 1),
                    }
                )
            df_cd_orig_op = pd.DataFrame(rows_cd_orig_op)
            if not df_cd_orig_op.empty:
                tot_cd_op = pd.DataFrame(
                    [
                        {
                            "CD": "TOTAL",
                            "Viajes TMS": df_cd_orig_op["Viajes TMS"].sum(),
                            "Con Estadía CD": df_cd_orig_op["Con Estadía CD"].sum(),
                            "Sin Dato CD": df_cd_orig_op["Sin Dato CD"].sum(),
                            "Act. Tarde (<=0,5 km)": df_cd_orig_op["Act. Tarde (<=0,5 km)"].sum(),
                            "Act. Tarde (0,5-5 km)": df_cd_orig_op["Act. Tarde (0,5-5 km)"].sum(),
                            "Act. Tarde (>5 km)": df_cd_orig_op["Act. Tarde (>5 km)"].sum(),
                            "Viaje Ciego": df_cd_orig_op["Viaje Ciego"].sum(),
                            "% Captura CD": round(pct_cd_ok_v, 1),
                        }
                    ]
                )
                df_cd_orig_op_disp = pd.concat([df_cd_orig_op, tot_cd_op], ignore_index=True)
                st.dataframe(
                    df_cd_orig_op_disp,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "% Captura CD": st.column_config.ProgressColumn(
                            "% Captura CD",
                            format="%.1f%%",
                            min_value=0,
                            max_value=100,
                            width="medium",
                        ),
                    },
                )

            with st.expander("📋 Ver detalle de viajes sin estadía en CD Origen", expanded=False):
                causa_sel_cd = st.selectbox(
                    "Filtrar por causa:",
                    options=[
                        "Todas",
                        "Activación Tarde (<=0,5 km — fuera de barrera)",
                        "Activación Tarde (0,5 a 5 km del CD)",
                        "Activación Tarde (>5 km — etiq. UNIGIS)",
                        "Viaje Ciego (0% GPS en todo el viaje)",
                    ],
                    index=0,
                    key="s2_causa_cd_sel",
                )
                view_cd_det = (
                    cd_sin_dato_export
                    if causa_sel_cd == "Todas"
                    else cd_sin_dato_export[cd_sin_dato_export["Causa Sin Dato CD"] == causa_sel_cd]
                )
                st.dataframe(view_cd_det, use_container_width=True, hide_index=True)

        with gtab4:
            st.markdown("**A. Tiendas Sin Coordenadas en Maestro UNIGIS**")
            st.dataframe(sin_coord_tbl, use_container_width=True, hide_index=True)

            st.markdown("**B. Resumen de Activación Tardía (>5 km del CD) y Error en Finalización por CD**")
            trips_int_df = (
                gps_filt.groupby(["Operacion", "Id Viaje"], as_index=False)
                .agg(
                    Dist_Act=("Dist_Activacion_km", "first"),
                    Act_Tarde=("obs_act_tarde", "max"),
                    Err_Fin=("obs_err_fin", "max"),
                )
            )
            int_cd_summary = (
                trips_int_df.groupby("Operacion", as_index=False)
                .agg(
                    Viajes_TMS=("Id Viaje", "count"),
                    Viajes_Activ_Tarde=("Act_Tarde", "sum"),
                    Dist_Mediana_Tarde_km=("Dist_Act", lambda s: round(float(s[s > 5].median()), 2) if (s > 5).any() else 0.0),
                    Dist_Max_km=("Dist_Act", lambda s: round(float(s.max()), 1) if s.notna().any() else 0.0),
                    Viajes_Error_Cierre=("Err_Fin", "sum"),
                )
                .rename(
                    columns={
                        "Operacion": "CD",
                        "Viajes_TMS": "Viajes TMS",
                        "Viajes_Activ_Tarde": "Viajes Activ. Tarde (>5 km)",
                        "Dist_Mediana_Tarde_km": "Mediana Dist. Activ. Tarde (km)",
                        "Dist_Max_km": "Máx. Dist. Activ. (km)",
                        "Viajes_Error_Cierre": "Viajes Error Cierre",
                    }
                )
            )
            st.dataframe(int_cd_summary, use_container_width=True, hide_index=True)


    _render_t2_rankings_fragment()

# =============================================================================
# SOLAPA 3: ESTADIAS Y PRODUCTIVIDAD EN TIENDA (LIMPIEZA PROPIA + EVOLUCION + TOP)
# =============================================================================
with tab3:
    @_ui_fragment
    def _render_tab3_fragment():
        st.subheader("Estadías y Productividad de Descarga en Tienda")
        st.caption(
            "Muestra independiente sobre todas las visitas a tienda con visita GPS efectiva "
            "(no descarta paradas si faltó estadía en el CD o en otra tienda del viaje). "
            "Filtrable por Período en el menú lateral y con apertura temporal o por Tienda puntual."
        )

        # Limpieza estadística automática (estándar operativo fijo)
        min_est_directo = 15
        min_est_comp = 10
        min_est_rutas = 5
        min_min100b_phys = 0.0
        max_est_cerc = 240
        max_est_lej = 360
        excl_solape_s3 = True
        bigotes_tukey_s3 = True

        # Construccion cacheada de la Base Limpia de Estadias en Tienda
        st_clean_s3, clean_stats_s3 = _clean_estadias_cached(
            dq_stores_filt,
            int(min_est_directo),
            int(min_est_comp),
            int(min_est_rutas),
            float(min_min100b_phys),
            int(max_est_cerc),
            int(max_est_lej),
            bool(excl_solape_s3),
        )
        st.session_state["_s3_clean_params"] = (
            int(min_est_directo),
            int(min_est_comp),
            int(min_est_rutas),
            float(min_min100b_phys),
            int(max_est_cerc),
            int(max_est_lej),
            bool(excl_solape_s3),
        )

        # KPIs de Limpieza + Estadía + Productividad + Fases de Puerta
        tot_vis_s3 = clean_stats_s3["tot"]
        ok_vis_s3 = len(st_clean_s3)
        excl_vis_s3 = tot_vis_s3 - ok_vis_s3
        pct_ret_s3 = (ok_vis_s3 / tot_vis_s3 * 100) if tot_vis_s3 > 0 else 0.0

        est_series = st_clean_s3["Tiempo de Estadia"].dropna()
        med_est_s3 = float(est_series.median()) if len(est_series) > 0 else 0.0
        p25_est_s3 = float(np.percentile(est_series, 25)) if len(est_series) > 0 else 0.0
        p75_est_s3 = float(np.percentile(est_series, 75)) if len(est_series) > 0 else 0.0
        p90_est_s3 = float(np.percentile(est_series, 90)) if len(est_series) > 0 else 0.0

        # Sensor de puerta trasera (timestamps ajustados de UTC a hora local Argentina UTC-3)
        if ok_vis_s3 > 0 and "dt_apertura_puerta" in st_clean_s3.columns and "dt_cierre_puerta" in st_clean_s3.columns:
            _esp_raw = (st_clean_s3["dt_apertura_puerta"] - st_clean_s3["dt_ini_real"]).dt.total_seconds() / 60.0
            _desc_raw = (st_clean_s3["dt_cierre_puerta"] - st_clean_s3["dt_apertura_puerta"]).dt.total_seconds() / 60.0
            _egr_raw = (st_clean_s3["dt_fin_real"] - st_clean_s3["dt_cierre_puerta"]).dt.total_seconds() / 60.0
            _valid_door_mask = (
                st_clean_s3["dt_apertura_puerta"].notna()
                & st_clean_s3["dt_cierre_puerta"].notna()
                & st_clean_s3["dt_ini_real"].notna()
                & st_clean_s3["dt_fin_real"].notna()
                & (_desc_raw >= 2.0)
                & (_esp_raw >= -2.0)
                & (_egr_raw >= -2.0)
            )
            st_door_ok = st_clean_s3[_valid_door_mask].copy()
            st_door_ok["Fase1_Espera_min"] = _esp_raw[_valid_door_mask].clip(lower=0.0)
            st_door_ok["Fase2_Descarga_min"] = _desc_raw[_valid_door_mask]
            st_door_ok["Fase3_Egreso_min"] = _egr_raw[_valid_door_mask].clip(lower=0.0)
            puerta_activa_cnt = int(len(st_door_ok))
        else:
            st_door_ok = pd.DataFrame()
            puerta_activa_cnt = 0

        pct_cob_puerta = (puerta_activa_cnt / ok_vis_s3 * 100) if ok_vis_s3 > 0 else 0.0
        med_f1_esp = float(st_door_ok["Fase1_Espera_min"].median()) if puerta_activa_cnt > 0 else 0.0
        p25_f1 = float(np.percentile(st_door_ok["Fase1_Espera_min"], 25)) if puerta_activa_cnt > 0 else 0.0
        p75_f1 = float(np.percentile(st_door_ok["Fase1_Espera_min"], 75)) if puerta_activa_cnt > 0 else 0.0

        med_f2_desc = float(st_door_ok["Fase2_Descarga_min"].median()) if puerta_activa_cnt > 0 else 0.0
        p25_f2 = float(np.percentile(st_door_ok["Fase2_Descarga_min"], 25)) if puerta_activa_cnt > 0 else 0.0
        p75_f2 = float(np.percentile(st_door_ok["Fase2_Descarga_min"], 75)) if puerta_activa_cnt > 0 else 0.0

        med_f3_egr = float(st_door_ok["Fase3_Egreso_min"].median()) if puerta_activa_cnt > 0 else 0.0
        p25_f3 = float(np.percentile(st_door_ok["Fase3_Egreso_min"], 25)) if puerta_activa_cnt > 0 else 0.0
        p75_f3 = float(np.percentile(st_door_ok["Fase3_Egreso_min"], 75)) if puerta_activa_cnt > 0 else 0.0

        puerta_muestra_str = (
            f" · {_fmt_int(puerta_activa_cnt)} tiendas ({_fmt_pct(pct_cob_puerta)})"
            if puerta_activa_cnt > 0
            else ""
        )
        k3_0, k3_1, k3_2, k3_3, k3_4 = st.columns([1.22, 1.05, 1.05, 1.05, 1.05])
        with k3_0:
            st.markdown(
                _kpi_card_html(
                    "Base Limpia Estadías",
                    _fmt_int(ok_vis_s3),
                    f"{_fmt_pct(pct_ret_s3)} de {_fmt_int(tot_vis_s3)} visitas OK ({_fmt_int(excl_vis_s3)} excl.)",
                    "#16a34a" if pct_ret_s3 >= 90 else "#d97706",
                    f"Piso: <b>{clean_stats_s3['corta']}</b> | Techo: <b>{clean_stats_s3['larga']}</b> | Solape: <b>{clean_stats_s3['solape']}</b>",
                ),
                unsafe_allow_html=True,
            )
        with k3_1:
            st.markdown(
                _kpi_card_html(
                    "Mediana Estadía en Tienda",
                    f"{med_est_s3:.0f} min",
                    f"P25: {p25_est_s3:.0f} min  |  P75: {p75_est_s3:.0f} min",
                    "#1d4ed8",
                    f"Percentil 90 (crítico): <b>{p90_est_s3:.0f} min</b>",
                ),
                unsafe_allow_html=True,
            )
        with k3_2:
            st.markdown(
                _kpi_card_html(
                    "1. Espera / Recepción",
                    f"{med_f1_esp:.1f} min" if puerta_activa_cnt > 0 else "S/D",
                    f"P25: {p25_f1:.0f} min  |  P75: {p75_f1:.0f} min" if puerta_activa_cnt > 0 else "Sin datos de puerta",
                    "#d97706",
                    f"Llegada tienda -> Apertura puerta{puerta_muestra_str}",
                ),
                unsafe_allow_html=True,
            )
        with k3_3:
            st.markdown(
                _kpi_card_html(
                    "2. Descarga Efectiva",
                    f"{med_f2_desc:.1f} min" if puerta_activa_cnt > 0 else "S/D",
                    f"P25: {p25_f2:.0f} min  |  P75: {p75_f2:.0f} min" if puerta_activa_cnt > 0 else "Sin datos de puerta",
                    "#16a34a",
                    f"Apertura -> Cierre puerta{puerta_muestra_str}",
                ),
                unsafe_allow_html=True,
            )
        with k3_4:
            st.markdown(
                _kpi_card_html(
                    "3. Cierre y Egreso",
                    f"{med_f3_egr:.1f} min" if puerta_activa_cnt > 0 else "S/D",
                    f"P25: {p25_f3:.0f} min  |  P75: {p75_f3:.0f} min" if puerta_activa_cnt > 0 else "Sin datos de puerta",
                    "#0f172a",
                    f"Cierre puerta -> Salida tienda{puerta_muestra_str}",
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        # -------------------------------------------------------------------------
        # BLOQUE 1: DIAGRAMAS DE CAJAS (POR SEGMENTO, TIEMPO O TIENDA PUNTUAL)
        # -------------------------------------------------------------------------
        @_ui_fragment
        def _render_s3_boxplot_fragment():
            st.markdown("### 1. Estadías por Rangos de Duración y Mediana")

            dim_map_s3 = {
                "Tipo de Viaje (1 / 2 / 3 / Rutas +3 tiendas)": "Tipo_Viaje",
                "Operación (CD)": "Operacion",
                "Localidad (Top 15 con más paradas)": "Localidad",
                "Localidad (Top 15 mayor mediana estadía)": "Localidad_Med",
                "Tipo de Vehículo (Nómina)": "Tipo_Vehiculo",
                "Categoría (Cercana vs. Lejana)": "Categoria",
                "Orden de Entrega en Ruta": "Orden_Parada_Grupo",
                "Evolución por Mes": "Evol_Mes",
                "Evolución por Semana": "Evol_Semana",
                "Evolución por Fecha (Día)": "Evol_Dia",
                "Tienda (Evolución Temporal de Tienda puntual)": "Tienda_Puntual",
                "Interno (Evolución Temporal de Interno puntual)": "Interno_Puntual",
            }
            sub_map_s3 = {
                "Sin sub-corte": None,
                "Categoría (Cercana vs. Lejana)": "Categoria",
                "Tipo de Viaje": "Tipo_Viaje",
                "Tipo de Vehículo (Nómina)": "Tipo_Vehiculo",
                "Operación (CD)": "Operacion",
            }

            # Filtros rápidos: CD, Tipo de Viaje (4 tipos estándar), Categoría y modo de barras
            cds_s3_quick_opts = ["Todos"] + (
                sorted(st_clean_s3["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                if not st_clean_s3.empty
                else []
            )
            cds_s3_ms_opts = [c for c in cds_s3_quick_opts if c != "Todos"]
            qf_c0, qf_c1, qf_c2, qf_c3 = st.columns([0.95, 1.75, 0.85, 0.8])
            with qf_c0:
                cd_filt_s3_ms = st.multiselect(
                    "CD(s):",
                    options=cds_s3_ms_opts,
                    default=[],
                    placeholder="Todos los CDs",
                    key="s3_cd_quick_ms",
                )
            with qf_c1:
                tipo_viaje_filt_s3 = st.radio(
                    "Filtrar Tipo de Viaje:",
                    options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"],
                    index=0,
                    horizontal=True,
                    key="s3_tv_quick_radio",
                )
            with qf_c2:
                cat_filt_s3 = st.radio(
                    "Categoría:",
                    options=["Todas", "Cercana", "Lejana"],
                    index=0,
                    horizontal=True,
                    key="s3_cat_quick_radio",
                )
            with qf_c3:
                modo_pct_s3 = st.radio(
                    "Mostrar barras en:",
                    options=["% del total", "Cantidad"],
                    index=0,
                    horizontal=True,
                    key="s3_modo_pct_radio",
                )

            bx_c1, bx_c2, bx_c3, bx_c4 = st.columns([1.35, 0.65, 0.65, 0.65])
            with bx_c1:
                dim_label_s3 = st.selectbox(
                    "Agrupar por (segmento, zona, localidad, período o tienda):",
                    options=list(dim_map_s3.keys()),
                    index=0,
                    key="s3_dim_sel",
                )
            with bx_c2:
                corte_1_s3 = st.number_input("Corte 1 (min):", min_value=15, max_value=180, value=60, step=15, key="s3_cut1", help="Default: 60 min (1:00 h)")
            with bx_c3:
                corte_2_s3 = st.number_input("Corte 2 (min):", min_value=30, max_value=240, value=90, step=15, key="s3_cut2", help="Default: 90 min (1:30 h)")
            with bx_c4:
                corte_3_s3 = st.number_input("Corte 3 (min):", min_value=45, max_value=360, value=120, step=15, key="s3_cut3", help="Default: 120 min (2:00 h)")

            sub_col_s3_def = "Sin sub-corte"
            sub_label_s3 = sub_col_s3_def
            excl_out_s3 = True

            dim_col = dim_map_s3[dim_label_s3]
            sub_col = sub_map_s3[sub_label_s3]
            if sub_col == dim_col:
                sub_col = None

            df_seg_summary = pd.DataFrame()
            if st_clean_s3.empty:
                st.info("No hay tiendas limpias en el rango y filtros seleccionados.")
                return df_seg_summary

            df_plot_s3 = st_clean_s3.copy()
            df_tot_plot_s3 = dq_stores_filt.copy()

            # Aplicar filtros rápidos (CD(s), Tipo de Viaje, Categoría)
            if cd_filt_s3_ms:
                cd_set_s3 = set(str(x) for x in cd_filt_s3_ms)
                df_plot_s3 = df_plot_s3[df_plot_s3["Operacion"].astype(int).astype(str).isin(cd_set_s3)].copy()
                df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Operacion"].astype(int).astype(str).isin(cd_set_s3)].copy()
            if tipo_viaje_filt_s3 != "Todos":
                df_plot_s3 = df_plot_s3[df_plot_s3["Tipo_Viaje"] == tipo_viaje_filt_s3].copy()
                df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Tipo_Viaje"] == tipo_viaje_filt_s3].copy()

            if cat_filt_s3 != "Todas":
                df_plot_s3 = df_plot_s3[df_plot_s3["Categoria"] == cat_filt_s3].copy()
                df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Categoria"] == cat_filt_s3].copy()

            if df_plot_s3.empty:
                st.info("No hay tiendas limpias para los filtros rápidos seleccionados.")
                return pd.DataFrame()

            chart_title_s3 = None
            if dim_col == "Tienda_Puntual":
                tiendas_unicas_s3 = sorted(
                    df_plot_s3["Tienda_Cod"].dropna().astype(str).unique().tolist(),
                    key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                )
                t_c1, t_c2, t_c3 = st.columns([1.1, 0.9, 1.2])
                with t_c1:
                    t_cod_sel = st.selectbox(
                        "Tienda:",
                        options=tiendas_unicas_s3,
                        index=0,
                        key="s3_tienda_puntual_sel",
                    )
                cds_para_tienda = (
                    sorted(
                        df_plot_s3[df_plot_s3["Tienda_Cod"].astype(str) == str(t_cod_sel)]["Operacion"]
                        .dropna()
                        .astype(int)
                        .astype(str)
                        .unique()
                        .tolist()
                    )
                    if t_cod_sel
                    else []
                )
                with t_c2:
                    cd_t_puntual_sel = st.selectbox(
                        "CD:",
                        options=["Todos"] + cds_para_tienda,
                        index=0,
                        key="s3_cd_tienda_puntual_sel",
                    )
                with t_c3:
                    eje_tienda_tiempo = st.radio(
                        "Eje temporal:",
                        options=["Semana", "Mes", "Fecha (Día)"],
                        index=0,
                        horizontal=True,
                        key="s3_eje_tienda_t",
                    )

                if t_cod_sel:
                    df_plot_s3 = df_plot_s3[df_plot_s3["Tienda_Cod"].astype(str) == str(t_cod_sel)].copy()
                    df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Tienda_Cod"].astype(str) == str(t_cod_sel)].copy()
                    if cd_t_puntual_sel != "Todos":
                        df_plot_s3 = df_plot_s3[df_plot_s3["Operacion"].astype(int).astype(str) == str(cd_t_puntual_sel)].copy()
                        df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Operacion"].astype(int).astype(str) == str(cd_t_puntual_sel)].copy()
                        cd_titulo_str = f"CD {cd_t_puntual_sel}"
                    else:
                        cds_de_tienda = sorted(df_plot_s3["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                        cd_titulo_str = f"CD {', '.join(cds_de_tienda)}" if cds_de_tienda else "Todos los CDs"
                    chart_title_s3 = f"{cd_titulo_str} y Tienda {t_cod_sel}"

                if eje_tienda_tiempo == "Mes":
                    active_dim = "Evol_Mes"
                elif eje_tienda_tiempo == "Fecha (Día)":
                    active_dim = "Evol_Dia"
                else:
                    active_dim = "Evol_Semana"
            elif dim_col == "Interno_Puntual":
                internos_unicos_s3 = sorted(
                    [i for i in df_plot_s3["Interno"].dropna().astype(str).unique().tolist() if i and i != "nan"],
                    key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                )
                i_c1, i_c2, i_c3 = st.columns([1.1, 0.9, 1.2])
                with i_c1:
                    int_cod_sel = st.selectbox(
                        "Interno:",
                        options=internos_unicos_s3,
                        index=0 if internos_unicos_s3 else None,
                        key="s3_interno_puntual_sel",
                    )
                cds_para_int = (
                    sorted(
                        df_plot_s3[df_plot_s3["Interno"].astype(str) == str(int_cod_sel)]["Operacion"]
                        .dropna()
                        .astype(int)
                        .astype(str)
                        .unique()
                        .tolist()
                    )
                    if int_cod_sel
                    else []
                )
                with i_c2:
                    cd_i_puntual_sel = st.selectbox(
                        "CD:",
                        options=["Todos"] + cds_para_int,
                        index=0,
                        key="s3_cd_interno_puntual_sel",
                    )
                with i_c3:
                    eje_int_tiempo = st.radio(
                        "Eje temporal:",
                        options=["Semana", "Mes", "Fecha (Día)"],
                        index=0,
                        horizontal=True,
                        key="s3_eje_int_t",
                    )
                if int_cod_sel:
                    df_plot_s3 = df_plot_s3[df_plot_s3["Interno"].astype(str) == str(int_cod_sel)].copy()
                    df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Interno"].astype(str) == str(int_cod_sel)].copy()
                    if cd_i_puntual_sel != "Todos":
                        df_plot_s3 = df_plot_s3[df_plot_s3["Operacion"].astype(int).astype(str) == str(cd_i_puntual_sel)].copy()
                        df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Operacion"].astype(int).astype(str) == str(cd_i_puntual_sel)].copy()
                        cd_i_titulo = f"CD {cd_i_puntual_sel}"
                    else:
                        cd_i_titulo = f"CD {', '.join(cds_para_int)}" if cds_para_int else "Todos los CDs"
                    chart_title_s3 = f"{cd_i_titulo} e Interno {int_cod_sel}"
                if eje_int_tiempo == "Mes":
                    active_dim = "Evol_Mes"
                elif eje_int_tiempo == "Fecha (Día)":
                    active_dim = "Evol_Dia"
                else:
                    active_dim = "Evol_Semana"
            else:
                active_dim = dim_col

            if active_dim == "Evol_Dia" and dim_col != "Tienda_Puntual":
                sems_s3_disp = (
                    df_plot_s3[["Semana_Sort", "Semana_Label"]]
                    .drop_duplicates()
                    .sort_values("Semana_Sort")["Semana_Label"]
                    .tolist()
                )
                def_sems_s3 = sems_s3_disp[-2:] if len(sems_s3_disp) >= 2 else sems_s3_disp
                sems_s3_sel = st.multiselect(
                    "Drill-down — Seleccioná semana(s) para abrir las cajas por día (por defecto últimas 2):",
                    options=sems_s3_disp,
                    default=def_sems_s3,
                    placeholder="Todas las semanas",
                    key="s3_sems_dia_sel",
                )
                if sems_s3_sel:
                    df_plot_s3 = df_plot_s3[df_plot_s3["Semana_Label"].isin(sems_s3_sel)].copy()
                    df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Semana_Label"].isin(sems_s3_sel)].copy()

            def _prep_dim_col(df_target: pd.DataFrame, col_mode: str) -> pd.DataFrame:
                d = df_target.copy()
                if col_mode == "Evol_Mes":
                    d["_p_sort"] = d["Fecha_Reparto"].dt.to_period("M").dt.start_time
                    d[col_mode] = d["_p_sort"].dt.strftime("%Y-%m")
                elif col_mode == "Evol_Semana":
                    d[col_mode] = d["Semana_Label"]
                elif col_mode == "Evol_Dia":
                    d["_p_sort"] = d["Fecha_Reparto"].dt.floor("D")
                    d[col_mode] = d["_p_sort"].dt.dayofweek.map(dias_es) + " " + d["_p_sort"].dt.strftime("%d/%m")
                elif col_mode == "Operacion":
                    d[col_mode] = "CD " + d[col_mode].astype(str)
                elif col_mode == "Orden_Parada_Grupo":
                    d[col_mode] = np.select(
                        [
                            d["Orden Visita Tienda"] == 1,
                            d["Orden Visita Tienda"] == 2,
                            d["Orden Visita Tienda"] == 3,
                            d["Orden Visita Tienda"] >= 4,
                        ],
                        ["1ª Tienda", "2ª Tienda", "3ª Tienda", "4ª+ Tienda"],
                        default="Sin orden",
                    )
                else:
                    d[col_mode] = d[col_mode].fillna("Sin dato").astype(str)
                return d

            df_plot_s3 = _prep_dim_col(df_plot_s3, active_dim)
            df_tot_plot_s3 = _prep_dim_col(df_tot_plot_s3, active_dim)
            if sub_col is not None:
                df_plot_s3 = _prep_dim_col(df_plot_s3, sub_col)
                df_tot_plot_s3 = _prep_dim_col(df_tot_plot_s3, sub_col)

            fixed_ord_s3 = None
            if active_dim == "Tipo_Viaje":
                fixed_ord_s3 = ("1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas")
            elif active_dim == "Orden_Parada_Grupo":
                fixed_ord_s3 = ("1ª Tienda", "2ª Tienda", "3ª Tienda", "4ª+ Tienda")

            nice_dim_name = {
                "Evol_Mes": "Mes",
                "Evol_Semana": "Semana",
                "Evol_Dia": "Fecha",
                "Tipo_Viaje": "Tipo de Viaje",
                "Tipo_Vehiculo": "Tipo de Vehículo",
                "Operacion": "Operación",
                "Categoria": "Categoría",
                "Orden_Parada_Grupo": "Orden Entrega",
                "Region": "Región",
                "Provincia": "Provincia",
                "Localidad": "Localidad",
                "CR": "CR",
                "Formato": "Formato",
                "Gestion": "Gestión",
            }.get(active_dim, active_dim)

            # Ordenar y limitar Localidad / Formato si hay demasiados valores
            if active_dim == "Localidad":
                top_locs = df_plot_s3["Localidad"].value_counts().head(15).index.tolist()
                df_plot_s3 = df_plot_s3[df_plot_s3["Localidad"].isin(top_locs)].copy()
                df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Localidad"].isin(top_locs)].copy()
            elif active_dim == "Localidad_Med":
                _loc_s_m = df_plot_s3.groupby("Localidad")["Tiempo de Estadia"].agg(["count", "median"])
                _top_lm = _loc_s_m[_loc_s_m["count"] >= 10].sort_values("median", ascending=False).head(15).index.tolist()
                if not _top_lm:
                    _top_lm = _loc_s_m.sort_values("median", ascending=False).head(15).index.tolist()
                df_plot_s3 = df_plot_s3[df_plot_s3["Localidad"].isin(_top_lm)].copy()
                df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Localidad"].isin(_top_lm)].copy()
                active_dim = "Localidad"
            elif active_dim == "Formato":
                top_fmts = df_plot_s3["Formato"].value_counts().head(15).index.tolist()
                df_plot_s3 = df_plot_s3[df_plot_s3["Formato"].isin(top_fmts)].copy()
                df_tot_plot_s3 = df_tot_plot_s3[df_tot_plot_s3["Formato"].isin(top_fmts)].copy()

            # Construir rangos dinámicos a partir de los 3 cortes configurados
            c1_v, c2_v, c3_v = sorted([int(corte_1_s3), int(corte_2_s3), int(corte_3_s3)])
            def _fmt_hhmm(m_val: int) -> str:
                return f"{m_val // 60}:{m_val % 60:02d}h"
            lbl_r1 = f"< {_fmt_hhmm(c1_v)}"
            lbl_r2 = f"{_fmt_hhmm(c1_v)} a {_fmt_hhmm(c2_v)}"
            lbl_r3 = f"{_fmt_hhmm(c2_v)} a {_fmt_hhmm(c3_v)}"
            lbl_r4 = f"> {_fmt_hhmm(c3_v)}"
            r_labels = [lbl_r1, lbl_r2, lbl_r3, lbl_r4]
            r_colors = {
                lbl_r1: "#16a34a",
                lbl_r2: "#2563eb",
                lbl_r3: "#f59e0b",
                lbl_r4: "#dc2626",
            }
            df_plot_s3["Rango_Estadia"] = np.select(
                [
                    df_plot_s3["Tiempo de Estadia"] < c1_v,
                    df_plot_s3["Tiempo de Estadia"] < c2_v,
                    df_plot_s3["Tiempo de Estadia"] < c3_v,
                ],
                [lbl_r1, lbl_r2, lbl_r3],
                default=lbl_r4,
            )

            # Orden del eje X
            if fixed_ord_s3 is not None:
                cat_ord_s3 = [c for c in fixed_ord_s3 if c in df_plot_s3[active_dim].unique()]
            elif active_dim in {"Evol_Mes", "Evol_Dia"} and "_p_sort" in df_plot_s3.columns:
                cat_ord_s3 = df_plot_s3[["_p_sort", active_dim]].drop_duplicates().sort_values("_p_sort")[active_dim].tolist()
            elif active_dim == "Evol_Semana" and "Semana_Sort" in df_plot_s3.columns:
                cat_ord_s3 = df_plot_s3[["Semana_Sort", active_dim]].drop_duplicates().sort_values("Semana_Sort")[active_dim].tolist()
            elif active_dim == "Operacion":
                cat_ord_s3 = sorted(df_plot_s3[active_dim].unique().tolist())
            else:
                cat_ord_s3 = df_plot_s3.groupby(active_dim)["Tiempo de Estadia"].median().sort_values(ascending=False).index.tolist()

            # Armar resumen por segmento + rangos
            tot_grp_map = df_tot_plot_s3.groupby(active_dim).size().to_dict()
            rows_rng = []
            for cv in cat_ord_s3:
                g = df_plot_s3[df_plot_s3[active_dim] == cv]
                if g.empty:
                    continue
                n_ok = int(len(g))
                n_tot = max(n_ok, int(tot_grp_map.get(cv, n_ok)))
                s_e = g["Tiempo de Estadia"].dropna()
                c_r1 = int((g["Rango_Estadia"] == lbl_r1).sum())
                c_r2 = int((g["Rango_Estadia"] == lbl_r2).sum())
                c_r3 = int((g["Rango_Estadia"] == lbl_r3).sum())
                c_r4 = int((g["Rango_Estadia"] == lbl_r4).sum())
                rows_rng.append({
                    nice_dim_name: cv,
                    "Totales": n_tot,
                    "Limpias": n_ok,
                    "% Represent.": round(n_ok / n_tot * 100, 1) if n_tot > 0 else 100.0,
                    f"Cant. {lbl_r1}": c_r1,
                    f"% {lbl_r1}": round(c_r1 / n_ok * 100, 1) if n_ok > 0 else 0.0,
                    f"Cant. {lbl_r2}": c_r2,
                    f"% {lbl_r2}": round(c_r2 / n_ok * 100, 1) if n_ok > 0 else 0.0,
                    f"Cant. {lbl_r3}": c_r3,
                    f"% {lbl_r3}": round(c_r3 / n_ok * 100, 1) if n_ok > 0 else 0.0,
                    f"Cant. {lbl_r4}": c_r4,
                    f"% {lbl_r4}": round(c_r4 / n_ok * 100, 1) if n_ok > 0 else 0.0,
                    "Mediana (min)": round(float(s_e.median()), 0) if not s_e.empty else 0.0,
                    "P90 (min)": round(float(np.percentile(s_e, 90)), 0) if not s_e.empty else 0.0,
                })
            df_seg_summary = pd.DataFrame(rows_rng)

            # 2 gráficos simples lado a lado: (1) Barras apiladas por rango | (2) Barras de Mediana (+P90)
            ch_l, ch_r = st.columns([1.25, 1.0])
            with ch_l:
                fig_rng = go.Figure()
                use_pct = (modo_pct_s3 == "% del total")
                for r_lbl in r_labels:
                    y_vals = df_seg_summary[f"% {r_lbl}"] if use_pct else df_seg_summary[f"Cant. {r_lbl}"]
                    txt_vals = [f"{v:.0f}%" if (use_pct and v >= 7) else (f"{v:,}" if (not use_pct and v > 0) else "") for v in y_vals]
                    fig_rng.add_trace(
                        go.Bar(
                            x=df_seg_summary[nice_dim_name],
                            y=y_vals,
                            name=r_lbl,
                            marker_color=r_colors[r_lbl],
                            text=txt_vals,
                            textposition="inside",
                            hovertemplate=f"<b>%{{x}}</b><br>{r_lbl}: <b>%{{y:.1f}}{'%' if use_pct else ' est.'}</b><extra></extra>",
                        )
                    )
                fig_rng.update_layout(
                    barmode="stack",
                    title=dict(text=f"Distribución por Rangos de Estadía ({modo_pct_s3})", y=0.96, yanchor="top"),
                    height=390,
                    margin=dict(l=15, r=15, t=72, b=20),
                    yaxis_title="% de Estadías" if use_pct else "Cantidad de Estadías",
                    yaxis=dict(range=[0, 102]) if use_pct else None,
                    xaxis=dict(tickangle=-30 if len(cat_ord_s3) > 7 else 0),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                )
                st.plotly_chart(fig_rng, use_container_width=True)

            with ch_r:
                fig_med = go.Figure()
                fig_med.add_trace(
                    go.Bar(
                        x=df_seg_summary[nice_dim_name],
                        y=df_seg_summary["Mediana (min)"],
                        name="Mediana (min)",
                        marker_color="#1d4ed8",
                        text=[f"{v:.0f}m" for v in df_seg_summary["Mediana (min)"]],
                        textposition="outside",
                        hovertemplate="<b>%{x}</b><br>Mediana: <b>%{y:.0f} min</b><extra></extra>",
                    )
                )
                fig_med.add_trace(
                    go.Scatter(
                        x=df_seg_summary[nice_dim_name],
                        y=df_seg_summary["P90 (min)"],
                        name="P90 (min)",
                        mode="markers",
                        marker=dict(symbol="diamond", size=9, color="#dc2626", line=dict(width=1, color="#ffffff")),
                        hovertemplate="<b>%{x}</b><br>P90 (crítico): <b>%{y:.0f} min</b><extra></extra>",
                    )
                )
                max_med_p90 = float(df_seg_summary["P90 (min)"].max()) if not df_seg_summary.empty else 120.0
                fig_med.update_layout(
                    title=dict(text="Mediana de Estadía (y P90 crítico)", y=0.96, yanchor="top"),
                    height=390,
                    margin=dict(l=15, r=15, t=72, b=20),
                    yaxis=dict(title="Minutos", range=[0, max_med_p90 * 1.18]),
                    xaxis=dict(tickangle=-30 if len(cat_ord_s3) > 7 else 0),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                )
                st.plotly_chart(fig_med, use_container_width=True)

            st.markdown("**Resumen por Segmento (Cantidades, % por Rango, Mediana y P90)**")
            st.dataframe(
                df_seg_summary,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "% Represent.": st.column_config.NumberColumn("% Represent.", format="%.1f%%"),
                    f"% {lbl_r1}": st.column_config.NumberColumn(f"% {lbl_r1}", format="%.1f%%"),
                    f"% {lbl_r2}": st.column_config.NumberColumn(f"% {lbl_r2}", format="%.1f%%"),
                    f"% {lbl_r3}": st.column_config.NumberColumn(f"% {lbl_r3}", format="%.1f%%"),
                    f"% {lbl_r4}": st.column_config.NumberColumn(f"% {lbl_r4}", format="%.1f%%"),
                },
            )

            st.markdown("#### 📋 Tabla Detalle de Estadías por Tienda - Interno")
            df_det_s3 = df_plot_s3.copy()
            df_det_s3["Fecha"] = df_det_s3["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")

            det_c0, det_c1, det_c2, det_c3, det_c4, det_c5, det_c6 = st.columns([0.78, 0.85, 0.98, 0.65, 0.65, 0.82, 0.88])
            fechas_det_opts = ["Todas"] + sorted(
                [f for f in df_det_s3["Fecha"].unique().tolist() if f],
                key=lambda x: pd.to_datetime(x, format="%d/%m/%y", errors="coerce"),
                reverse=True,
            )
            with det_c0:
                fecha_det_sel = st.selectbox("Fecha:", options=fechas_det_opts, index=0, key="s3_det_fecha_sel")
            with det_c1:
                rng_det_sel = st.selectbox("Rango:", options=["Todos"] + r_labels, index=0, key="s3_det_rng_sel")

            if fecha_det_sel != "Todas":
                df_det_s3 = df_det_s3[df_det_s3["Fecha"] == fecha_det_sel].copy()
            if rng_det_sel != "Todos":
                df_det_s3 = df_det_s3[df_det_s3["Rango_Estadia"] == rng_det_sel].copy()

            ref_det_opts = ["Todos"] + sorted(
                [r for r in df_det_s3["Ref_Clean"].dropna().astype(str).unique().tolist() if r and r != "nan"]
            )
            with det_c2:
                ref_det_sel = st.selectbox("Contador Transp.:", options=ref_det_opts, index=0, key="s3_det_ref_sel")
            if ref_det_sel != "Todos":
                df_det_s3 = df_det_s3[df_det_s3["Ref_Clean"].astype(str) == str(ref_det_sel)].copy()

            tda_det_opts = ["Todas"] + sorted(
                [t for t in df_det_s3["Tienda_Cod"].dropna().astype(str).unique().tolist() if t and t != "nan"],
                key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
            )
            int_det_opts = ["Todos"] + sorted(
                [i for i in df_det_s3["Interno"].dropna().astype(str).unique().tolist() if i and i != "nan"],
                key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
            )
            prov_det_opts = ["Todas"] + sorted(
                [p for p in df_det_s3["Provincia"].dropna().astype(str).unique().tolist() if p and p != "nan"]
            )
            with det_c3:
                tda_det_sel = st.selectbox("Tienda:", options=tda_det_opts, index=0, key="s3_det_tda_sel")
            with det_c4:
                int_det_sel = st.selectbox("Interno:", options=int_det_opts, index=0, key="s3_det_int_sel")
            with det_c5:
                prov_det_sel = st.selectbox("Provincia:", options=prov_det_opts, index=0, key="s3_det_prov_sel")

            # Filtro en cascada: si se elige una Provincia (ej. CAPITAL FEDERAL), Localidad solo muestra las de esa provincia
            if prov_det_sel != "Todas":
                df_det_s3 = df_det_s3[df_det_s3["Provincia"].astype(str) == str(prov_det_sel)].copy()
            loc_det_opts = ["Todas"] + sorted(
                [l for l in df_det_s3["Localidad"].dropna().astype(str).unique().tolist() if l and l != "nan"]
            )
            with det_c6:
                loc_det_sel = st.selectbox("Localidad:", options=loc_det_opts, index=0, key="s3_det_loc_sel")

            if tda_det_sel != "Todas":
                df_det_s3 = df_det_s3[df_det_s3["Tienda_Cod"].astype(str) == str(tda_det_sel)].copy()
            if int_det_sel != "Todos":
                df_det_s3 = df_det_s3[df_det_s3["Interno"].astype(str) == str(int_det_sel)].copy()
            if loc_det_sel != "Todas":
                df_det_s3 = df_det_s3[df_det_s3["Localidad"].astype(str) == str(loc_det_sel)].copy()

            df_det_s3["CD"] = df_det_s3["Operacion"].astype(str).str.replace("^CD ", "", regex=True)
            df_det_s3["_est_num"] = df_det_s3["Tiempo de Estadia"].round(0)
            df_det_s3["Total"] = df_det_s3["_est_num"].map(lambda v: f"{int(v)} min" if pd.notna(v) else "Sin dato")
            df_det_s3["Llegada"] = df_det_s3["dt_ini_real"].dt.strftime("%H:%M").fillna("Sin dato")
            df_det_s3["Salida"] = df_det_s3["dt_fin_real"].dt.strftime("%H:%M").fillna("Sin dato")

            # Desglose claro: horarios reales de puerta + duraciones en minutos (mostrando "Sin dato" en lugar de None)
            if "dt_apertura_puerta" in df_det_s3.columns and "dt_cierre_puerta" in df_det_s3.columns:
                _esp_d = (df_det_s3["dt_apertura_puerta"] - df_det_s3["dt_ini_real"]).dt.total_seconds() / 60.0
                _desc_d = (df_det_s3["dt_cierre_puerta"] - df_det_s3["dt_apertura_puerta"]).dt.total_seconds() / 60.0
                _egr_d = (df_det_s3["dt_fin_real"] - df_det_s3["dt_cierre_puerta"]).dt.total_seconds() / 60.0
                _ok_p = (
                    df_det_s3["dt_apertura_puerta"].notna()
                    & df_det_s3["dt_cierre_puerta"].notna()
                    & (_desc_d >= 2.0)
                    & (_esp_d >= -2.0)
                    & (_egr_d >= -2.0)
                )
                df_det_s3["Ini. Desc."] = np.where(_ok_p, df_det_s3["dt_apertura_puerta"].dt.strftime("%H:%M"), "Sin dato")
                df_det_s3["Fin Desc."] = np.where(_ok_p, df_det_s3["dt_cierre_puerta"].dt.strftime("%H:%M"), "Sin dato")
                df_det_s3["Espera"] = [f"{int(round(max(0.0, v)))} min" if ok else "Sin dato" for v, ok in zip(_esp_d, _ok_p)]
                df_det_s3["Descarga"] = [f"{int(round(v))} min" if ok else "Sin dato" for v, ok in zip(_desc_d, _ok_p)]
                df_det_s3["Post Desc."] = [f"{int(round(max(0.0, v)))} min" if ok else "Sin dato" for v, ok in zip(_egr_d, _ok_p)]
            else:
                df_det_s3["Ini. Desc."] = "Sin dato"
                df_det_s3["Fin Desc."] = "Sin dato"
                df_det_s3["Espera"] = "Sin dato"
                df_det_s3["Descarga"] = "Sin dato"
                df_det_s3["Post Desc."] = "Sin dato"

            cols_det_show_s3 = [
                "Fecha", "CD", "Ref_Clean", "Tienda_Cod", "Localidad", "Provincia", "Interno",
                "Tipo_Vehiculo", "Tipo_Viaje", "Total", "Llegada", "Ini. Desc.",
                "Fin Desc.", "Salida", "Espera", "Descarga", "Post Desc.", "Rango_Estadia",
            ]
            cols_det_show_s3 = [c for c in cols_det_show_s3 if c in df_det_s3.columns]
            st.caption(
                f"Mostrando **{len(df_det_s3):,}** estadías (ordenadas de mayor a menor duración). "
                "Primero se muestran los **horarios reales** (Llegada → Ini. Desc. → Fin Desc. → Salida) y luego la **duración de cada etapa** (Espera + Descarga + Post Desc. = Total)."
            )
            _df_det_view = df_det_s3.sort_values("_est_num", ascending=False).head(600)[cols_det_show_s3].rename(columns={
                "Ref_Clean": "Contador Transp.",
                "Tienda_Cod": "Tienda",
                "Tipo_Vehiculo": "Camión",
                "Tipo_Viaje": "Viaje",
                "Rango_Estadia": "Rango",
            })
            st.dataframe(
                _style_detalle_estadias(_df_det_view),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                    "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                    "Tienda": st.column_config.TextColumn("Tienda", pinned=True, width="small"),
                },
            )

            with st.expander("📦 Ver Diagrama de Cajas", expanded=False):
                fig_box_opt, _ = _build_grouped_boxplot_cached(
                    df_plot_s3,
                    df_tot_plot_s3,
                    val_col="Tiempo de Estadia",
                    dim_col=active_dim,
                    sub_col=None,
                    unit_suffix="min",
                    y_title="Tiempo de Estadía en Tienda (minutos)",
                    use_tukey=bool(bigotes_tukey_s3),
                    chart_title=chart_title_s3,
                    fixed_dim_order=fixed_ord_s3,
                    compute_summary_table=False,
                    nice_dim_name=nice_dim_name,
                    summary_mode="estadias",
                    exclude_outliers=True,
                )
                st.plotly_chart(fig_box_opt, use_container_width=True)

            st.divider()
            st.markdown("### 2. Fases de Estadía en Tienda (Sensor Puerta Trasera: Espera + Descarga + Egreso)")
            with st.container():
                if puerta_activa_cnt > 0:
                    st.caption(
                        "Desglose operativo sobre las tiendas limpias con sensor de puerta válido (timestamps de puerta en **hora local Argentina** "
                        "y filtrando aperturas de prueba `< 2 min`)."
                    )
                    dp_cds_opts = sorted(st_door_ok["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                    dp_qf0, dp_qf1, dp_qf2, dp_qf3 = st.columns([0.95, 1.65, 0.85, 0.85])
                    with dp_qf0:
                        dp_cds_ms = st.multiselect("CD(s) puerta:", options=dp_cds_opts, default=[], placeholder="Todos los CDs", key="s3_dp_cds_ms")
                    with dp_qf1:
                        dp_tv_sel = st.radio(
                            "Tipo de Viaje (puerta):",
                            options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"],
                            index=0,
                            horizontal=True,
                            key="s3_dp_tv_radio",
                        )
                    with dp_qf2:
                        dp_cat_sel = st.radio(
                            "Categoría (puerta):",
                            options=["Todas", "Cercana", "Lejana"],
                            index=0,
                            horizontal=True,
                            key="s3_dp_cat_radio",
                        )
                    with dp_qf3:
                        dp_modo_pct = st.radio(
                            "Mostrar barras en:",
                            options=["% del total", "Cantidad"],
                            index=0,
                            horizontal=True,
                            key="s3_dp_modo_pct",
                        )

                    dp_c1, dp_c2, dp_c3 = st.columns([1.15, 1.2, 0.7])
                    with dp_c1:
                        dp_dim_map = {
                            "Operación (CD)": "Operacion",
                            "Tipo de Viaje (1 / 2 / 3 / Rutas +3 tiendas)": "Tipo_Viaje",
                            "Categoría (Cercana vs. Lejana)": "Categoria",
                            "Tipo de Vehículo (Nómina)": "Tipo_Vehiculo",
                            "Localidad (Top 15 con más paradas)": "Localidad",
                            "Localidad (Top 15 mayor mediana estadía)": "Localidad_Med",
                            "Orden de Entrega en Ruta": "Orden_Parada_Grupo",
                            "Evolución por Mes": "Evol_Mes",
                            "Evolución por Semana": "Evol_Semana",
                            "Evolución por Fecha (Día)": "Evol_Dia",
                        }
                        dp_dim_lbl = st.selectbox(
                            "Agrupar fases de puerta por:",
                            options=list(dp_dim_map.keys()),
                            index=0,
                            key="s3_door_dim_sel",
                        )
                    with dp_c2:
                        fase_box_map = {
                            "2. Descarga Efectiva (Apertura -> Cierre puerta)": "Fase2_Descarga_min",
                            "1. Espera / Recepción (Llegada -> Apertura puerta)": "Fase1_Espera_min",
                            "3. Cierre y Egreso (Cierre puerta -> Salida tienda)": "Fase3_Egreso_min",
                        }
                        fase_box_lbl = st.selectbox(
                            "Diagrama de cajas — Seleccioná la fase a analizar:",
                            options=list(fase_box_map.keys()),
                            index=0,
                            key="s3_door_fase_box_sel",
                        )
                    with dp_c3:
                        st.write("")
                        excl_out_door = st.checkbox("Excluir atípicos", value=True, key="s3_door_excl_out")
                    dp_col = dp_dim_map[dp_dim_lbl]
                    fase_box_col = fase_box_map[fase_box_lbl]

                    df_d_grp = st_door_ok.copy()
                    df_d_tot_grp = st_clean_s3.copy()
                    if dp_cds_ms:
                        _dp_cd_set = set(str(x) for x in dp_cds_ms)
                        df_d_grp = df_d_grp[df_d_grp["Operacion"].astype(int).astype(str).isin(_dp_cd_set)].copy()
                        df_d_tot_grp = df_d_tot_grp[df_d_tot_grp["Operacion"].astype(int).astype(str).isin(_dp_cd_set)].copy()
                    if dp_tv_sel != "Todos":
                        df_d_grp = df_d_grp[df_d_grp["Tipo_Viaje"] == dp_tv_sel].copy()
                        df_d_tot_grp = df_d_tot_grp[df_d_tot_grp["Tipo_Viaje"] == dp_tv_sel].copy()
                    if dp_cat_sel != "Todas":
                        df_d_grp = df_d_grp[df_d_grp["Categoria"] == dp_cat_sel].copy()
                        df_d_tot_grp = df_d_tot_grp[df_d_tot_grp["Categoria"] == dp_cat_sel].copy()
                    if dp_col == "Operacion":
                        df_d_grp[dp_col] = "CD " + df_d_grp[dp_col].astype(str)
                        df_d_tot_grp[dp_col] = "CD " + df_d_tot_grp[dp_col].astype(str)
                    elif dp_col == "Evol_Mes":
                        df_d_grp["_p_s"] = df_d_grp["Fecha_Reparto"].dt.to_period("M").dt.start_time
                        df_d_grp[dp_col] = df_d_grp["_p_s"].dt.strftime("%Y-%m")
                        df_d_tot_grp[dp_col] = df_d_tot_grp["Fecha_Reparto"].dt.to_period("M").dt.start_time.dt.strftime("%Y-%m")
                    elif dp_col == "Evol_Semana":
                        df_d_grp[dp_col] = df_d_grp["Semana_Label"].astype(str)
                        df_d_tot_grp[dp_col] = df_d_tot_grp["Semana_Label"].astype(str)
                    elif dp_col == "Evol_Dia":
                        df_d_grp["_p_s"] = df_d_grp["Fecha_Reparto"].dt.floor("D")
                        df_d_grp[dp_col] = df_d_grp["_p_s"].dt.dayofweek.map(dias_es) + " " + df_d_grp["_p_s"].dt.strftime("%d/%m")
                        _ds_tot = df_d_tot_grp["Fecha_Reparto"].dt.floor("D")
                        df_d_tot_grp[dp_col] = _ds_tot.dt.dayofweek.map(dias_es) + " " + _ds_tot.dt.strftime("%d/%m")
                    elif dp_col == "Localidad":
                        _top_dl = df_d_grp["Localidad"].value_counts().head(15).index.tolist()
                        df_d_grp = df_d_grp[df_d_grp["Localidad"].isin(_top_dl)]
                        df_d_tot_grp = df_d_tot_grp[df_d_tot_grp["Localidad"].isin(_top_dl)]
                    elif dp_col == "Localidad_Med":
                        _ls_dm = df_d_grp.groupby("Localidad")[fase_box_col].agg(["count", "median"])
                        _top_dlm = _ls_dm[_ls_dm["count"] >= 5].sort_values("median", ascending=False).head(15).index.tolist()
                        if not _top_dlm:
                            _top_dlm = _ls_dm.sort_values("median", ascending=False).head(15).index.tolist()
                        df_d_grp = df_d_grp[df_d_grp["Localidad"].isin(_top_dlm)]
                        df_d_tot_grp = df_d_tot_grp[df_d_tot_grp["Localidad"].isin(_top_dlm)]
                        dp_col = "Localidad"
                    elif dp_col == "Orden_Parada_Grupo":
                        df_d_grp[dp_col] = df_d_grp[dp_col].fillna("Sin orden").astype(str)
                        df_d_tot_grp[dp_col] = df_d_tot_grp[dp_col].fillna("Sin orden").astype(str)
                    else:
                        df_d_grp[dp_col] = df_d_grp[dp_col].fillna("Sin dato").astype(str)
                        df_d_tot_grp[dp_col] = df_d_tot_grp[dp_col].fillna("Sin dato").astype(str)

                    fixed_ord_dp = (
                        ("1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas")
                        if dp_col == "Tipo_Viaje"
                        else (("1ª Tienda", "2ª Tienda", "3ª Tienda", "4ª+ Tienda") if dp_col == "Orden_Parada_Grupo" else None)
                    )
                    if fixed_ord_dp is not None:
                        cat_ord_dp = [c for c in fixed_ord_dp if c in df_d_grp[dp_col].unique()]
                    elif dp_col in {"Evol_Mes", "Evol_Dia"} and "_p_s" in df_d_grp.columns:
                        cat_ord_dp = df_d_grp[["_p_s", dp_col]].drop_duplicates().sort_values("_p_s")[dp_col].tolist()
                    elif dp_col == "Evol_Semana" and "Semana_Sort" in df_d_grp.columns:
                        cat_ord_dp = df_d_grp[["Semana_Sort", dp_col]].drop_duplicates().sort_values("Semana_Sort")[dp_col].tolist()
                    elif dp_col == "Operacion":
                        cat_ord_dp = sorted(df_d_grp[dp_col].unique().tolist())
                    else:
                        cat_ord_dp = df_d_grp.groupby(dp_col)[fase_box_col].median().sort_values(ascending=False).index.tolist()

                    dc_c1, dc_c2, dc_c3 = st.columns([0.9, 0.9, 1.2])
                    with dc_c1:
                        dp_cut1 = st.number_input("Corte 1 puerta (min):", min_value=5, max_value=90, value=15, step=5, key="s3_dp_cut1")
                    with dc_c2:
                        dp_cut2 = st.number_input("Corte 2 puerta (min):", min_value=10, max_value=150, value=30, step=5, key="s3_dp_cut2")
                    with dc_c3:
                        dp_cut3 = st.number_input("Corte 3 puerta (min):", min_value=20, max_value=240, value=60, step=10, key="s3_dp_cut3")
                    d1_v, d2_v, d3_v = sorted([int(dp_cut1), int(dp_cut2), int(dp_cut3)])
                    dl1, dl2, dl3, dl4 = f"< {d1_v}m", f"{d1_v}-{d2_v}m", f"{d2_v}-{d3_v}m", f"> {d3_v}m"
                    dp_labels = [dl1, dl2, dl3, dl4]
                    dp_colors = {dl1: "#16a34a", dl2: "#2563eb", dl3: "#f59e0b", dl4: "#dc2626"}
                    df_d_grp["_r_dp"] = np.select(
                        [df_d_grp[fase_box_col] < d1_v, df_d_grp[fase_box_col] < d2_v, df_d_grp[fase_box_col] < d3_v],
                        [dl1, dl2, dl3],
                        default=dl4,
                    )
                    rows_dp_g = []
                    for cv_d in cat_ord_dp:
                        gd = df_d_grp[df_d_grp[dp_col] == cv_d]
                        if gd.empty:
                            continue
                        nd = len(gd)
                        sd = gd[fase_box_col].dropna()
                        c_d1 = int((gd["_r_dp"] == dl1).sum())
                        c_d2 = int((gd["_r_dp"] == dl2).sum())
                        c_d3 = int((gd["_r_dp"] == dl3).sum())
                        c_d4 = int((gd["_r_dp"] == dl4).sum())
                        rows_dp_g.append({
                            dp_dim_lbl: cv_d,
                            f"Cant. {dl1}": c_d1,
                            f"% {dl1}": round(c_d1 / nd * 100, 1),
                            f"Cant. {dl2}": c_d2,
                            f"% {dl2}": round(c_d2 / nd * 100, 1),
                            f"Cant. {dl3}": c_d3,
                            f"% {dl3}": round(c_d3 / nd * 100, 1),
                            f"Cant. {dl4}": c_d4,
                            f"% {dl4}": round(c_d4 / nd * 100, 1),
                            "Mediana (min)": round(float(sd.median()), 1) if not sd.empty else 0.0,
                            "P90 (min)": round(float(np.percentile(sd, 90)), 1) if not sd.empty else 0.0,
                        })
                    df_dp_chart = pd.DataFrame(rows_dp_g)
                    if not df_dp_chart.empty:
                        dch_l, dch_r = st.columns([1.25, 1.0])
                        with dch_l:
                            fig_dp_rng = go.Figure()
                            dp_use_pct = (dp_modo_pct == "% del total")
                            for r_l in dp_labels:
                                yv = df_dp_chart[f"% {r_l}"] if dp_use_pct else df_dp_chart[f"Cant. {r_l}"]
                                txt_d = [f"{v:.0f}%" if (dp_use_pct and v >= 8) else (f"{int(v):,}" if (not dp_use_pct and v > 0) else "") for v in yv]
                                fig_dp_rng.add_trace(
                                    go.Bar(
                                        x=df_dp_chart[dp_dim_lbl],
                                        y=yv,
                                        name=r_l,
                                        marker_color=dp_colors[r_l],
                                        text=txt_d,
                                        textposition="inside",
                                    )
                                )
                            fig_dp_rng.update_layout(
                                barmode="stack",
                                title=dict(text=f"Rangos — {fase_box_lbl.split(' (')[0]} ({dp_modo_pct})", y=0.96, yanchor="top"),
                                height=360,
                                margin=dict(l=15, r=15, t=68, b=20),
                                yaxis=dict(title="% de Eventos", range=[0, 102]) if dp_use_pct else dict(title="Cantidad de Eventos"),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                            )
                            st.plotly_chart(fig_dp_rng, use_container_width=True)
                        with dch_r:
                            fig_dp_med = go.Figure()
                            fig_dp_med.add_trace(
                                go.Bar(
                                    x=df_dp_chart[dp_dim_lbl],
                                    y=df_dp_chart["Mediana (min)"],
                                    name="Mediana (min)",
                                    marker_color="#1d4ed8",
                                    text=[f"{v:.0f}m" for v in df_dp_chart["Mediana (min)"]],
                                    textposition="outside",
                                )
                            )
                            fig_dp_med.add_trace(
                                go.Scatter(
                                    x=df_dp_chart[dp_dim_lbl],
                                    y=df_dp_chart["P90 (min)"],
                                    name="P90 (min)",
                                    mode="markers",
                                    marker=dict(symbol="diamond", size=9, color="#dc2626", line=dict(width=1, color="#ffffff")),
                                )
                            )
                            max_dp_p90 = float(df_dp_chart["P90 (min)"].max()) if not df_dp_chart.empty else 60.0
                            fig_dp_med.update_layout(
                                title=dict(text=f"Mediana y P90 — {fase_box_lbl.split(' (')[0]}", y=0.96, yanchor="top"),
                                height=360,
                                margin=dict(l=15, r=15, t=68, b=20),
                                yaxis=dict(title="Minutos", range=[0, max_dp_p90 * 1.18]),
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                            )
                            st.plotly_chart(fig_dp_med, use_container_width=True)

                    tot_clean_by_grp = df_d_tot_grp.groupby(dp_col).size().to_dict()
                    door_rows = []
                    for k_d, g_d in df_d_grp.groupby(dp_col):
                        n_tot_d = int(tot_clean_by_grp.get(k_d, len(g_d)))
                        n_ok_d = int(len(g_d))
                        m_f1 = float(g_d["Fase1_Espera_min"].median())
                        m_f2 = float(g_d["Fase2_Descarga_min"].median())
                        m_f3 = float(g_d["Fase3_Egreso_min"].median())
                        m_est_d = float(g_d["Tiempo de Estadia"].median())
                        pct_prod_d = round((m_f2 / m_est_d * 100), 1) if m_est_d > 0 else 0.0
                        door_rows.append(
                            {
                                dp_dim_lbl: k_d,
                                "Tiendas Limpias": n_tot_d,
                                "Con Sensor Puerta": n_ok_d,
                                "% Cob. Puerta": round((n_ok_d / n_tot_d * 100) if n_tot_d > 0 else 0.0, 1),
                                "Med. Espera / Recepción (min)": round(m_f1, 1),
                                "Med. Descarga Efectiva (min)": round(m_f2, 1),
                                "Med. Cierre y Egreso (min)": round(m_f3, 1),
                                "Med. Estadía Total (min)": round(m_est_d, 0),
                                "% Tiempo Descarga": pct_prod_d,
                            }
                        )
                    df_door_res = pd.DataFrame(door_rows)
                    if not df_door_res.empty:
                        if dp_col == "Operacion":
                            df_door_res = df_door_res.sort_values(dp_dim_lbl, ascending=True).reset_index(drop=True)
                        elif dp_col == "Tipo_Viaje":
                            ord_tv_map = {"1 tienda": 0, "2 tiendas": 1, "3 tiendas": 2, "Rutas +3 tiendas": 3}
                            df_door_res["_ord"] = df_door_res[dp_dim_lbl].map(ord_tv_map).fillna(99)
                            df_door_res = df_door_res.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
                        else:
                            df_door_res = df_door_res.sort_values("Con Sensor Puerta", ascending=False).reset_index(drop=True)
                    if not df_door_res.empty:
                        fig_door = go.Figure()
                        fig_door.add_trace(
                            go.Bar(
                                x=df_door_res[dp_dim_lbl],
                                y=df_door_res["Med. Espera / Recepción (min)"],
                                name="1. Espera / Recepción",
                                marker_color="#f59e0b",
                                text=[f"{v:.0f}m" for v in df_door_res["Med. Espera / Recepción (min)"]],
                                textposition="inside",
                            )
                        )
                        fig_door.add_trace(
                            go.Bar(
                                x=df_door_res[dp_dim_lbl],
                                y=df_door_res["Med. Descarga Efectiva (min)"],
                                name="2. Descarga Efectiva (Puerta)",
                                marker_color="#16a34a",
                                text=[f"{v:.0f}m" for v in df_door_res["Med. Descarga Efectiva (min)"]],
                                textposition="inside",
                            )
                        )
                        fig_door.add_trace(
                            go.Bar(
                                x=df_door_res[dp_dim_lbl],
                                y=df_door_res["Med. Cierre y Egreso (min)"],
                                name="3. Cierre y Egreso",
                                marker_color="#1d4ed8",
                                text=[f"{v:.0f}m" for v in df_door_res["Med. Cierre y Egreso (min)"]],
                                textposition="inside",
                            )
                        )
                        fig_door.update_layout(
                            barmode="stack",
                            height=340,
                            margin=dict(l=20, r=20, t=30, b=20),
                            yaxis_title="Minutos (Mediana por Fase)",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, traceorder="normal"),
                        )
                        st.plotly_chart(fig_door, use_container_width=True)
                        st.dataframe(
                            df_door_res,
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "% Cob. Puerta": st.column_config.NumberColumn("% Cob. Puerta", format="%.1f%%"),
                                "% Tiempo Descarga": st.column_config.NumberColumn("% Tiempo Descarga", format="%.1f%%"),
                            },
                        )
                else:
                    st.info("No hay registros válidos de sensor de puerta trasera para los filtros activos.")

            st.divider()
            st.markdown("### 3. Franjas Horarias de Recepción en Tiendas")
            st.caption(
                "Cada celda muestra la **mediana de estadía (minutos)** y entre paréntesis la **cantidad de visitas** "
                "para esa **hora de entrada a zona**. Al pasar el mouse ves **cuántas tiendas únicas** y **cuántas estadías** componen ese valor."
            )
            if not df_plot_s3.empty and "dt_ini_real" in df_plot_s3.columns:
                df_frj = df_plot_s3[df_plot_s3["dt_ini_real"].notna()].copy()
                df_frj["Hora_Entrada"] = df_frj["dt_ini_real"].dt.hour

                # Filtros combinables: CD(s), Tipo de Viaje, Categoría, Provincia, Localidad (cascada), Tienda e Interno
                f_cd_opts = sorted(df_frj["Operacion"].astype(str).str.replace("^CD ", "", regex=True).unique().tolist())
                frj_f0, frj_ftv, frj_fc, frj_f1, frj_f2, frj_f3, frj_f4 = st.columns([0.85, 0.95, 0.72, 0.85, 0.9, 0.7, 0.7])
                with frj_f0:
                    frj_cds_ms = st.multiselect("CD(s):", options=f_cd_opts, default=[], placeholder="Todos", key="s3_frj_cds_ms")
                if frj_cds_ms:
                    _f_cd_set = set(str(x) for x in frj_cds_ms)
                    df_frj = df_frj[df_frj["Operacion"].astype(str).str.replace("^CD ", "", regex=True).isin(_f_cd_set)]

                with frj_ftv:
                    frj_tv_sel = st.selectbox("Tipo de Viaje:", options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], index=0, key="s3_frj_tv_sel")
                if frj_tv_sel != "Todos":
                    df_frj = df_frj[df_frj["Tipo_Viaje"].astype(str) == str(frj_tv_sel)]

                with frj_fc:
                    frj_cat_sel = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, key="s3_frj_cat_sel")
                if frj_cat_sel != "Todas":
                    df_frj = df_frj[df_frj["Categoria"].astype(str) == str(frj_cat_sel)]

                f_prov_opts = ["Todas"] + sorted([p for p in df_frj["Provincia"].dropna().astype(str).unique().tolist() if p and p != "nan"])
                with frj_f1:
                    frj_prov_sel = st.selectbox("Provincia:", options=f_prov_opts, index=0, key="s3_frj_prov_sel")
                if frj_prov_sel != "Todas":
                    df_frj = df_frj[df_frj["Provincia"].astype(str) == str(frj_prov_sel)]

                f_loc_opts = ["Todas"] + sorted([l for l in df_frj["Localidad"].dropna().astype(str).unique().tolist() if l and l != "nan"])
                with frj_f2:
                    frj_loc_sel = st.selectbox("Localidad:", options=f_loc_opts, index=0, key="s3_frj_loc_sel")
                if frj_loc_sel != "Todas":
                    df_frj = df_frj[df_frj["Localidad"].astype(str) == str(frj_loc_sel)]

                f_tda_opts = ["Todas"] + sorted(
                    [t for t in df_frj["Tienda_Cod"].dropna().astype(str).unique().tolist() if t and t != "nan"],
                    key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                )
                with frj_f3:
                    frj_tda_sel = st.selectbox("Tienda:", options=f_tda_opts, index=0, key="s3_frj_tda_sel")
                if frj_tda_sel != "Todas":
                    df_frj = df_frj[df_frj["Tienda_Cod"].astype(str) == str(frj_tda_sel)]

                f_int_opts = ["Todos"] + sorted(
                    [i for i in df_frj["Interno"].dropna().astype(str).unique().tolist() if i and i != "nan"],
                    key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                )
                with frj_f4:
                    frj_int_sel = st.selectbox("Interno:", options=f_int_opts, index=0, key="s3_frj_int_sel")
                if frj_int_sel != "Todos":
                    df_frj = df_frj[df_frj["Interno"].astype(str) == str(frj_int_sel)]

                frj_c1, frj_c2 = st.columns([1.35, 0.85])
                with frj_c1:
                    frj_dim_lbl = st.radio(
                        "Agrupar filas por:",
                        options=["Top 10 Localidades (más visitas)", "Top 10 Localidades (mayor mediana)", "Top 10 Tiendas (mayor mediana)", "Operación (CD)", "Tipo de Viaje"],
                        index=3,
                        horizontal=True,
                        key="s3_frj_dim_radio",
                    )
                with frj_c2:
                    frj_met_lbl = st.radio(
                        "Colorear por:",
                        options=["Mediana Estadía (min)", "Cantidad de Visitas"],
                        index=0,
                        horizontal=True,
                        key="s3_frj_met_radio",
                    )

                if not df_frj.empty:
                    if frj_dim_lbl == "Top 10 Localidades (más visitas)":
                        frj_col = "Localidad"
                        _top_locs_vol = df_frj["Localidad"].value_counts().head(10).index.tolist()
                        df_frj = df_frj[df_frj["Localidad"].isin(_top_locs_vol)].copy()
                    elif frj_dim_lbl == "Top 10 Localidades (mayor mediana)":
                        frj_col = "Localidad"
                        _loc_stats = df_frj.groupby("Localidad")["Tiempo de Estadia"].agg(["count", "median"])
                        _top_locs_med = _loc_stats[_loc_stats["count"] >= 10].sort_values("median", ascending=False).head(10).index.tolist()
                        if not _top_locs_med:
                            _top_locs_med = _loc_stats.sort_values("median", ascending=False).head(10).index.tolist()
                        df_frj = df_frj[df_frj["Localidad"].isin(_top_locs_med)].copy()
                    elif frj_dim_lbl == "Top 10 Tiendas (mayor mediana)":
                        frj_col = "_tda_lbl"
                        _cd_short_f = df_frj["Operacion"].astype(str).str.replace("^CD ", "", regex=True)
                        df_frj["_tda_lbl"] = "T." + df_frj["Tienda_Cod"].astype(str) + " (CD " + _cd_short_f + " · " + df_frj["Localidad"].astype(str).str[:12] + ")"
                        _tda_stats = df_frj.groupby("_tda_lbl")["Tiempo de Estadia"].agg(["count", "median"])
                        _top_tdas = _tda_stats[_tda_stats["count"] >= 5].sort_values("median", ascending=False).head(10).index.tolist()
                        if not _top_tdas:
                            _top_tdas = _tda_stats.sort_values("median", ascending=False).head(10).index.tolist()
                        df_frj = df_frj[df_frj["_tda_lbl"].isin(_top_tdas)].copy()
                    elif frj_dim_lbl == "Operación (CD)":
                        frj_col = "Operacion"
                        df_frj["Operacion"] = "CD " + df_frj["Operacion"].astype(str).str.replace("^CD ", "", regex=True)
                    else:
                        frj_col = "Tipo_Viaje"

                    piv_frj_med = df_frj.pivot_table(index=frj_col, columns="Hora_Entrada", values="Tiempo de Estadia", aggfunc="median").round(0)
                    piv_frj_cnt = df_frj.pivot_table(index=frj_col, columns="Hora_Entrada", values="Tiempo de Estadia", aggfunc="count").fillna(0).astype(int)
                    piv_frj_tda = df_frj.pivot_table(index=frj_col, columns="Hora_Entrada", values="Tienda_Cod", aggfunc="nunique").fillna(0).astype(int)

                    # Agregar fila TOTAL por hora (arriba del mapa de calor)
                    _tot_hr_med = df_frj.groupby("Hora_Entrada")["Tiempo de Estadia"].median().round(0).reindex(piv_frj_med.columns)
                    _tot_hr_cnt = df_frj.groupby("Hora_Entrada")["Tiempo de Estadia"].count().reindex(piv_frj_cnt.columns, fill_value=0).astype(int)
                    _tot_hr_tda = df_frj.groupby("Hora_Entrada")["Tienda_Cod"].nunique().reindex(piv_frj_tda.columns, fill_value=0).astype(int)
                    piv_frj_med = pd.concat([piv_frj_med, _tot_hr_med.to_frame("TOTAL").T])
                    piv_frj_cnt = pd.concat([piv_frj_cnt, _tot_hr_cnt.to_frame("TOTAL").T])
                    piv_frj_tda = pd.concat([piv_frj_tda, _tot_hr_tda.to_frame("TOTAL").T])

                    z_mat = piv_frj_med.values if frj_met_lbl.startswith("Mediana") else piv_frj_cnt.values
                    x_hrs = [f"{int(h):02d}h" for h in piv_frj_med.columns]
                    txt_mat_list = []
                    for r_idx in piv_frj_med.index:
                        row_t = []
                        for c_idx in piv_frj_med.columns:
                            mv = piv_frj_med.loc[r_idx, c_idx]
                            cv = int(piv_frj_cnt.loc[r_idx, c_idx])
                            if pd.notna(mv) and cv > 0:
                                row_t.append(f"{int(mv)}m<br>({cv})" if frj_met_lbl.startswith("Mediana") else f"{cv}")
                            else:
                                row_t.append("")
                        txt_mat_list.append(row_t)

                    cdata_frj = np.dstack([piv_frj_med.fillna(0).values, piv_frj_cnt.values, piv_frj_tda.values])
                    fig_frj = go.Figure(
                        data=go.Heatmap(
                            z=z_mat,
                            x=x_hrs,
                            y=piv_frj_med.index.tolist(),
                            text=txt_mat_list,
                            texttemplate="%{text}",
                            textfont=dict(size=9.5),
                            xgap=2,
                            ygap=2,
                            colorscale=(
                                [[0.0, "#15803d"], [0.45, "#4ade80"], [0.5, "#facc15"], [0.75, "#fb923c"], [1.0, "#dc2626"]]
                                if frj_met_lbl.startswith("Mediana")
                                else "Blues"
                            ),
                            zmin=30 if frj_met_lbl.startswith("Mediana") else None,
                            zmax=90 if frj_met_lbl.startswith("Mediana") else None,
                            colorbar=dict(title="Min (60m→90m+)" if frj_met_lbl.startswith("Mediana") else "Visitas"),
                            customdata=cdata_frj,
                            hovertemplate=(
                                "<b>%{y} — Hora %{x}</b><br>"
                                "Mediana Estadía: <b>%{customdata[0]:.0f} min</b><br>"
                                "Visitas (estadías): <b>%{customdata[1]:,.0f}</b><br>"
                                "Tiendas únicas: <b>%{customdata[2]:,.0f}</b><extra></extra>"
                            ),
                        )
                    )
                    fig_frj.update_layout(
                        height=max(320, len(piv_frj_med.index) * 34 + 90),
                        margin=dict(l=20, r=20, t=30, b=20),
                        xaxis_title="Hora de Entrada a Zona",
                        yaxis_title="",
                    )
                    st.plotly_chart(fig_frj, use_container_width=True)

                    # Tabla resumen accionable: Tiendas, Visitas, Mediana, P90, Hora Pico y tiempos muertos (puerta)
                    _has_p_frj = ("dt_apertura_puerta" in df_frj.columns) and ("dt_cierre_puerta" in df_frj.columns)
                    if _has_p_frj:
                        _esp_f = (df_frj["dt_apertura_puerta"] - df_frj["dt_ini_real"]).dt.total_seconds() / 60.0
                        _desc_f = (df_frj["dt_cierre_puerta"] - df_frj["dt_apertura_puerta"]).dt.total_seconds() / 60.0
                        _egr_f = (df_frj["dt_fin_real"] - df_frj["dt_cierre_puerta"]).dt.total_seconds() / 60.0
                        _ok_pf = df_frj["dt_apertura_puerta"].notna() & df_frj["dt_cierre_puerta"].notna() & (_desc_f >= 2.0) & (_esp_f >= -2.0) & (_egr_f >= -2.0)
                        df_frj["_esp_m"] = np.where(_ok_pf, _esp_f.clip(lower=0.0), np.nan)
                        df_frj["_desc_m"] = np.where(_ok_pf, _desc_f, np.nan)
                        df_frj["_egr_m"] = np.where(_ok_pf, _egr_f.clip(lower=0.0), np.nan)
                    else:
                        df_frj["_esp_m"] = np.nan
                        df_frj["_desc_m"] = np.nan
                        df_frj["_egr_m"] = np.nan

                    rows_frj_acc = []
                    for grp_val, g_f in df_frj.groupby(frj_col):
                        s_est_f = g_f["Tiempo de Estadia"].dropna()
                        _hr_med = g_f.groupby("Hora_Entrada")["Tiempo de Estadia"].agg(["count", "median"])
                        _hr_valid = _hr_med[_hr_med["count"] >= 3]
                        _hr_pico_row = _hr_valid.sort_values("median", ascending=False).head(1) if not _hr_valid.empty else _hr_med.sort_values("median", ascending=False).head(1)
                        _hr_pico_str = f"{int(_hr_pico_row.index[0]):02d}h ({int(round(_hr_pico_row['median'].iloc[0]))}m)" if not _hr_pico_row.empty else "Sin dato"
                        _esp_med_f = g_f["_esp_m"].dropna()
                        _desc_med_f = g_f["_desc_m"].dropna()
                        _egr_med_f = g_f["_egr_m"].dropna()
                        rows_frj_acc.append({
                            "Grupo": str(grp_val),
                            "Tiendas Únicas": int(g_f["Tienda_Cod"].nunique()),
                            "Visitas": int(len(g_f)),
                            "Mediana (min)": round(float(s_est_f.median()), 0) if not s_est_f.empty else 0.0,
                            "P90 (min)": round(float(np.percentile(s_est_f, 90)), 0) if not s_est_f.empty else 0.0,
                            "Hora Pico": _hr_pico_str,
                            "Espera (m)": f"{int(round(_esp_med_f.median()))} m" if not _esp_med_f.empty else "Sin dato",
                            "Descarga (m)": f"{int(round(_desc_med_f.median()))} m" if not _desc_med_f.empty else "Sin dato",
                            "Post Desc. (m)": f"{int(round(_egr_med_f.median()))} m" if not _egr_med_f.empty else "Sin dato",
                        })
                    frj_tbl_acc = pd.DataFrame(rows_frj_acc).sort_values("Mediana (min)", ascending=False)
                    st.dataframe(frj_tbl_acc, use_container_width=True, hide_index=True)

                    # Drill-down operativo: elegir exactamente el cuadrante (Grupo + Hora + Provincia + Localidad + Tienda + Interno + Contador Transp.)
                    st.markdown("##### 🔍 Detalle de mapa de calor")
                    dd_c1, dd_c2, dd_c3, dd_c4, dd_c5, dd_c6, dd_c7 = st.columns([0.88, 0.52, 0.72, 0.76, 0.55, 0.55, 0.9])
                    grp_opts_dd = ["Todos"] + frj_tbl_acc["Grupo"].tolist()
                    hr_opts_dd = ["Todas"] + [f"{int(h):02d}h" for h in sorted(df_frj["Hora_Entrada"].dropna().unique().tolist())]
                    with dd_c1:
                        dd_grp_sel = st.selectbox("Fila del mapa de calor:", options=grp_opts_dd, index=0, key="s3_frj_dd_grp")
                    with dd_c2:
                        dd_hr_sel = st.selectbox("Hora de Entrada:", options=hr_opts_dd, index=0, key="s3_frj_dd_hr")

                    df_dd = df_frj.copy()
                    if dd_grp_sel != "Todos":
                        df_dd = df_dd[df_dd[frj_col].astype(str) == str(dd_grp_sel)]
                    if dd_hr_sel != "Todas":
                        df_dd = df_dd[df_dd["Hora_Entrada"] == int(dd_hr_sel.replace("h", ""))]

                    prov_opts_dd = ["Todas"] + sorted([p for p in df_dd["Provincia"].dropna().astype(str).unique().tolist() if p and p != "nan"])
                    with dd_c3:
                        dd_prov_sel = st.selectbox("Provincia:", options=prov_opts_dd, index=0, key="s3_frj_dd_prov")
                    if dd_prov_sel != "Todas":
                        df_dd = df_dd[df_dd["Provincia"].astype(str) == str(dd_prov_sel)]

                    loc_opts_dd = ["Todas"] + sorted([l for l in df_dd["Localidad"].dropna().astype(str).unique().tolist() if l and l != "nan"])
                    with dd_c4:
                        dd_loc_sel = st.selectbox("Localidad:", options=loc_opts_dd, index=0, key="s3_frj_dd_loc")
                    if dd_loc_sel != "Todas":
                        df_dd = df_dd[df_dd["Localidad"].astype(str) == str(dd_loc_sel)]

                    tda_opts_dd = ["Todas"] + sorted(
                        [t for t in df_dd["Tienda_Cod"].dropna().astype(str).unique().tolist() if t and t != "nan"],
                        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                    )
                    with dd_c5:
                        dd_tda_sel = st.selectbox("Tienda:", options=tda_opts_dd, index=0, key="s3_frj_dd_tda")
                    if dd_tda_sel != "Todas":
                        df_dd = df_dd[df_dd["Tienda_Cod"].astype(str) == str(dd_tda_sel)]

                    int_opts_dd = ["Todos"] + sorted(
                        [i for i in df_dd["Interno"].dropna().astype(str).unique().tolist() if i and i != "nan"],
                        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                    )
                    with dd_c6:
                        dd_int_sel = st.selectbox("Interno:", options=int_opts_dd, index=0, key="s3_frj_dd_int")
                    if dd_int_sel != "Todos":
                        df_dd = df_dd[df_dd["Interno"].astype(str) == str(dd_int_sel)]

                    ref_opts_dd = ["Todos"] + sorted(
                        [r for r in df_dd["Ref_Clean"].dropna().astype(str).unique().tolist() if r and r != "nan"]
                    )
                    with dd_c7:
                        dd_ref_sel = st.selectbox("Contador Transp.:", options=ref_opts_dd, index=0, key="s3_frj_dd_ref")
                    if dd_ref_sel != "Todos":
                        df_dd = df_dd[df_dd["Ref_Clean"].astype(str) == str(dd_ref_sel)]

                    df_dd = df_dd.copy()
                    # Detalle visita por visita directo (sin tabla intermedia confusa)
                    if not df_dd.empty:
                        df_dd["Fecha"] = df_dd["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
                        df_dd["CD"] = df_dd["Operacion"].astype(str).str.replace("^CD ", "", regex=True)
                        df_dd["_est_dd"] = df_dd["Tiempo de Estadia"].round(0)
                        df_dd["Total"] = df_dd["_est_dd"].map(lambda v: f"{int(v)} min" if pd.notna(v) else "Sin dato")
                        df_dd["Llegada"] = df_dd["dt_ini_real"].dt.strftime("%H:%M").fillna("Sin dato")
                        df_dd["Salida"] = df_dd["dt_fin_real"].dt.strftime("%H:%M").fillna("Sin dato")
                        if _has_p_frj:
                            _esp_dd = (df_dd["dt_apertura_puerta"] - df_dd["dt_ini_real"]).dt.total_seconds() / 60.0
                            _desc_dd = (df_dd["dt_cierre_puerta"] - df_dd["dt_apertura_puerta"]).dt.total_seconds() / 60.0
                            _egr_dd = (df_dd["dt_fin_real"] - df_dd["dt_cierre_puerta"]).dt.total_seconds() / 60.0
                            _ok_pdd = df_dd["dt_apertura_puerta"].notna() & df_dd["dt_cierre_puerta"].notna() & (_desc_dd >= 2.0) & (_esp_dd >= -2.0) & (_egr_dd >= -2.0)
                            df_dd["Ini. Desc."] = np.where(_ok_pdd, df_dd["dt_apertura_puerta"].dt.strftime("%H:%M"), "Sin dato")
                            df_dd["Fin Desc."] = np.where(_ok_pdd, df_dd["dt_cierre_puerta"].dt.strftime("%H:%M"), "Sin dato")
                            df_dd["Espera"] = [f"{int(round(max(0.0, v)))} min" if ok else "Sin dato" for v, ok in zip(_esp_dd, _ok_pdd)]
                            df_dd["Descarga"] = [f"{int(round(v))} min" if ok else "Sin dato" for v, ok in zip(_desc_dd, _ok_pdd)]
                            df_dd["Post Desc."] = [f"{int(round(max(0.0, v)))} min" if ok else "Sin dato" for v, ok in zip(_egr_dd, _ok_pdd)]
                        else:
                            for _c_dd in ["Ini. Desc.", "Fin Desc.", "Espera", "Descarga", "Post Desc."]:
                                df_dd[_c_dd] = "Sin dato"
                        st.caption(f"Mostrando **{len(df_dd):,}** visitas para el filtro seleccionado (ordenadas de mayor a menor estadía).")
                        _df_dd_view = df_dd.sort_values("_est_dd", ascending=False).head(600)[[
                            "Fecha", "CD", "Ref_Clean", "Tienda_Cod", "Localidad", "Interno", "Tipo_Vehiculo", "Total",
                            "Llegada", "Ini. Desc.", "Fin Desc.", "Salida", "Espera", "Descarga", "Post Desc.",
                        ]].rename(columns={"Ref_Clean": "Contador Transp.", "Tienda_Cod": "Tienda", "Tipo_Vehiculo": "Camión"})
                        st.dataframe(
                            _style_detalle_estadias(_df_dd_view),
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                                "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                                "Tienda": st.column_config.TextColumn("Tienda", pinned=True, width="small"),
                            },
                        )
                    else:
                        st.info("No hay datos para el cuadrante seleccionado.")
                else:
                    st.info("No hay estadías para los filtros seleccionados en Franjas Horarias.")

            st.session_state["_s3_seg_summary"] = df_seg_summary

        _render_s3_boxplot_fragment()
        df_seg_summary = st.session_state.get("_s3_seg_summary", pd.DataFrame())

        st.divider()

        @_ui_fragment
        def _render_s3_tabla_maestra_tiendas_fragment():
            st.markdown("### 4. Tabla Maestra de Tiendas y Localidades (Perfil Operativo)")
            st.caption(
                "Una fila por **Tienda - CD**, **Solo Tienda (consolidada)** o **Por Localidad**, con el detalle de **estadías** (`≤ 60m` vs. `> 60m`), "
                "foco en **`% Est. >60m`**, **Mejor / Peor Franja horaria**, y medianas de **Espera**, **Descarga**, **Post Descarga** y **Tiempo Muerto** (`Espera + Post Desc.`)."
            )
            if st_clean_s3.empty:
                st.info("No hay estadías limpias para armar la Tabla Maestra.")
                return

            tm_modo_col, tm_cd_col, tm_tv_col, tm_cat_col = st.columns([1.35, 0.85, 0.9, 0.7])
            with tm_modo_col:
                tm_nivel = st.radio(
                    "Nivel de detalle:",
                    options=["Tienda - CD", "Solo Tienda (consolidada)", "Por Localidad"],
                    index=0,
                    horizontal=True,
                    key="s3_tm_nivel_radio",
                )
            _tm_cds_opts = sorted(st_clean_s3["Operacion"].dropna().astype(int).astype(str).unique().tolist())
            with tm_cd_col:
                tm_cds_ms = st.multiselect("CD(s):", options=_tm_cds_opts, default=[], placeholder="Todos", key="s3_tm_cds_ms")
            with tm_tv_col:
                tm_tv_ms = st.multiselect(
                    "Tipo de Viaje:",
                    options=["1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"],
                    default=["1 tienda", "2 tiendas", "3 tiendas"],
                    placeholder="Todos",
                    key="s3_tm_tv_ms",
                )
            with tm_cat_col:
                tm_cat_sel = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, key="s3_tm_cat_sel")

            df_tm = st_clean_s3
            if tm_cds_ms:
                df_tm = df_tm[df_tm["Operacion"].astype(int).astype(str).isin(set(str(x) for x in tm_cds_ms))]
            if tm_tv_ms:
                df_tm = df_tm[df_tm["Tipo_Viaje"].astype(str).isin(set(str(x) for x in tm_tv_ms))]
            if tm_cat_sel != "Todas":
                df_tm = df_tm[df_tm["Categoria"].astype(str) == str(tm_cat_sel)]

            tm_f1, tm_f2, tm_f3 = st.columns([1.0, 1.0, 1.0])
            _tm_prov_opts = ["Todas"] + sorted([p for p in df_tm["Provincia"].dropna().astype(str).unique().tolist() if p and p != "nan"])
            with tm_f1:
                tm_prov_sel = st.selectbox("Provincia:", options=_tm_prov_opts, index=0, key="s3_tm_prov_sel")
            if tm_prov_sel != "Todas":
                df_tm = df_tm[df_tm["Provincia"].astype(str) == str(tm_prov_sel)]

            _tm_loc_opts = ["Todas"] + sorted([l for l in df_tm["Localidad"].dropna().astype(str).unique().tolist() if l and l != "nan"])
            with tm_f2:
                tm_loc_sel = st.selectbox("Localidad:", options=_tm_loc_opts, index=0, key="s3_tm_loc_sel")
            if tm_loc_sel != "Todas":
                df_tm = df_tm[df_tm["Localidad"].astype(str) == str(tm_loc_sel)]

            _tm_tda_opts = ["Todas"] + sorted(
                [t for t in df_tm["Tienda_Cod"].dropna().astype(str).unique().tolist() if t and t != "nan"],
                key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
            )
            with tm_f3:
                tm_tda_sel = st.selectbox("Tienda:", options=_tm_tda_opts, index=0, key="s3_tm_tda_sel")
            if tm_tda_sel != "Todas":
                df_tm = df_tm[df_tm["Tienda_Cod"].astype(str) == str(tm_tda_sel)]

            if df_tm.empty:
                st.info("No hay datos para los filtros seleccionados en la Tabla Maestra.")
                return

            df_tm = df_tm.copy()
            df_tm["_hr_tm"] = df_tm["dt_ini_real"].dt.hour if "dt_ini_real" in df_tm.columns else np.nan
            _has_p_tm = ("dt_apertura_puerta" in df_tm.columns) and ("dt_cierre_puerta" in df_tm.columns)
            if _has_p_tm:
                _esp_tm = (df_tm["dt_apertura_puerta"] - df_tm["dt_ini_real"]).dt.total_seconds() / 60.0
                _desc_tm = (df_tm["dt_cierre_puerta"] - df_tm["dt_apertura_puerta"]).dt.total_seconds() / 60.0
                _egr_tm = (df_tm["dt_fin_real"] - df_tm["dt_cierre_puerta"]).dt.total_seconds() / 60.0
                _ok_ptm = df_tm["dt_apertura_puerta"].notna() & df_tm["dt_cierre_puerta"].notna() & (_desc_tm >= 2.0) & (_esp_tm >= -2.0) & (_egr_tm >= -2.0)
                df_tm["_esp_tm"] = np.where(_ok_ptm, _esp_tm.clip(lower=0.0), np.nan)
                df_tm["_desc_tm"] = np.where(_ok_ptm, _desc_tm, np.nan)
                df_tm["_egr_tm"] = np.where(_ok_ptm, _egr_tm.clip(lower=0.0), np.nan)
                df_tm["_muerto_tm"] = np.where(_ok_ptm, _esp_tm.clip(lower=0.0) + _egr_tm.clip(lower=0.0), np.nan)
            else:
                for _c in ["_esp_tm", "_desc_tm", "_egr_tm", "_muerto_tm"]:
                    df_tm[_c] = np.nan

            df_tm["_cd_s"] = df_tm["Operacion"].astype(int).astype(str)

            # Cálculo vectorizado ultrarrápido (sin loops groupby lentos)
            df_tm["_le60"] = (df_tm["Tiempo de Estadia"] <= 60).astype("int8")
            df_tm["_gt60"] = (df_tm["Tiempo de Estadia"] > 60).astype("int8")

            if tm_nivel == "Tienda - CD":
                _gkeys = ["Tienda_Cod", "_cd_s"]
            elif tm_nivel == "Solo Tienda (consolidada)":
                _gkeys = ["Tienda_Cod"]
            else:
                _gkeys = ["Localidad"]

            # 1) Agregación principal vectorizada
            _agg_dict = {
                "Provincia": ("Provincia", "first"),
                "Visitas": ("Tiempo de Estadia", "count"),
                "Est. ≤60 min": ("_le60", "sum"),
                "Est. >60 min": ("_gt60", "sum"),
                "Med.(min)": ("Tiempo de Estadia", "median"),
                "P90(min)": ("Tiempo de Estadia", lambda s: s.quantile(0.9)),
                "Espera(min)": ("_esp_tm", "median"),
                "Desc.(min)": ("_desc_tm", "median"),
                "Post(min)": ("_egr_tm", "median"),
                "T.Muerto(min)": ("_muerto_tm", "median"),
            }
            if tm_nivel == "Tienda - CD":
                _agg_dict["Localidad"] = ("Localidad", "first")
            elif tm_nivel == "Solo Tienda (consolidada)":
                _agg_dict["Localidad"] = ("Localidad", "first")
                _agg_dict["CD"] = ("_cd_s", lambda s: " / ".join(sorted(s.unique().tolist())))
            else:
                _agg_dict["Tiendas"] = ("Tienda_Cod", "nunique")

            df_tm_out = df_tm.groupby(_gkeys, as_index=False).agg(**_agg_dict)

            # 2) Mejor y Peor Franja vectorizadas sobre TODAS las horas disponibles
            _sub_hr = df_tm.dropna(subset=["_hr_tm", "Tiempo de Estadia"])
            if not _sub_hr.empty:
                _hr_agg = (
                    _sub_hr.groupby(_gkeys + ["_hr_tm"], as_index=False)
                    .agg(_cnt=("Tiempo de Estadia", "count"), _med=("Tiempo de Estadia", "median"), _tdas=("Tienda_Cod", "nunique"))
                )
                _hr_filt = _hr_agg.copy()

                _best_df = _hr_filt.sort_values(["_med", "_cnt"], ascending=[True, False]).drop_duplicates(_gkeys, keep="first")
                _worst_df = _hr_filt.sort_values(["_med", "_cnt"], ascending=[False, False]).drop_duplicates(_gkeys, keep="first")

                if tm_nivel == "Por Localidad":
                    _best_df["Mejor Franja"] = (
                        _best_df["_hr_tm"].astype(int).astype(str).str.zfill(2) + "h ("
                        + _best_df["_med"].round(0).astype(int).astype(str) + " min · "
                        + _best_df["_cnt"].astype(int).astype(str) + " vis. · "
                        + _best_df["_tdas"].astype(int).astype(str) + " tdas.)"
                    )
                    _worst_df["_w_str"] = (
                        _worst_df["_hr_tm"].astype(int).astype(str).str.zfill(2) + "h ("
                        + _worst_df["_med"].round(0).astype(int).astype(str) + " min · "
                        + _worst_df["_cnt"].astype(int).astype(str) + " vis. · "
                        + _worst_df["_tdas"].astype(int).astype(str) + " tdas.)"
                    )
                else:
                    _best_df["Mejor Franja"] = (
                        _best_df["_hr_tm"].astype(int).astype(str).str.zfill(2) + "h ("
                        + _best_df["_med"].round(0).astype(int).astype(str) + " min · "
                        + _best_df["_cnt"].astype(int).astype(str) + " vis.)"
                    )
                    _worst_df["_w_str"] = (
                        _worst_df["_hr_tm"].astype(int).astype(str).str.zfill(2) + "h ("
                        + _worst_df["_med"].round(0).astype(int).astype(str) + " min · "
                        + _worst_df["_cnt"].astype(int).astype(str) + " vis.)"
                    )

                _bw_df = _best_df[_gkeys + ["_hr_tm", "Mejor Franja"]].merge(
                    _worst_df[_gkeys + ["_hr_tm", "_w_str"]].rename(columns={"_hr_tm": "_hr_w"}),
                    on=_gkeys,
                    how="left",
                )
                _bw_df["Peor Franja"] = np.where(_bw_df["_hr_tm"] == _bw_df["_hr_w"], "Única franja", _bw_df["_w_str"])
                df_tm_out = df_tm_out.merge(_bw_df[_gkeys + ["Mejor Franja", "Peor Franja"]], on=_gkeys, how="left")
            else:
                df_tm_out["Mejor Franja"] = "S/D"
                df_tm_out["Peor Franja"] = "S/D"

            df_tm_out["% Est. >60 min"] = np.where(df_tm_out["Visitas"] > 0, (df_tm_out["Est. >60 min"] / df_tm_out["Visitas"] * 100).round(1), 0.0)
            for _rc in ["Med.(min)", "P90(min)", "Espera(min)", "Desc.(min)", "Post(min)", "T.Muerto(min)"]:
                df_tm_out[_rc] = df_tm_out[_rc].round(0)

            if tm_nivel == "Tienda - CD":
                df_tm_out = df_tm_out.rename(columns={"Tienda_Cod": "Tienda", "_cd_s": "CD"})
                _ord_cols = ["Tienda", "CD", "Localidad", "Provincia", "Visitas", "Est. ≤60 min", "Est. >60 min", "% Est. >60 min", "Med.(min)", "P90(min)", "Mejor Franja", "Peor Franja", "Espera(min)", "Desc.(min)", "Post(min)", "T.Muerto(min)"]
                df_tm_out = df_tm_out[_ord_cols].sort_values(["% Est. >60 min", "Visitas"], ascending=[False, False]).reset_index(drop=True)
            elif tm_nivel == "Solo Tienda (consolidada)":
                df_tm_out = df_tm_out.rename(columns={"Tienda_Cod": "Tienda"})
                _ord_cols = ["Tienda", "CD", "Localidad", "Provincia", "Visitas", "Est. ≤60 min", "Est. >60 min", "% Est. >60 min", "Med.(min)", "P90(min)", "Mejor Franja", "Peor Franja", "Espera(min)", "Desc.(min)", "Post(min)", "T.Muerto(min)"]
                df_tm_out = df_tm_out[_ord_cols].sort_values(["% Est. >60 min", "Visitas"], ascending=[False, False]).reset_index(drop=True)
            else:
                _ord_cols = ["Localidad", "Provincia", "Tiendas", "Visitas", "Est. ≤60 min", "Est. >60 min", "% Est. >60 min", "Med.(min)", "P90(min)", "Mejor Franja", "Peor Franja", "Espera(min)", "Desc.(min)", "Post(min)", "T.Muerto(min)"]
                df_tm_out = df_tm_out[_ord_cols].sort_values(["Visitas", "% Est. >60 min"], ascending=[False, False]).reset_index(drop=True)

            st.caption(f"Mostrando **{len(df_tm_out):,}** registros en la Tabla Maestra ({tm_nivel}). *`Mejor` y `Peor Franja` muestran solo los 2 extremos (las visitas restantes corresponden a las horas intermedias).*")
            _pin_col_tm = "Localidad" if tm_nivel == "Por Localidad" else "Tienda"
            if len(tm_tv_ms) == 1:
                _desc_std_tm = _STD_DESC_BY_TV.get(tm_tv_ms[0], (30, 50))
            elif "1 tienda" in tm_tv_ms and len(tm_tv_ms) <= 2:
                _desc_std_tm = (35, 60)
            else:
                _desc_std_tm = (30, 50)
            st.dataframe(
                _style_tabla_maestra(df_tm_out, desc_std=_desc_std_tm),
                use_container_width=True,
                hide_index=True,
                column_config={
                    _pin_col_tm: st.column_config.TextColumn(_pin_col_tm, pinned=True, width=58 if _pin_col_tm == "Tienda" else 120),
                    "CD": st.column_config.TextColumn("CD", width=48),
                    "Localidad": st.column_config.TextColumn("Localidad", width=110),
                    "Provincia": st.column_config.TextColumn("Provincia", width=95),
                    "Visitas": st.column_config.NumberColumn("Vis.", format="%d", width=46),
                    "Est. ≤60 min": st.column_config.NumberColumn("≤60m", format="%d", width=48),
                    "Est. >60 min": st.column_config.NumberColumn(">60m", format="%d", width=48),
                    "% Est. >60 min": st.column_config.ProgressColumn(
                        "% >60m",
                        format="%.0f%%",
                        min_value=0,
                        max_value=100,
                        width=76,
                    ),
                    "Med.(min)": st.column_config.NumberColumn("Med.", format="%d", width=48),
                    "P90(min)": st.column_config.NumberColumn("P90", format="%d", width=48),
                    "Mejor Franja": st.column_config.TextColumn("Mejor Franja", width=128, help="Hora con menor mediana"),
                    "Peor Franja": st.column_config.TextColumn("Peor Franja", width=128, help="Hora con mayor mediana"),
                    "Espera(min)": st.column_config.NumberColumn("Esp.", format="%d", width=48),
                    "Desc.(min)": st.column_config.NumberColumn("Desc.", format="%d", width=48, help=f"Estándar actual: ≤{_desc_std_tm[0]}m verde | ≤{_desc_std_tm[1]}m amarillo | >{_desc_std_tm[1]}m rojo"),
                    "Post(min)": st.column_config.NumberColumn("Post", format="%d", width=48),
                    "T.Muerto(min)": st.column_config.NumberColumn("T.Mue.", help="Mediana de (Espera + Post Descarga)", format="%d", width=52),
                },
            )

        _render_s3_tabla_maestra_tiendas_fragment()
        st.divider()

        @_ui_fragment
        def _render_s3_ranking_fragment():
            # -------------------------------------------------------------------------
            # BLOQUE 5: TOP TIENDAS (MAYOR DEMORA vs. MENOR ESTADIA)
            # -------------------------------------------------------------------------
            st.markdown("### 5. Ranking de Tiendas: Mayor Demora vs. Menor Estadía (vs. Mediana del Segmento)")
            st.caption(
                "Compara la **Mediana de Estadía** de cada tienda contra la **Mediana del Segmento** (`Tipo de Viaje` + `Categoría`), "
                "mostrando el segmento exacto contra el que se compara y las **Visitas Totales** vs. **Visitas Limpias**."
            )

            cds_rk_opts = (
                sorted(st_clean_s3["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                if not st_clean_s3.empty
                else []
            )

            rk_c0, rk_c1, rk_c2, rk_c3, rk_c4 = st.columns([1.05, 0.75, 0.85, 1.15, 0.9])
            with rk_c0:
                filtro_cds_rk_ms = st.multiselect(
                    "Filtrar por CD(s):",
                    options=cds_rk_opts,
                    default=[],
                    placeholder="Todos los CDs",
                    key="s3_cd_rk_ms",
                )
            with rk_c1:
                top_n_rk = st.selectbox(
                    "Cantidad Top:",
                    options=[10, 15, 20, 30, 50],
                    index=1,
                    key="s3_top_n_rk",
                )
            with rk_c2:
                min_vis_rk = st.number_input(
                    "Mín. visitas limpias:",
                    min_value=1,
                    max_value=100,
                    value=5,
                    step=1,
                    key="s3_min_vis_rk",
                )
            with rk_c3:
                filtro_tv_rk = st.selectbox(
                    "Filtrar por Tipo de Viaje:",
                    options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"],
                    index=0,
                    key="s3_tv_rk",
                )
            with rk_c4:
                filtro_cat_rk = st.selectbox(
                    "Filtrar por Categoría:",
                    options=["Todas", "Cercana", "Lejana"],
                    index=0,
                    key="s3_cat_rk",
                )

            orden_top_rk = st.radio(
                "Ordenar ranking completo por:",
                options=[
                    "Demora Extra vs. Mediana del Segmento (min)",
                    "Estadía Mediana Absoluta (min)",
                ],
                index=0,
                horizontal=True,
                key="s3_orden_top_rk",
            )

            df_rk_tiendas = _rank_tiendas_s3_cached(
                dq_stores_filt,
                st_clean_s3,
                int(min_vis_rk),
                tuple(sorted(filtro_cds_rk_ms)),
                filtro_tv_rk,
                filtro_cat_rk,
            )

            if not df_rk_tiendas.empty:
                if orden_top_rk == "Estadía Mediana Absoluta (min)":
                    df_rk_tiendas = df_rk_tiendas.sort_values("Mediana Est. (min)", ascending=False).reset_index(drop=True)
                    metric_col = "Mediana Est. (min)"
                    metric_lbl = "Mediana Estadía (min)"
                else:
                    metric_col = "Demora Extra (min)"
                    metric_lbl = "Demora Extra vs. Segmento (min)"

                valid_metric_df = df_rk_tiendas.dropna(subset=[metric_col]).copy()
                valid_metric_df["Seg_Corto"] = (
                    valid_metric_df["Tipo Viaje Ppal."].str.split(" ").str[0]
                    + " · "
                    + valid_metric_df["Categoría"]
                )
                valid_metric_df["Tienda_Label"] = (
                    "T." + valid_metric_df["Tienda"] + " (CD " + valid_metric_df["CD"] + " | " + valid_metric_df["Seg_Corto"] + ")"
                )

                col_top_hi, col_top_lo = st.columns(2)

                with col_top_hi:
                    src_hi_t3 = (
                        valid_metric_df[valid_metric_df["Demora Extra (min)"] > 0]
                        if metric_col == "Demora Extra (min)"
                        else valid_metric_df
                    )
                    top_hi = src_hi_t3.head(int(top_n_rk)).iloc[::-1].copy()
                    colors_hi = [
                        "#dc2626" if v > 0 else "#16a34a"
                        for v in top_hi["Demora Extra (min)"]
                    ]
                    fig_hi = go.Figure(
                        data=go.Bar(
                            x=top_hi[metric_col],
                            y=top_hi["Tienda_Label"],
                            orientation="h",
                            marker_color=colors_hi,
                            text=[
                                f"+{v:.0f}m" if (metric_col == "Demora Extra (min)" and v > 0) else f"{v:.0f}m"
                                for v in top_hi[metric_col]
                            ],
                            textposition="outside",
                            customdata=np.dstack(
                                (
                                    top_hi["Mediana Est. (min)"],
                                    top_hi["Mediana del Segmento (min)"],
                                    top_hi["Tipo Viaje Ppal."] + " — " + top_hi["Categoría"],
                                    top_hi["Base Segmento (Tiendas / Registros)"],
                                    top_hi["Visitas Limpias"],
                                    top_hi["Visitas Totales"],
                                    
                                )
                            )[0],
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Segmento: <b>%{customdata[2]}</b><br>"
                                "Mediana Tienda: <b>%{customdata[0]:.0f} min</b> | Mediana Segmento: <b>%{customdata[1]:.0f} min</b><br>"
                                "Base Segmento: %{customdata[3]}<br>"
                                "Visitas: <b>%{customdata[4]:.0f} limpias</b> de %{customdata[5]:.0f} totales"
                                "<extra></extra>"
                            ),
                        )
                    )
                    max_hi = float(top_hi[metric_col].max()) if not top_hi.empty else 100.0
                    fig_hi.update_layout(
                        title=f"🔴 Top {len(top_hi)} Mayor Demora — {metric_lbl}",
                        height=max(350, len(top_hi) * 26 + 90),
                        margin=dict(l=10, r=55, t=40, b=20),
                        xaxis_title=metric_lbl,
                        yaxis_title="",
                        xaxis=dict(range=[min(0.0, float(top_hi[metric_col].min())), max_hi * 1.24]),
                    )
                    st.plotly_chart(fig_hi, use_container_width=True)

                with col_top_lo:
                    src_lo_t3 = (
                        valid_metric_df[valid_metric_df["Demora Extra (min)"] < 0]
                        if metric_col == "Demora Extra (min)"
                        else valid_metric_df
                    )
                    top_lo = src_lo_t3.tail(int(top_n_rk)).copy()
                    top_lo = top_lo.sort_values(metric_col, ascending=False)
                    colors_lo = [
                        "#16a34a" if v <= 0 else ("#3b82f6" if v < 15 else "#f59e0b")
                        for v in top_lo["Demora Extra (min)"]
                    ]
                    fig_lo = go.Figure(
                        data=go.Bar(
                            x=top_lo[metric_col],
                            y=top_lo["Tienda_Label"],
                            orientation="h",
                            marker_color=colors_lo,
                            text=[
                                f"{v:+.0f}m" if metric_col == "Demora Extra (min)" else f"{v:.0f}m"
                                for v in top_lo[metric_col]
                            ],
                            textposition="outside",
                            customdata=np.dstack(
                                (
                                    top_lo["Mediana Est. (min)"],
                                    top_lo["Mediana del Segmento (min)"],
                                    top_lo["Tipo Viaje Ppal."] + " — " + top_lo["Categoría"],
                                    top_lo["Base Segmento (Tiendas / Registros)"],
                                    top_lo["Visitas Limpias"],
                                    top_lo["Visitas Totales"],
                                    
                                )
                            )[0],
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Segmento: <b>%{customdata[2]}</b><br>"
                                "Mediana Tienda: <b>%{customdata[0]:.0f} min</b> | Mediana Segmento: <b>%{customdata[1]:.0f} min</b><br>"
                                "Base Segmento: %{customdata[3]}<br>"
                                "Visitas: <b>%{customdata[4]:.0f} limpias</b> de %{customdata[5]:.0f} totales"
                                "<extra></extra>"
                            ),
                        )
                    )
                    min_lo = float(top_lo[metric_col].min()) if not top_lo.empty else -30.0
                    max_lo = float(top_lo[metric_col].max()) if not top_lo.empty else 30.0
                    fig_lo.update_layout(
                        title=f"🟢 Top {len(top_lo)} Menor Estadía — {metric_lbl}",
                        height=max(350, len(top_lo) * 26 + 90),
                        margin=dict(l=10, r=55, t=40, b=20),
                        xaxis_title=metric_lbl,
                        yaxis_title="",
                        xaxis=dict(range=[min_lo * 1.42 if min_lo < 0 else 0.0, max(5.0, max_lo * 1.24)]),
                    )
                    st.plotly_chart(fig_lo, use_container_width=True)

            st.session_state["_s3_rk_tiendas"] = df_rk_tiendas

        _render_s3_ranking_fragment()
        df_rk_tiendas = st.session_state.get("_s3_rk_tiendas", pd.DataFrame())

        with st.expander("📥 Descargar Excel de Estadías y Productividad (.xlsx)", expanded=False):
            if st.button("⚙️ Generar archivo Excel de Estadías", key="prep_xl_t3"):
                clean_s3_export = st_clean_s3.copy()
                if not clean_s3_export.empty:
                    clean_s3_export["Fecha Reparto"] = clean_s3_export["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
                st.session_state["_xl_t3_bytes"] = build_estadias_excel(
                    df_seg_summary,
                    df_rk_tiendas,
                    clean_s3_export,
                )
            if st.session_state.get("_xl_t3_bytes"):
                st.download_button(
                    label="📥 Descargar Análisis Completo de Estadías en Tienda (.xlsx)",
                    data=st.session_state["_xl_t3_bytes"],
                    file_name="Analisis_Estadias_y_Productividad_Tienda.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dl_xl_t3",
                )

        _render_searchable_dataframe(
            df_rk_tiendas,
            key="t3_rk_tiendas",
            placeholder="🔍 Buscar código de tienda, CD, tipo de viaje o categoría...",
            column_config={
                "CD": st.column_config.TextColumn("CD", width=48),
                "Tienda": st.column_config.TextColumn("Tda", width=54),
                "Tipo Viaje Ppal.": st.column_config.TextColumn("Viaje", width=96),
                "Categoría": st.column_config.TextColumn("Cat.", width=68),
                "Visitas Totales": st.column_config.NumberColumn("Tot.", format="%d", width=48),
                "Visitas Limpias": st.column_config.NumberColumn("Limp.", format="%d", width=48),
                "% Represent.": st.column_config.NumberColumn("% Rep.", help="Visitas Limpias / Visitas Totales", format="%.1f%%", width=66),
                "Mediana Est. (min)": st.column_config.NumberColumn("Med.(m)", format="%d", width=64),
                "P90 Est. (min)": st.column_config.NumberColumn("P90(m)", format="%d", width=60),
                "Mediana del Segmento (min)": st.column_config.NumberColumn("Seg.(m)", format="%.1f", width=64),
                "Demora Extra (min)": st.column_config.NumberColumn("Extra(m)", help="Diferencia en minutos contra la Mediana del Segmento", format="%+.1f", width=72),
                "Base Segmento (Tiendas / Registros)": st.column_config.TextColumn("Base Segmento", width=155),
            },
        )


        st.divider()
        with st.expander("🔍 Ver Estadías Excluidas por Incongruencia (Auditoría de Limpieza Automática)", expanded=False):
            st.caption(
                "Reglas aplicadas automáticamente **por Tipo de Viaje** (no es necesario distinguir Cercana vs. Lejana para el análisis operativo): "
                "**1 tienda** (`15–240 min`), **2 tiendas** (`10–180 min`), **3 tiendas** (`7–165 min`), **Rutas +3 tiendas** (`5–150 min`). "
                "**¿Qué es un `Solapamiento horario`?** Ocurre cuando el GPS registra que el camión **entró a la tienda siguiente antes de haber salido de la anterior** "
                "(con >1 min de superposición), por ejemplo por geocercas pegadas o salto de señal."
            )
            st_vis_all_e = dq_stores_filt[dq_stores_filt["visita_efectiva"]].copy()
            if not st_vis_all_e.empty:
                _min_e = np.select(
                    [st_vis_all_e["Tipo_Viaje"] == "1 tienda", st_vis_all_e["Tipo_Viaje"] == "2 tiendas", st_vis_all_e["Tipo_Viaje"] == "3 tiendas"],
                    [15.0, 10.0, 7.5],
                    default=5.0,
                )
                _lej_e = st_vis_all_e["Categoria"] == "Lejana"
                _max_e = np.select(
                    [
                        (st_vis_all_e["Tipo_Viaje"] == "1 tienda") & (~_lej_e),
                        (st_vis_all_e["Tipo_Viaje"] == "1 tienda") & _lej_e,
                        (st_vis_all_e["Tipo_Viaje"] == "2 tiendas") & (~_lej_e),
                        (st_vis_all_e["Tipo_Viaje"] == "2 tiendas") & _lej_e,
                        (st_vis_all_e["Tipo_Viaje"] == "3 tiendas") & (~_lej_e),
                        (st_vis_all_e["Tipo_Viaje"] == "3 tiendas") & _lej_e,
                        (st_vis_all_e["Tipo_Viaje"] == "Rutas +3 tiendas") & (~_lej_e),
                        (st_vis_all_e["Tipo_Viaje"] == "Rutas +3 tiendas") & _lej_e,
                    ],
                    [240.0, 360.0, 180.0, 300.0, 165.0, 270.0, 150.0, 240.0],
                    default=240.0,
                )
                _r_c = st_vis_all_e["Tiempo de Estadia"].isna() | (st_vis_all_e["Tiempo de Estadia"] < _min_e)
                _r_l = st_vis_all_e["Tiempo de Estadia"] > _max_e
                _r_s = (
                    st_vis_all_e["dt_ini_real"].notna()
                    & st_vis_all_e["prev_dt_fin_real"].notna()
                    & (st_vis_all_e["dt_ini_real"] < st_vis_all_e["prev_dt_fin_real"] - pd.Timedelta(minutes=1))
                )
                _m_excl = _r_c | _r_l | _r_s
                df_ex_s3 = st_vis_all_e[_m_excl].copy()
                df_ex_s3["Motivo"] = np.select(
                    [_r_s[_m_excl], _r_c[_m_excl], _r_l[_m_excl]],
                    ["Solapamiento horario", "Debajo del piso mínimo", "Supera el techo máximo"],
                    default="Otro",
                )
                df_ex_s3["Fecha"] = df_ex_s3["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
                df_ex_s3["CD"] = df_ex_s3["Operacion"].astype(str)
                df_ex_s3["Estadía (min)"] = df_ex_s3["Tiempo de Estadia"].round(0)

                ex_c0, ex_c1, ex_c2, ex_c3, ex_c4 = st.columns([0.9, 0.7, 0.75, 0.75, 1.0])
                _ex_fechas = ["Todas"] + sorted(
                    [f for f in df_ex_s3["Fecha"].unique().tolist() if f],
                    key=lambda x: pd.to_datetime(x, format="%d/%m/%Y", errors="coerce"),
                    reverse=True,
                )
                with ex_c0:
                    ex_fecha_sel = st.selectbox("Fecha:", options=_ex_fechas, index=0, key="s3_ex_fecha_sel")
                if ex_fecha_sel != "Todas":
                    df_ex_s3 = df_ex_s3[df_ex_s3["Fecha"] == ex_fecha_sel]

                _ex_cds = ["Todos"] + sorted([c for c in df_ex_s3["CD"].dropna().astype(str).unique().tolist() if c and c != "nan"])
                with ex_c1:
                    ex_cd_sel = st.selectbox("CD:", options=_ex_cds, index=0, key="s3_ex_cd_sel")
                if ex_cd_sel != "Todos":
                    df_ex_s3 = df_ex_s3[df_ex_s3["CD"] == ex_cd_sel]

                _ex_tdas = ["Todas"] + sorted(
                    [t for t in df_ex_s3["Tienda_Cod"].dropna().astype(str).unique().tolist() if t and t != "nan"],
                    key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                )
                with ex_c2:
                    ex_tda_sel = st.selectbox("Tienda:", options=_ex_tdas, index=0, key="s3_ex_tda_sel")
                if ex_tda_sel != "Todas":
                    df_ex_s3 = df_ex_s3[df_ex_s3["Tienda_Cod"].astype(str) == str(ex_tda_sel)]

                _ex_ints = ["Todos"] + sorted(
                    [i for i in df_ex_s3["Interno"].dropna().astype(str).unique().tolist() if i and i != "nan"],
                    key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
                )
                with ex_c3:
                    ex_int_sel = st.selectbox("Interno:", options=_ex_ints, index=0, key="s3_ex_int_sel")
                if ex_int_sel != "Todos":
                    df_ex_s3 = df_ex_s3[df_ex_s3["Interno"].astype(str) == str(ex_int_sel)]

                _ex_refs = ["Todos"] + sorted(
                    [r for r in df_ex_s3["Ref_Clean"].dropna().astype(str).unique().tolist() if r and r != "nan"]
                )
                with ex_c4:
                    ex_ref_sel = st.selectbox("Contador Transp.:", options=_ex_refs, index=0, key="s3_ex_ref_sel")
                if ex_ref_sel != "Todos":
                    df_ex_s3 = df_ex_s3[df_ex_s3["Ref_Clean"].astype(str) == str(ex_ref_sel)]

                st.caption(f"Total estadías excluidas: **{len(df_ex_s3):,}**")
                st.dataframe(
                    df_ex_s3[["Fecha", "CD", "Ref_Clean", "Tienda_Cod", "Localidad", "Interno", "Tipo_Viaje", "Categoria", "Estadía (min)", "Motivo"]].head(2000).rename(
                        columns={"Ref_Clean": "Contador Transp.", "Tienda_Cod": "Tienda", "Tipo_Viaje": "Tipo de Viaje", "Categoria": "Categoría"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                        "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                        "Tienda": st.column_config.TextColumn("Tienda", pinned=True, width="small"),
                    },
                )

    _render_tab3_fragment()

# =============================================================================
# SOLAPA 4: CAMIONES (REDISEÑO SIMPLE, SIAL PRIORITARIO, DETALLES Y VELOCIDADES)
# =============================================================================
with tab4:
    @_ui_fragment
    def _render_tab4_fragment():
        st.subheader("Camiones")
        st.caption(
            "Tiempos de traslado, distancias `CD → Tienda`, estadías en CD, desempeño por interno y auditoría de GPS / sensores."
        )

        # Constantes estadísticas fijas
        _MIN_VEL_S4, _MAX_VEL_S4 = 5.0, 110.0
        _MIN_DIST_S4 = 0.5
        _MIN_CD_S4, _MAX_CD_S4 = 15.0, 480.0

        sial_lut_df = data.get("sial_lut", pd.DataFrame(columns=["Ref_Clean", "SIAL_dt_ini", "SIAL_dt_fin", "SIAL_Estadia_min", "SIAL_Novedad"]))

        # Construir diccionario rápido de Tienda -> (Localidad, Provincia) desde dq_stores_filt
        _tda_geo_df = (
            dq_stores_filt[["Tienda_Cod", "Localidad", "Provincia"]]
            .dropna(subset=["Tienda_Cod"])
            .assign(_tk=lambda d: d["Tienda_Cod"].astype(str).str.strip())
            .drop_duplicates("_tk", keep="first")
            .set_index("_tk")
        )

        st_raw_s4 = dq_stores_filt.copy()
        tr_raw_s4 = dq_trips_filt.copy()

        # Enriquecer viajes con SIAL (cruza por Ref_Clean = Almacén - Contador)
        if not sial_lut_df.empty and not tr_raw_s4.empty:
            tr_raw_s4 = tr_raw_s4.merge(sial_lut_df, on="Ref_Clean", how="left")
        else:
            tr_raw_s4["SIAL_dt_ini"] = pd.NaT
            tr_raw_s4["SIAL_dt_fin"] = pd.NaT
            tr_raw_s4["SIAL_Estadia_min"] = np.nan
            tr_raw_s4["SIAL_Novedad"] = "-"

        # Obtener entrada real de la 1ª tienda
        st_1ra_s4 = (
            st_raw_s4[(st_raw_s4["Orden Visita Tienda"] == 1) & st_raw_s4["visita_efectiva"]]
            .sort_values(["Id Viaje", "dt_ini_real"])
            .drop_duplicates("Id Viaje", keep="first")
            .copy()
        )
        tr_raw_s4 = tr_raw_s4.merge(
            st_1ra_s4[["Id Viaje", "dt_ini_real", "Tienda_Cod", "Localidad", "Provincia", "KMS Parada_num", "Tiempo en Viaje"]].rename(
                columns={
                    "dt_ini_real": "_dt_ini_1ra",
                    "Tienda_Cod": "_tda_1ra",
                    "Localidad": "_loc_1ra",
                    "Provincia": "_prov_1ra",
                    "KMS Parada_num": "_kms_1ra",
                    "Tiempo en Viaje": "_t_viaje_1ra_u",
                }
            ),
            on="Id Viaje",
            how="left",
        )

        # Parsear salida/entrada CD desde UNIGIS
        tr_raw_s4["_u_dt_ini_cd"] = pd.to_datetime(tr_raw_s4["Ini_CD_Origen"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        tr_raw_s4["_u_dt_fin_cd"] = pd.to_datetime(tr_raw_s4["Fin_CD_Origen"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
        tr_raw_s4["_u_est_cd"] = pd.to_numeric(tr_raw_s4["Estadia_CD_Origen"], errors="coerce")

        # Priorizar SIAL en todo viaje donde esté disponible y no tenga solapamiento con 1ª tienda
        _sial_ok_est = tr_raw_s4["SIAL_Estadia_min"].notna() & (tr_raw_s4["SIAL_Estadia_min"] >= _MIN_CD_S4) & (tr_raw_s4["SIAL_Estadia_min"] <= _MAX_CD_S4)
        _sial_solape = (
            tr_raw_s4["SIAL_dt_fin"].notna()
            & tr_raw_s4["_dt_ini_1ra"].notna()
            & (tr_raw_s4["SIAL_dt_fin"] > tr_raw_s4["_dt_ini_1ra"] + pd.Timedelta(minutes=1))
        )
        _sial_valido = _sial_ok_est & (~_sial_solape)
        _u_ok_est = tr_raw_s4["_u_est_cd"].notna() & (tr_raw_s4["_u_est_cd"] >= _MIN_CD_S4) & (tr_raw_s4["_u_est_cd"] <= _MAX_CD_S4)

        tr_raw_s4["Fuente_CD"] = np.select(
            [_sial_valido, (~_sial_valido) & tr_raw_s4["SIAL_Estadia_min"].notna() & _u_ok_est, _u_ok_est],
            ["SIAL", "SIAL desc. → UNIGIS", "UNIGIS"],
            default="Sin dato válido",
        )
        tr_raw_s4["Estadia_CD_Final"] = np.where(
            _sial_valido,
            tr_raw_s4["SIAL_Estadia_min"],
            np.where(_u_ok_est, tr_raw_s4["_u_est_cd"], np.nan),
        )
        tr_raw_s4["dt_ini_cd_Final"] = pd.to_datetime(
            np.where(_sial_valido, tr_raw_s4["SIAL_dt_ini"], np.where(_u_ok_est, tr_raw_s4["_u_dt_ini_cd"], pd.NaT)),
            errors="coerce",
        )
        tr_raw_s4["dt_fin_cd_Final"] = pd.to_datetime(
            np.where(_sial_valido, tr_raw_s4["SIAL_dt_fin"], np.where(_u_ok_est, tr_raw_s4["_u_dt_fin_cd"], pd.NaT)),
            errors="coerce",
        )

        # Tiempo CD → 1ª Tienda (usa salida SIAL si es válida, si no Tiempo en Viaje de UNIGIS)
        _t_sial_1ra = (tr_raw_s4["_dt_ini_1ra"] - tr_raw_s4["SIAL_dt_fin"]).dt.total_seconds() / 60.0
        tr_raw_s4["Tiempo_CD_1ra_min"] = np.where(
            _sial_valido & tr_raw_s4["_dt_ini_1ra"].notna() & (_t_sial_1ra > 0) & (_t_sial_1ra <= 360),
            _t_sial_1ra,
            tr_raw_s4["_t_viaje_1ra_u"],
        )
        tr_raw_s4["Fuente_1ra_Tda"] = np.where(
            _sial_valido & tr_raw_s4["_dt_ini_1ra"].notna() & (_t_sial_1ra > 0) & (_t_sial_1ra <= 360),
            "SIAL",
            "UNIGIS",
        )
        tr_raw_s4["Vel_1ra_kmh"] = np.where(
            tr_raw_s4["Tiempo_CD_1ra_min"].fillna(0) > 0,
            tr_raw_s4["_kms_1ra"].fillna(0) / (tr_raw_s4["Tiempo_CD_1ra_min"].fillna(0) / 60.0),
            np.nan,
        )

        # Validación de tramos CD → 1ª Tienda
        _r1_dist = tr_raw_s4["_kms_1ra"].isna() | (tr_raw_s4["_kms_1ra"] < _MIN_DIST_S4)
        _r1_time = tr_raw_s4["Tiempo_CD_1ra_min"].isna() | (tr_raw_s4["Tiempo_CD_1ra_min"] <= 0)
        _r1_vel = tr_raw_s4["Vel_1ra_kmh"].isna() | (tr_raw_s4["Vel_1ra_kmh"] < _MIN_VEL_S4) | (tr_raw_s4["Vel_1ra_kmh"] > _MAX_VEL_S4)
        _ok_1ra = (~_r1_dist) & (~_r1_time) & (~_r1_vel) & (~_sial_solape)
        df_1ra_clean = tr_raw_s4[_ok_1ra].copy()

        # Filtro superior global de Categoría para todas las tarjetas y bloques
        _cds_s4 = sorted(tr_raw_s4["Operacion"].dropna().astype(int).astype(str).unique().tolist()) if not tr_raw_s4.empty else []
        top_f0, top_f1 = st.columns([1.2, 2.8])
        with top_f0:
            s4_cat_top = st.radio("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, horizontal=True, key="s4_cat_global_new")
        with top_f1:
            st.write("")

        _df_1ra_kpi = df_1ra_clean if s4_cat_top == "Todas" else df_1ra_clean[df_1ra_clean["Categoria"] == s4_cat_top]
        _tr_kpi = tr_raw_s4 if s4_cat_top == "Todas" else tr_raw_s4[tr_raw_s4["Categoria"] == s4_cat_top]

        # KPIs Macro claros y directos
        _n_tot_kpi = int(len(_tr_kpi))
        _n_sial_used = int((_tr_kpi["Fuente_CD"] == "SIAL").sum())
        _n_unigis_used = int((_tr_kpi["Fuente_CD"] == "UNIGIS").sum()) + int((_tr_kpi["Fuente_CD"] == "SIAL desc. → UNIGIS").sum())
        _n_cd_valid = int(_tr_kpi["Estadia_CD_Final"].notna().sum())
        _n_cd_sindato = max(0, _n_tot_kpi - _n_cd_valid)
        _pct_sial = (_n_sial_used / _n_tot_kpi * 100) if _n_tot_kpi > 0 else 0.0
        _pct_uni = (_n_unigis_used / _n_tot_kpi * 100) if _n_tot_kpi > 0 else 0.0
        _pct_sindato = (_n_cd_sindato / _n_tot_kpi * 100) if _n_tot_kpi > 0 else 0.0
        _med_cd_s4 = float(_tr_kpi["Estadia_CD_Final"].median()) if _n_cd_valid > 0 else 0.0
        _med_1ra_kpi = float(_df_1ra_kpi["Tiempo_CD_1ra_min"].median()) if not _df_1ra_kpi.empty else 0.0
        _med_vel_1ra = float(_df_1ra_kpi["Vel_1ra_kmh"].median()) if not _df_1ra_kpi.empty else 0.0

        # Retorno al CD (UNIGIS) KPI
        _df_ret_kpi = _tr_kpi[(~_tr_kpi["obs_err_fin"]) & (_tr_kpi["KMS_Retorno"].fillna(0) >= _MIN_DIST_S4) & (_tr_kpi["Tiempo_Retorno"].fillna(0) > 0) & (_tr_kpi["Tiempo_Retorno"].fillna(0) <= 480)]
        _n_ret_kpi = int(len(_df_ret_kpi))
        _pct_ret_kpi = (_n_ret_kpi / _n_tot_kpi * 100) if _n_tot_kpi > 0 else 0.0
        _med_ret_kpi = float(_df_ret_kpi["Tiempo_Retorno"].median()) if _n_ret_kpi > 0 else 0.0

        k4_1, k4_2, k4_3, k4_4, k4_5 = st.columns(5)
        with k4_1:
            st.markdown(
                _kpi_card_html(
                    f"Tiempo CD → 1ª Tienda ({s4_cat_top})",
                    f"{_med_1ra_kpi:.0f} min",
                    f"Mediana en {_fmt_int(len(_df_1ra_kpi))} viajes válidos",
                    "#1d4ed8",
                    "Desde salida del CD hasta entrada a la 1ª tienda",
                ),
                unsafe_allow_html=True,
            )
        with k4_2:
            st.markdown(
                _kpi_card_html(
                    f"Velocidad CD → 1ª Tienda ({s4_cat_top})",
                    f"{_med_vel_1ra:.1f} km/h",
                    f"Muestra limpia: {_fmt_int(len(_df_1ra_kpi))} viajes",
                    "#16a34a",
                    "Rango estadístico 5–110 km/h",
                ),
                unsafe_allow_html=True,
            )
        with k4_3:
            st.markdown(
                _kpi_card_html(
                    f"Mediana Estadía en CD ({s4_cat_top})",
                    f"{_med_cd_s4:.0f} min",
                    f"{_fmt_int(_n_cd_valid)} / {_fmt_int(len(_tr_kpi))} viajes con dato válido",
                    "#d97706",
                    "Prioriza SIAL sobre UNIGIS",
                ),
                unsafe_allow_html=True,
            )
        with k4_4:
            st.markdown(
                _kpi_card_html(
                    "Origen del Dato en CD",
                    f"{_pct_sindato:.1f}% s/dato",
                    f"SIAL: {_fmt_int(_n_sial_used)} ({_pct_sial:.1f}%) | UNIGIS: {_fmt_int(_n_unigis_used)} ({_pct_uni:.1f}%)",
                    "#dc2626" if _pct_sindato > 25 else "#0f172a",
                    f"Sin dato válido: <b>{_fmt_int(_n_cd_sindato)}</b> · Solap. SIAL desc.: <b>{_fmt_int(int(_sial_solape.sum()))}</b>",
                ),
                unsafe_allow_html=True,
            )
        with k4_5:
            st.markdown(
                _kpi_card_html(
                    f"Retorno al CD ({s4_cat_top})",
                    f"{_med_ret_kpi:.0f} min",
                    f"{_fmt_int(_n_ret_kpi)} / {_fmt_int(_n_tot_kpi)} viajes ({_pct_ret_kpi:.1f}%)",
                    "#7c3aed",
                    "Mediana UNIGIS con cierre válido",
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        # =====================================================================
        # BLOQUE 1: TIEMPOS DE TRASLADO (CD→1ªT / ENTRE TIENDAS / RETORNO)
        # =====================================================================
        st.markdown("### 1. Tiempos de Traslado del Camión")
        t1_c0, t1_c1, t1_c2, t1_c3 = st.columns([1.25, 0.9, 1.0, 0.85])
        with t1_c0:
            s4_fase_viaje = st.selectbox(
                "Tramo a analizar:",
                options=["CD → 1ª Tienda", "Entre Tiendas", "Retorno al CD (UNIGIS)"],
                index=0,
                key="s4_fase_viaje_sel",
            )
        with t1_c1:
            s4_grp_dim = st.selectbox(
                "Agrupar por:",
                options=["Operación (CD)", "Tipo de Vehículo", "Tipo de Viaje", "Evolución Semanal", "Evolución Mensual"],
                index=0,
                key="s4_grp_dim_sel",
            )
        with t1_c2:
            s4_cd_ms = st.multiselect("CD(s):", options=_cds_s4, default=[], placeholder="Todos", key="s4_cd_ms_new")
        with t1_c3:
            s4_modo_pct = st.radio("Barras en:", options=["% del total", "Cantidad"], index=0, horizontal=True, key="s4_modo_pct_new")

        # Preparar base según el tramo elegido
        if s4_fase_viaje == "CD → 1ª Tienda":
            df_tplot = _df_1ra_kpi.copy()
            _tcol_p, _kcol_p, _vcol_p = "Tiempo_CD_1ra_min", "_kms_1ra", "Vel_1ra_kmh"
        elif s4_fase_viaje == "Entre Tiendas":
            df_tplot = st_raw_s4[(st_raw_s4["Orden Visita Tienda"] > 1) & st_raw_s4["visita_efectiva"]].copy()
            if s4_cat_top != "Todas":
                df_tplot = df_tplot[df_tplot["Categoria"] == s4_cat_top]
            df_tplot = df_tplot[(df_tplot["KMS Parada_num"].fillna(0) >= _MIN_DIST_S4) & (df_tplot["Tiempo en Viaje"].fillna(0) > 0) & (df_tplot["Tiempo en Viaje"].fillna(0) <= 360)].copy()
            df_tplot["_vel_et"] = df_tplot["KMS Parada_num"] / (df_tplot["Tiempo en Viaje"] / 60.0)
            df_tplot = df_tplot[(df_tplot["_vel_et"] >= _MIN_VEL_S4) & (df_tplot["_vel_et"] <= _MAX_VEL_S4)]
            _tcol_p, _kcol_p, _vcol_p = "Tiempo en Viaje", "KMS Parada_num", "_vel_et"
        else:
            df_tplot = _tr_kpi.copy()
            df_tplot = df_tplot[(~df_tplot["obs_err_fin"]) & (df_tplot["KMS_Retorno"].fillna(0) >= _MIN_DIST_S4) & (df_tplot["Tiempo_Retorno"].fillna(0) > 0) & (df_tplot["Tiempo_Retorno"].fillna(0) <= 480)].copy()
            df_tplot["_vel_rt"] = df_tplot["KMS_Retorno"] / (df_tplot["Tiempo_Retorno"] / 60.0)
            df_tplot = df_tplot[(df_tplot["_vel_rt"] >= _MIN_VEL_S4) & (df_tplot["_vel_rt"] <= _MAX_VEL_S4)]
            _tcol_p, _kcol_p, _vcol_p = "Tiempo_Retorno", "KMS_Retorno", "_vel_rt"

        if s4_cd_ms and not df_tplot.empty:
            df_tplot = df_tplot[df_tplot["Operacion"].astype(int).astype(str).isin(set(s4_cd_ms))]

        if not df_tplot.empty:
            _rl = ["< 30 min", "30–60 min", "60–90 min", "> 90 min"]
            _rc = {"< 30 min": "#16a34a", "30–60 min": "#2563eb", "60–90 min": "#f59e0b", "> 90 min": "#dc2626"}
            df_tplot["_rango_t"] = np.select(
                [df_tplot[_tcol_p] < 30, df_tplot[_tcol_p] < 60, df_tplot[_tcol_p] < 90],
                _rl[:3],
                default=_rl[3],
            )
            if s4_grp_dim == "Operación (CD)":
                df_tplot["_grp_x"] = "CD " + df_tplot["Operacion"].astype(int).astype(str)
            elif s4_grp_dim == "Tipo de Vehículo":
                df_tplot["_grp_x"] = df_tplot["Tipo_Vehiculo"].fillna("Sin dato").astype(str)
            elif s4_grp_dim == "Tipo de Viaje":
                df_tplot["_grp_x"] = df_tplot["Tipo_Viaje"].fillna("Sin dato").astype(str)
            elif s4_grp_dim == "Evolución Semanal":
                df_tplot["_grp_x"] = df_tplot["Semana_Label"].astype(str)
            else:
                df_tplot["_grp_x"] = df_tplot["Mes_Label"].astype(str)

            rows_tp = []
            for gk, g in df_tplot.groupby("_grp_x"):
                ng = len(g)
                st_g = g[_tcol_p].dropna()
                rd = {"Grupo": gk, "Viajes": ng, "Mediana (min)": round(float(st_g.median()), 0), "P90 (min)": round(float(st_g.quantile(0.9)), 0)}
                for rn in _rl:
                    cr = int((g["_rango_t"] == rn).sum())
                    rd[f"Cant. {rn}"] = cr
                    rd[f"% {rn}"] = round(cr / ng * 100, 1) if ng else 0.0
                rows_tp.append(rd)
            df_tp_res = pd.DataFrame(rows_tp).sort_values("Grupo")

            ch1_l, ch1_r = st.columns([1.25, 1.0])
            with ch1_l:
                fig_1p = go.Figure()
                use_p1 = (s4_modo_pct == "% del total")
                for rn in _rl:
                    yv = df_tp_res[f"% {rn}"] if use_p1 else df_tp_res[f"Cant. {rn}"]
                    tx = [f"{v:.0f}%" if (use_p1 and v >= 7) else (f"{int(v):,}" if (not use_p1 and v > 0) else "") for v in yv]
                    fig_1p.add_trace(go.Bar(x=df_tp_res["Grupo"], y=yv, name=rn, marker_color=_rc[rn], text=tx, textposition="inside"))
                fig_1p.update_layout(
                    barmode="stack",
                    title=dict(text=f"Rangos — {s4_fase_viaje} ({s4_modo_pct})", y=0.96, yanchor="top"),
                    height=390,
                    margin=dict(l=15, r=15, t=78, b=20),
                    yaxis=dict(range=[0, 102]) if use_p1 else None,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                )
                st.plotly_chart(fig_1p, use_container_width=True)
            with ch1_r:
                fig_1m = go.Figure()
                fig_1m.add_trace(go.Bar(x=df_tp_res["Grupo"], y=df_tp_res["Mediana (min)"], name="Mediana (min)", marker_color="#1d4ed8", text=[f"{v:.0f}m" for v in df_tp_res["Mediana (min)"]], textposition="outside"))
                fig_1m.add_trace(go.Scatter(x=df_tp_res["Grupo"], y=df_tp_res["P90 (min)"], name="P90 (min)", mode="markers", marker=dict(symbol="diamond", size=9, color="#dc2626")))
                fig_1m.update_layout(
                    title=dict(text=f"Mediana y P90 — {s4_fase_viaje} (min)", y=0.96, yanchor="top"),
                    height=390,
                    margin=dict(l=15, r=15, t=78, b=20),
                    yaxis=dict(range=[0, float(df_tp_res["P90 (min)"].max()) * 1.22]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                )
                st.plotly_chart(fig_1m, use_container_width=True)

            # Matriz Rango km × Rango tiempo + Heatmap visual
            st.markdown(f"#### 📐 Matriz `Rango de km × Rango de tiempo` — {s4_fase_viaje}")
            df_tplot["_rango_km"] = np.select(
                [df_tplot[_kcol_p] < 10, df_tplot[_kcol_p] < 25, df_tplot[_kcol_p] < 50],
                ["0–10 km", "10–25 km", "25–50 km"],
                default="> 50 km",
            )
            _km_ord = ["0–10 km", "10–25 km", "25–50 km", "> 50 km"]
            piv_kt = pd.crosstab(df_tplot["_rango_km"], df_tplot["_rango_t"]).reindex(index=_km_ord, columns=_rl, fill_value=0)
            m_l, m_r = st.columns([1.0, 1.15])
            with m_l:
                st.dataframe(piv_kt.reset_index().rename(columns={"_rango_km": "Rango km"}), use_container_width=True, hide_index=True)
            with m_r:
                _df_cd_hm = df_tplot.assign(_cd_lbl="CD " + df_tplot["Operacion"].astype(int).astype(str))
                _piv_cd_rt = pd.crosstab(_df_cd_hm["_cd_lbl"], _df_cd_hm["_rango_t"]).reindex(columns=_rl, fill_value=0)
                fig_kt = go.Figure(data=go.Heatmap(z=_piv_cd_rt.values, x=_rl, y=_piv_cd_rt.index.tolist(), text=_piv_cd_rt.values, texttemplate="%{text}", colorscale="Blues", showscale=False))
                fig_kt.update_layout(title=dict(text="Viajes por CD × Rango de tiempo", font=dict(size=12), y=0.98, yanchor="top"), height=220, margin=dict(l=10, r=10, t=30, b=10))
                st.plotly_chart(fig_kt, use_container_width=True)

            # Tabla Detalle (solo CD→1ª Tienda con máximo contexto)
            if s4_fase_viaje == "CD → 1ª Tienda":
                st.markdown("#### 📋 Tabla Detalle `CD → 1ª Tienda`")
                _d1_show = df_tplot.copy()
                _d1_show["Fecha"] = _d1_show["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
                _d1_show["CD"] = _d1_show["Operacion"].astype(int).astype(str)

                d1f0, d1f1, d1f2, d1f3, d1f4, d1f5 = st.columns([0.78, 0.78, 0.85, 0.65, 0.65, 0.95])
                with d1f0:
                    _d1_prov = st.selectbox("Provincia:", ["Todas"] + sorted([str(p) for p in _d1_show["_prov_1ra"].dropna().unique() if str(p) not in ("", "nan")]), key="s4_d1_prov")
                if _d1_prov != "Todas":
                    _d1_show = _d1_show[_d1_show["_prov_1ra"].astype(str) == _d1_prov]
                with d1f1:
                    _d1_loc = st.selectbox("Localidad:", ["Todas"] + sorted([str(l) for l in _d1_show["_loc_1ra"].dropna().unique() if str(l) not in ("", "nan")]), key="s4_d1_loc")
                if _d1_loc != "Todas":
                    _d1_show = _d1_show[_d1_show["_loc_1ra"].astype(str) == _d1_loc]
                with d1f2:
                    _d1_rng = st.selectbox("Rango tiempo:", ["Todos"] + _rl, key="s4_d1_rng")
                if _d1_rng != "Todos":
                    _d1_show = _d1_show[_d1_show["_rango_t"] == _d1_rng]
                with d1f3:
                    _d1_tda = st.selectbox("Tienda:", ["Todas"] + sorted([str(t) for t in _d1_show["_tda_1ra"].dropna().unique() if str(t) not in ("", "nan")]), key="s4_d1_tda")
                if _d1_tda != "Todas":
                    _d1_show = _d1_show[_d1_show["_tda_1ra"].astype(str) == _d1_tda]
                with d1f4:
                    _d1_int = st.selectbox("Interno:", ["Todos"] + sorted([str(i) for i in _d1_show["Interno"].dropna().unique() if str(i) not in ("", "nan")]), key="s4_d1_int")
                if _d1_int != "Todos":
                    _d1_show = _d1_show[_d1_show["Interno"].astype(str) == _d1_int]
                with d1f5:
                    _d1_ref = st.selectbox("Contador Transp.:", ["Todos"] + sorted([str(r) for r in _d1_show["Ref_Clean"].dropna().unique() if str(r) not in ("", "nan")]), key="s4_d1_ref")
                if _d1_ref != "Todos":
                    _d1_show = _d1_show[_d1_show["Ref_Clean"].astype(str) == _d1_ref]

                _d1_show["Salida CD"] = _d1_show["dt_fin_cd_Final"].dt.strftime("%H:%M").fillna("Sin dato")
                _d1_show["Llegada 1ªT"] = _d1_show["_dt_ini_1ra"].dt.strftime("%H:%M").fillna("Sin dato")
                _d1_show["Tiempo (min)"] = _d1_show["Tiempo_CD_1ra_min"].round(0)
                _d1_show["Kms"] = _d1_show["_kms_1ra"].round(1)
                _d1_show["Kms Tot."] = _d1_show["KMS_Total"].round(0)
                _d1_show["Vel. (km/h)"] = _d1_show["Vel_1ra_kmh"].round(1)
                st.dataframe(
                    _d1_show.sort_values("Tiempo (min)", ascending=False).head(600)[[
                        "Fecha", "CD", "Ref_Clean", "Interno", "Tipo_Vehiculo", "Tipo_Viaje", "Tiendas_Plan_Viaje",
                        "_tda_1ra", "_loc_1ra", "Salida CD", "Llegada 1ªT", "Tiempo (min)", "Kms", "Kms Tot.", "Vel. (km/h)", "Fuente_1ra_Tda"
                    ]].rename(columns={"Ref_Clean": "Contador Transp.", "Tipo_Vehiculo": "Camión", "Tipo_Viaje": "Viaje", "Tiendas_Plan_Viaje": "Tdas.", "_tda_1ra": "1ª Tienda", "_loc_1ra": "Localidad", "Fuente_1ra_Tda": "Fuente"}),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                        "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                        "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                    },
                )
                st.caption("*Los kilómetros y la velocidad provienen de UNIGIS. El tiempo usa la salida real de SIAL cuando está disponible; si no, usa UNIGIS.*")

                # Mapa de calor Localidad × Franja horaria de salida del CD
                st.markdown("#### 🕒 Localidad × Franja Horaria de Salida del CD")
                st.caption("Mediana en minutos de traslado **`CD → 1ª Tienda`** según la hora de salida del CD.")
                _hm_1 = df_tplot.dropna(subset=["_loc_1ra", "dt_fin_cd_Final", "Tiempo_CD_1ra_min"]).copy()
                if not _hm_1.empty:
                    _hm1_cd_opts = sorted(_hm_1["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                    _hm1_cd_default = [c for c in ["501", "503", "514"] if c in _hm1_cd_opts]
                    _hm1_c0, _hm1_c1, _hm1_c2 = st.columns([1.0, 1.45, 0.95])
                    with _hm1_c0:
                        _hm_1_cds_sel = st.multiselect(
                            "CD(s):",
                            options=_hm1_cd_opts,
                            default=_hm1_cd_default,
                            placeholder="Todos",
                            key="s4_hm1_cds_ms",
                        )
                    with _hm1_c1:
                        _hm_1_dim_opt = st.radio(
                            "Agrupar filas del mapa de calor por:",
                            options=[
                                "Top 15 localidades más visitadas",
                                "Top 15 localidades mayor tiempo (mediana)",
                                "Operación (CD)",
                            ],
                            index=0,
                            horizontal=True,
                            key="s4_hm1_dim_radio",
                        )
                    with _hm1_c2:
                        _hm_1_cat_opt = st.radio(
                            "Categoría:",
                            options=["Todas", "Cercana", "Lejana"],
                            index=0,
                            horizontal=True,
                            key="s4_hm1_cat_radio",
                        )
                    if _hm_1_cds_sel:
                        _hm_1 = _hm_1[_hm_1["Operacion"].astype(int).astype(str).isin(set(_hm_1_cds_sel))].copy()
                    if _hm_1_cat_opt != "Todas" and "Categoria" in _hm_1.columns:
                        _hm_1 = _hm_1[_hm_1["Categoria"].astype(str) == _hm_1_cat_opt].copy()
                if not _hm_1.empty:
                    _hm_1["_hr_sal"] = _hm_1["dt_fin_cd_Final"].dt.hour
                    if _hm_1_dim_opt == "Operación (CD)":
                        _hm_1["_hm_idx"] = "CD " + _hm_1["Operacion"].astype(int).astype(str)
                    elif _hm_1_dim_opt == "Top 15 localidades mayor tiempo (mediana)":
                        _l_stats_hm = _hm_1.groupby("_loc_1ra")["Tiempo_CD_1ra_min"].agg(["count", "median"])
                        _top_locs_hm = _l_stats_hm[_l_stats_hm["count"] >= 5].sort_values("median", ascending=False).head(15).index.tolist()
                        if not _top_locs_hm:
                            _top_locs_hm = _l_stats_hm.sort_values("median", ascending=False).head(15).index.tolist()
                        _hm_1 = _hm_1[_hm_1["_loc_1ra"].isin(_top_locs_hm)]
                        _hm_1["_hm_idx"] = _hm_1["_loc_1ra"].astype(str)
                    else:
                        _top_locs_hm = _hm_1["_loc_1ra"].value_counts().head(15).index.tolist()
                        _hm_1 = _hm_1[_hm_1["_loc_1ra"].isin(_top_locs_hm)]
                        _hm_1["_hm_idx"] = _hm_1["_loc_1ra"].astype(str)
                    _piv_loc_hr = _hm_1.pivot_table(index="_hm_idx", columns="_hr_sal", values="Tiempo_CD_1ra_min", aggfunc="median").round(0)
                    _piv_loc_cnt = _hm_1.pivot_table(index="_hm_idx", columns="_hr_sal", values="Tiempo_CD_1ra_min", aggfunc="count").fillna(0).astype(int)
                    _piv_loc_tda = _hm_1.pivot_table(index="_hm_idx", columns="_hr_sal", values="_tda_1ra", aggfunc="nunique").fillna(0).astype(int)

                    # Agregar fila TOTAL por hora (igual que en Solapa Estadías)
                    _tot_hr_m1 = _hm_1.groupby("_hr_sal")["Tiempo_CD_1ra_min"].median().round(0).reindex(_piv_loc_hr.columns)
                    _tot_hr_c1 = _hm_1.groupby("_hr_sal")["Tiempo_CD_1ra_min"].count().reindex(_piv_loc_cnt.columns, fill_value=0).astype(int)
                    _tot_hr_t1 = _hm_1.groupby("_hr_sal")["_tda_1ra"].nunique().reindex(_piv_loc_tda.columns, fill_value=0).astype(int)
                    _piv_loc_hr = pd.concat([_piv_loc_hr, _tot_hr_m1.to_frame("TOTAL").T])
                    _piv_loc_cnt = pd.concat([_piv_loc_cnt, _tot_hr_c1.to_frame("TOTAL").T])
                    _piv_loc_tda = pd.concat([_piv_loc_tda, _tot_hr_t1.to_frame("TOTAL").T])

                    _x_hrs_1 = [f"{int(h):02d}h" for h in _piv_loc_hr.columns]
                    _txt_hm1 = [
                        [f"{int(_piv_loc_hr.loc[r, c])}m<br>({int(_piv_loc_cnt.loc[r, c])})" if (pd.notna(_piv_loc_hr.loc[r, c]) and int(_piv_loc_cnt.loc[r, c]) > 0) else "" for c in _piv_loc_hr.columns]
                        for r in _piv_loc_hr.index
                    ]
                    _cdata_hm1 = np.dstack([_piv_loc_hr.fillna(0).values, _piv_loc_cnt.values, _piv_loc_tda.values])
                    fig_hm_1 = go.Figure(
                        data=go.Heatmap(
                            z=_piv_loc_hr.values,
                            x=_x_hrs_1,
                            y=_piv_loc_hr.index.tolist(),
                            text=_txt_hm1,
                            texttemplate="%{text}",
                            textfont=dict(size=9.5),
                            xgap=2,
                            ygap=2,
                            colorscale=[[0.0, "#15803d"], [0.45, "#4ade80"], [0.5, "#facc15"], [0.75, "#fb923c"], [1.0, "#dc2626"]],
                            zmin=20,
                            zmax=90,
                            colorbar=dict(title="Min (20m→90m+)"),
                            customdata=_cdata_hm1,
                            hovertemplate=(
                                "<b>%{y} — Salida %{x}</b><br>"
                                "Mediana CD → 1ª Tienda: <b>%{customdata[0]:.0f} min</b><br>"
                                "Viajes: <b>%{customdata[1]:,.0f}</b><br>"
                                "Tiendas únicas: <b>%{customdata[2]:,.0f}</b><extra></extra>"
                            ),
                        )
                    )
                    fig_hm_1.update_layout(
                        height=max(320, len(_piv_loc_hr.index) * 34 + 90),
                        margin=dict(l=20, r=20, t=30, b=20),
                        xaxis_title="Hora de Salida del CD",
                        yaxis_title="",
                    )
                    st.plotly_chart(fig_hm_1, use_container_width=True)

                    # Tabla resumen debajo del mapa de calor (mismo formato que Solapa Estadías)
                    _rows_hm1_acc = []
                    for _gv1, _gf1 in _hm_1.groupby("_hm_idx"):
                        _sv1 = _gf1["Tiempo_CD_1ra_min"].dropna()
                        _hrm1 = _gf1.groupby("_hr_sal")["Tiempo_CD_1ra_min"].agg(["count", "median"])
                        _hrv1 = _hrm1[_hrm1["count"] >= 3]
                        _hrp1 = _hrv1.sort_values("median", ascending=False).head(1) if not _hrv1.empty else _hrm1.sort_values("median", ascending=False).head(1)
                        _hrp_s1 = f"{int(_hrp1.index[0]):02d}h ({int(round(_hrp1['median'].iloc[0]))}m)" if not _hrp1.empty else "Sin dato"
                        _rows_hm1_acc.append({
                            "Grupo": str(_gv1),
                            "Tiendas Únicas": int(_gf1["_tda_1ra"].nunique()),
                            "Viajes": int(len(_gf1)),
                            "Mediana (min)": round(float(_sv1.median()), 0) if not _sv1.empty else 0.0,
                            "P90 (min)": round(float(np.percentile(_sv1, 90)), 0) if not _sv1.empty else 0.0,
                            "Hora Pico": _hrp_s1,
                            "Mediana km": round(float(_gf1["_kms_1ra"].median()), 1) if "_kms_1ra" in _gf1.columns else 0.0,
                            "Vel. (km/h)": round(float(_gf1["Vel_1ra_kmh"].median()), 1) if "Vel_1ra_kmh" in _gf1.columns else 0.0,
                        })
                    _hm1_tbl_acc = pd.DataFrame(_rows_hm1_acc).sort_values("Mediana (min)", ascending=False)
                    st.dataframe(_hm1_tbl_acc, use_container_width=True, hide_index=True)

                    # Tabla detalle de cada viaje incluido en el mapa de calor (filtrable por fila y hora)
                    st.markdown("##### 🔍 Detalle de Viajes del Mapa de Calor")
                    _hm1_dd_c1, _hm1_dd_c2, _hm1_dd_c3 = st.columns([1.2, 0.8, 1.0])
                    with _hm1_dd_c1:
                        _hm1_grp_sel = st.selectbox(
                            "Fila (CD / Localidad):",
                            options=["Todas"] + _hm1_tbl_acc["Grupo"].tolist(),
                            index=0,
                            key="s4_hm1_dd_grp",
                        )
                    with _hm1_dd_c2:
                        _hm1_hr_sel = st.selectbox(
                            "Hora de Salida del CD:",
                            options=["Todas"] + [f"{int(h):02d}h" for h in sorted(_hm_1["_hr_sal"].dropna().unique().tolist())],
                            index=0,
                            key="s4_hm1_dd_hr",
                        )
                    with _hm1_dd_c3:
                        _hm1_int_sel = st.selectbox(
                            "Interno:",
                            options=["Todos"] + sorted([str(i) for i in _hm_1["Interno"].dropna().unique().tolist() if str(i) not in ("", "nan")]),
                            index=0,
                            key="s4_hm1_dd_int",
                        )
                    _hm1_det = _hm_1.copy()
                    if _hm1_grp_sel != "Todas":
                        _hm1_det = _hm1_det[_hm1_det["_hm_idx"].astype(str) == str(_hm1_grp_sel)]
                    if _hm1_hr_sel != "Todas":
                        _hm1_det = _hm1_det[_hm1_det["_hr_sal"] == int(_hm1_hr_sel.replace("h", ""))]
                    if _hm1_int_sel != "Todos":
                        _hm1_det = _hm1_det[_hm1_det["Interno"].astype(str) == str(_hm1_int_sel)]

                    if not _hm1_det.empty:
                        _hm1_det["Fecha"] = _hm1_det["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
                        _hm1_det["CD"] = _hm1_det["Operacion"].astype(int).astype(str)
                        _hm1_det["Salida CD"] = _hm1_det["dt_fin_cd_Final"].dt.strftime("%H:%M").fillna("S/D")
                        _hm1_det["Llegada 1ªT"] = _hm1_det["_dt_ini_1ra"].dt.strftime("%H:%M").fillna("S/D")
                        _hm1_det["Tiempo (min)"] = _hm1_det["Tiempo_CD_1ra_min"].round(0)
                        _hm1_det["Kms 1ªT"] = _hm1_det["_kms_1ra"].round(1)
                        _hm1_det["Kms Tot."] = _hm1_det["KMS_Total"].round(1)
                        _hm1_det["Vel. (km/h)"] = _hm1_det["Vel_1ra_kmh"].round(1)
                        _det_cols_hm1 = [
                            "Fecha", "CD", "Ref_Clean", "Interno", "Dominio", "Tipo_Vehiculo",
                            "Categoria", "Tipo_Viaje", "Tiendas_Plan_Viaje", "_tda_1ra", "_loc_1ra",
                            "Salida CD", "Llegada 1ªT", "Tiempo (min)", "Kms 1ªT", "Kms Tot.", "Vel. (km/h)", "Fuente_1ra_Tda"
                        ]
                        _det_cols_hm1 = [c for c in _det_cols_hm1 if c in _hm1_det.columns]
                        st.caption(f"Mostrando **{len(_hm1_det):,}** viajes (ordenados de mayor a menor tiempo `CD → 1ª Tienda`).")
                        st.dataframe(
                            _hm1_det.sort_values("Tiempo (min)", ascending=False).head(600)[_det_cols_hm1].rename(columns={
                                "Ref_Clean": "Contador Transp.",
                                "Tipo_Vehiculo": "Camión",
                                "Categoria": "Categoría",
                                "Tipo_Viaje": "Viaje",
                                "Tiendas_Plan_Viaje": "Tdas.",
                                "_tda_1ra": "1ª Tienda",
                                "_loc_1ra": "Localidad",
                                "Fuente_1ra_Tda": "Fuente",
                            }),
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                                "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                                "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                            },
                        )
                    else:
                        st.info("No hay viajes para los filtros de detalle seleccionados.")
                else:
                    st.info("No hay suficientes salidas con horario real para armar el mapa de calor.")
        else:
            st.info("No hay viajes limpios para los filtros activos.")

        st.divider()

        # =====================================================================
        # BLOQUE 2: TABLA MAESTRA DE DISTANCIAS CD → TIENDA (CON LOCALIDAD EN RETORNO)
        # =====================================================================
        st.markdown("### 2. Tabla Maestra de Distancias `CD → Tienda`")
        _dist_1ra = (
            df_1ra_clean.dropna(subset=["_tda_1ra", "_kms_1ra"])
            .groupby(["Operacion", "_tda_1ra"], as_index=False)
            .agg(
                Localidad=("_loc_1ra", "first"),
                Provincia=("_prov_1ra", "first"),
                Med_km=("_kms_1ra", "median"),
                P90_km=("_kms_1ra", lambda s: s.quantile(0.9)),
                Med_min=("Tiempo_CD_1ra_min", "median"),
                Vel_kmh=("Vel_1ra_kmh", "median"),
                Viajes_n=("Id Viaje", "count"),
            )
            .rename(columns={"_tda_1ra": "Tienda"})
        )
        _dist_1ra["Fuente"] = "1. Directa (1ª parada)"

        _ret_cand = tr_raw_s4.dropna(subset=["Ult_Tienda_Cod", "KMS_Retorno"]).copy()
        _ret_cand = _ret_cand[_ret_cand["KMS_Retorno"] >= _MIN_DIST_S4]
        _dist_ret = (
            _ret_cand.groupby(["Operacion", "Ult_Tienda_Cod"], as_index=False)
            .agg(
                Med_km=("KMS_Retorno", "median"),
                P90_km=("KMS_Retorno", lambda s: s.quantile(0.9)),
                Med_min=("Tiempo_Retorno", "median"),
                Viajes_n=("Id Viaje", "count"),
            )
            .rename(columns={"Ult_Tienda_Cod": "Tienda"})
        )
        if not _dist_ret.empty and not _tda_geo_df.empty:
            _tk_r = _dist_ret["Tienda"].astype(str).str.strip()
            _dist_ret["Localidad"] = _tk_r.map(_tda_geo_df["Localidad"]).fillna("Sin dato")
            _dist_ret["Provincia"] = _tk_r.map(_tda_geo_df["Provincia"]).fillna("Sin dato")
        else:
            _dist_ret["Localidad"] = "Sin dato"
            _dist_ret["Provincia"] = "Sin dato"
        _dist_ret["Vel_kmh"] = np.where(_dist_ret["Med_min"].fillna(0) > 0, (_dist_ret["Med_km"] / (_dist_ret["Med_min"] / 60.0)).round(1), np.nan)
        _dist_ret["Fuente"] = "2. Retorno (últ. parada)"

        _pairs_1ra = set(zip(_dist_1ra["Operacion"].astype(str), _dist_1ra["Tienda"].astype(str)))
        _dist_ret_only = _dist_ret[~_dist_ret.apply(lambda r: (str(r["Operacion"]), str(r["Tienda"])) in _pairs_1ra, axis=1)] if not _dist_ret.empty else _dist_ret
        df_dist_maestra = pd.concat([_dist_1ra, _dist_ret_only], ignore_index=True)
        if not df_dist_maestra.empty:
            df_dist_maestra["CD"] = df_dist_maestra["Operacion"].astype(int).astype(str)
            d2f0, d2f1, d2f2, d2f3 = st.columns([0.75, 0.85, 0.9, 0.75])
            with d2f0:
                _dm_cd = st.multiselect("CD(s):", options=sorted(df_dist_maestra["CD"].unique().tolist()), default=[], placeholder="Todos", key="s4_dm_cd")
            if _dm_cd:
                df_dist_maestra = df_dist_maestra[df_dist_maestra["CD"].isin(set(_dm_cd))]
            with d2f1:
                _dm_prov = st.selectbox("Provincia:", ["Todas"] + sorted([str(p) for p in df_dist_maestra["Provincia"].dropna().unique() if str(p) not in ("", "nan")]), key="s4_dm_prov")
            if _dm_prov != "Todas":
                df_dist_maestra = df_dist_maestra[df_dist_maestra["Provincia"].astype(str) == _dm_prov]
            with d2f2:
                _dm_loc = st.selectbox("Localidad:", ["Todas"] + sorted([str(l) for l in df_dist_maestra["Localidad"].dropna().unique() if str(l) not in ("", "nan")]), key="s4_dm_loc")
            if _dm_loc != "Todas":
                df_dist_maestra = df_dist_maestra[df_dist_maestra["Localidad"].astype(str) == _dm_loc]
            with d2f3:
                _dm_tda = st.selectbox("Tienda:", ["Todas"] + sorted([str(t) for t in df_dist_maestra["Tienda"].dropna().unique() if str(t) not in ("", "nan")]), key="s4_dm_tda")
            if _dm_tda != "Todas":
                df_dist_maestra = df_dist_maestra[df_dist_maestra["Tienda"].astype(str) == _dm_tda]

            for _c in ["Med_km", "P90_km", "Vel_kmh"]:
                df_dist_maestra[_c] = df_dist_maestra[_c].round(1)
            df_dist_maestra["Med_min"] = df_dist_maestra["Med_min"].round(0)
            st.caption(f"Mostrando **{len(df_dist_maestra):,}** pares `CD → Tienda` (*prioriza 1ª parada; si nunca salió primera, completa con el retorno e incluye la localidad de Zona de Supervisión*).")
            st.dataframe(
                df_dist_maestra[["CD", "Tienda", "Localidad", "Provincia", "Med_km", "P90_km", "Med_min", "Vel_kmh", "Viajes_n", "Fuente"]]
                .sort_values(["CD", "Viajes_n"], ascending=[True, False])
                .rename(columns={"Med_km": "Mediana km", "P90_km": "P90 km", "Med_min": "Mediana min", "Vel_kmh": "Vel. (km/h)", "Viajes_n": "Viajes (n)"}),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                    "Tienda": st.column_config.TextColumn("Tienda", pinned=True, width="small"),
                },
            )

        st.divider()

        # =====================================================================
        # BLOQUE 3: ESTADÍAS EN EL CD (CON % FORMATEADO, INTERNO, EVOLUCIÓN Y DETALLE)
        # =====================================================================
        st.markdown("### 3. Estadías en el CD")
        df_cd_ok = _tr_kpi[_tr_kpi["Estadia_CD_Final"].notna()].copy()
        if not df_cd_ok.empty:
            _cds_b3 = sorted(df_cd_ok["Operacion"].dropna().astype(int).astype(str).unique().tolist())
            b3f0, b3f1, b3f2, b3f3, b3f4 = st.columns([0.9, 0.85, 0.8, 0.8, 0.75])
            with b3f0:
                _b3_grp = st.selectbox("Agrupar por:", ["Operación (CD)", "Evolución Diaria", "Evolución Semanal", "Evolución Mensual"], index=0, key="s4_b3_grp")
            with b3f1:
                _b3_cd = st.multiselect("CD(s):", options=_cds_b3, default=[], placeholder="Todos", key="s4_b3_cd")
            with b3f2:
                _b3_tv = st.multiselect("Tipo de Viaje:", options=["1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], default=[], placeholder="Todos", key="s4_b3_tv")
            with b3f3:
                _b3_int = st.selectbox("Interno:", ["Todos"] + sorted([str(i) for i in df_cd_ok["Interno"].dropna().unique() if str(i) not in ("", "nan")]), key="s4_b3_int")
            with b3f4:
                _b3_modo = st.radio("Barras en:", options=["% del total", "Cantidad"], index=0, horizontal=True, key="s4_b3_modo")

            _df_b3 = df_cd_ok.copy()
            if _b3_cd:
                _df_b3 = _df_b3[_df_b3["Operacion"].astype(int).astype(str).isin(set(_b3_cd))]
            if _b3_tv:
                _df_b3 = _df_b3[_df_b3["Tipo_Viaje"].astype(str).isin(set(_b3_tv))]
            if _b3_int != "Todos":
                _df_b3 = _df_b3[_df_b3["Interno"].astype(str) == _b3_int]

            if not _df_b3.empty:
                _rl_cd = ["< 60 min", "1:00–1:30 h", "1:30–2:00 h", "> 2:00 h"]
                _rc_cd = {"< 60 min": "#16a34a", "1:00–1:30 h": "#2563eb", "1:30–2:00 h": "#f59e0b", "> 2:00 h": "#dc2626"}
                _df_b3["Rango_CD"] = np.select(
                    [_df_b3["Estadia_CD_Final"] < 60, _df_b3["Estadia_CD_Final"] < 90, _df_b3["Estadia_CD_Final"] < 120],
                    _rl_cd[:3],
                    default=_rl_cd[3],
                )
                if _b3_grp == "Operación (CD)":
                    _df_b3["_g_cd"] = "CD " + _df_b3["Operacion"].astype(int).astype(str)
                elif _b3_grp == "Evolución Diaria":
                    _df_b3["_g_cd"] = _df_b3["Fecha_Reparto"].dt.strftime("%Y-%m-%d").fillna("")
                elif _b3_grp == "Evolución Semanal":
                    _df_b3["_g_cd"] = _df_b3["Semana_Label"].astype(str)
                else:
                    _df_b3["_g_cd"] = _df_b3["Mes_Label"].astype(str)

                rows_cd_g = []
                for gk, g in _df_b3.groupby("_g_cd"):
                    ng = len(g)
                    rd = {"Grupo": gk, "Estadías": ng, "Mediana (min)": round(float(g["Estadia_CD_Final"].median()), 0), "SIAL": int((g["Fuente_CD"] == "SIAL").sum())}
                    for r_name in _rl_cd:
                        cnt_r = int((g["Rango_CD"] == r_name).sum())
                        rd[f"Cant. {r_name}"] = cnt_r
                        rd[f"% {r_name}"] = round(cnt_r / ng * 100, 1) if ng else 0.0
                    rows_cd_g.append(rd)
                df_cd_res = pd.DataFrame(rows_cd_g).sort_values("Grupo")

                fig_cd = go.Figure()
                use_p3 = (_b3_modo == "% del total")
                for r_name in _rl_cd:
                    yv = df_cd_res[f"% {r_name}"] if use_p3 else df_cd_res[f"Cant. {r_name}"]
                    tx = [f"{v:.0f}%" if (use_p3 and v >= 7) else (f"{int(v):,}" if (not use_p3 and v > 0) else "") for v in yv]
                    fig_cd.add_trace(go.Bar(x=df_cd_res["Grupo"], y=yv, name=r_name, marker_color=_rc_cd[r_name], text=tx, textposition="inside"))
                fig_cd.update_layout(
                    barmode="stack",
                    title=dict(text=f"Estadías en CD ({_b3_modo})", y=0.96, yanchor="top"),
                    height=370,
                    margin=dict(l=15, r=15, t=78, b=20),
                    yaxis=dict(range=[0, 102]) if use_p3 else None,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                )
                st.plotly_chart(fig_cd, use_container_width=True)
                st.dataframe(
                    df_cd_res,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "% < 60 min": st.column_config.NumberColumn("% < 60 min", format="%.1f%%"),
                        "% 1:00–1:30 h": st.column_config.NumberColumn("% 1:00–1:30 h", format="%.1f%%"),
                        "% 1:30–2:00 h": st.column_config.NumberColumn("% 1:30–2:00 h", format="%.1f%%"),
                        "% > 2:00 h": st.column_config.NumberColumn("% > 2:00 h", format="%.1f%%"),
                    },
                )
                st.caption("*Cada fila cuenta **estadías (viajes)** en el CD. Si un mismo interno realizó 2 viajes en el día, cada viaje se ubica en su propio rango.*")

                st.markdown("#### 📋 Tabla Detalle de Estadías en el CD")
                _dcd = _df_b3.copy()
                _dcd["Fecha"] = _dcd["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
                _dcd["CD"] = _dcd["Operacion"].astype(int).astype(str)

                dcdf0, dcdf1, dcdf2, dcdf3 = st.columns([0.85, 0.85, 0.85, 1.0])
                with dcdf0:
                    _dcd_f = st.selectbox("Fecha:", ["Todas"] + sorted([f for f in _dcd["Fecha"].unique() if f], key=lambda x: pd.to_datetime(x, format="%d/%m/%y", errors="coerce"), reverse=True), key="s4_dcd_f")
                if _dcd_f != "Todas":
                    _dcd = _dcd[_dcd["Fecha"] == _dcd_f]
                with dcdf1:
                    _dcd_fue = st.selectbox("Fuente:", ["Todas"] + sorted(_dcd["Fuente_CD"].dropna().astype(str).unique().tolist()), key="s4_dcd_fue")
                if _dcd_fue != "Todas":
                    _dcd = _dcd[_dcd["Fuente_CD"].astype(str) == _dcd_fue]
                with dcdf2:
                    _dcd_rng = st.selectbox("Rango:", ["Todos"] + _rl_cd, key="s4_dcd_rng")
                if _dcd_rng != "Todos":
                    _dcd = _dcd[_dcd["Rango_CD"] == _dcd_rng]
                with dcdf3:
                    _dcd_ref = st.selectbox("Contador Transp.:", ["Todos"] + sorted([str(r) for r in _dcd["Ref_Clean"].dropna().unique() if str(r) not in ("", "nan")]), key="s4_dcd_ref")
                if _dcd_ref != "Todos":
                    _dcd = _dcd[_dcd["Ref_Clean"].astype(str) == _dcd_ref]

                _dcd["Entrada CD"] = _dcd["dt_ini_cd_Final"].dt.strftime("%H:%M").fillna("Sin dato")
                _dcd["Salida CD"] = _dcd["dt_fin_cd_Final"].dt.strftime("%H:%M").fillna("Sin dato")
                _dcd["Estadía (min)"] = _dcd["Estadia_CD_Final"].round(0)
                st.dataframe(
                    _dcd.sort_values("Estadía (min)", ascending=False).head(600)[[
                        "Fecha", "CD", "Ref_Clean", "Interno", "Tipo_Vehiculo", "Tipo_Viaje", "Entrada CD", "Salida CD", "Estadía (min)", "Rango_CD", "Fuente_CD"
                    ]].rename(columns={"Ref_Clean": "Contador Transp.", "Tipo_Vehiculo": "Camión", "Tipo_Viaje": "Viaje", "Rango_CD": "Rango", "Fuente_CD": "Fuente"}),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                        "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                        "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                    },
                )

        st.divider()

        # =====================================================================
        # BLOQUE 4: DESEMPEÑO POR INTERNO (SIMPLE, SIN SATELITAL, CON DETALLE >60m)
        # =====================================================================
        st.markdown("### 4. Desempeño por Interno")
        _p_s3 = st.session_state.get("_s3_clean_params", (15, 10, 5, 3.0, 240, 360, True))
        st_clean_s4, _ = _clean_estadias_cached(dq_stores_filt, *_p_s3)

        if not st_clean_s4.empty:
            _sc = st_clean_s4.copy()
            if s4_cat_top != "Todas":
                _sc = _sc[_sc["Categoria"] == s4_cat_top]

            # Filtros antes de agrupar para que el % >60 min y las visitas reflejen el Tipo de Viaje elegido
            pf0, pf1, pf2, pf3, pf4 = st.columns([0.8, 0.9, 0.9, 0.8, 0.7])
            with pf0:
                _pf_cd = st.multiselect("CD(s):", options=_cds_s4, default=[], placeholder="Todos", key="s4_pf_cd")
            with pf1:
                _pf_tv = st.multiselect("Tipo de Viaje:", options=["1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], default=[], placeholder="Todos", key="s4_pf_tv")
            with pf2:
                _pf_cam = st.multiselect("Camión:", options=sorted([str(c) for c in _sc["Tipo_Vehiculo"].dropna().unique()]), default=[], placeholder="Todos", key="s4_pf_cam")
            with pf3:
                _pf_int = st.selectbox("Interno:", options=["Todos"] + sorted([str(i) for i in _sc["Interno"].dropna().unique()]), index=0, key="s4_pf_int")
            with pf4:
                _pf_min = st.number_input("Mín. visitas:", min_value=1, max_value=100, value=1, step=1, key="s4_pf_min")

            if _pf_cd:
                _sc = _sc[_sc["Operacion"].astype(int).astype(str).isin(set(_pf_cd))]
            if _pf_tv:
                _sc = _sc[_sc["Tipo_Viaje"].astype(str).isin(set(_pf_tv))]
            if _pf_cam:
                _sc = _sc[_sc["Tipo_Vehiculo"].astype(str).isin(set(_pf_cam))]
            if _pf_int != "Todos":
                _sc = _sc[_sc["Interno"].astype(str) == _pf_int]

            if not _sc.empty:
                _sc["_le60"] = (_sc["Tiempo de Estadia"] <= 60).astype("int8")
                _sc["_60_90"] = ((_sc["Tiempo de Estadia"] > 60) & (_sc["Tiempo de Estadia"] <= 90)).astype("int8")
                _sc["_90_120"] = ((_sc["Tiempo de Estadia"] > 90) & (_sc["Tiempo de Estadia"] <= 120)).astype("int8")
                _sc["_gt120"] = (_sc["Tiempo de Estadia"] > 120).astype("int8")
                _sc["_gt60"] = (_sc["Tiempo de Estadia"] > 60).astype("int8")

                df_cam_tda = _sc.groupby(["Operacion", "Interno"], as_index=False).agg(
                    Dominio=("Dominio", "first"),
                    Camion=("Tipo_Vehiculo", "first"),
                    Visitas=("Tiempo de Estadia", "count"),
                    Est_le60=("_le60", "sum"),
                    Est_60_90=("_60_90", "sum"),
                    Est_90_120=("_90_120", "sum"),
                    Est_gt120=("_gt120", "sum"),
                    Est_gt60=("_gt60", "sum"),
                    Med_Tda=("Tiempo de Estadia", "median"),
                )
                df_cam_tda["% >60m Tienda"] = np.where(df_cam_tda["Visitas"] > 0, (df_cam_tda["Est_gt60"] / df_cam_tda["Visitas"] * 100).round(1), 0.0)
                df_cam_tda["CD"] = df_cam_tda["Operacion"].astype(int).astype(str)

                _cd_by_int = df_cd_ok.groupby(["Operacion", "Interno"], as_index=False).agg(
                    Viajes=("Id Viaje", "nunique"),
                    Med_CD=("Estadia_CD_Final", "median"),
                    Pct_CD_gt90=("Estadia_CD_Final", lambda s: round(float((s > 90).mean() * 100), 1)),
                ) if not df_cd_ok.empty else pd.DataFrame(columns=["Operacion", "Interno", "Viajes", "Med_CD", "Pct_CD_gt90"])

                _v1_by_int = _df_1ra_kpi.groupby(["Operacion", "Interno"], as_index=False).agg(
                    Med_1ra=("Tiempo_CD_1ra_min", "median"),
                    Vel_1ra=("Vel_1ra_kmh", "median"),
                    Kms_Viaje=("KMS_Total", "median"),
                ) if not _df_1ra_kpi.empty else pd.DataFrame(columns=["Operacion", "Interno", "Med_1ra", "Vel_1ra", "Kms_Viaje"])

                # Utilización de la unidad: km/día y horas en calle/día
                _tr_util = _tr_kpi.copy()
                if _pf_cd:
                    _tr_util = _tr_util[_tr_util["Operacion"].astype(int).astype(str).isin(set(_pf_cd))]
                if _pf_tv:
                    _tr_util = _tr_util[_tr_util["Tipo_Viaje"].astype(str).isin(set(_pf_tv))]
                if not _tr_util.empty:
                    _tr_util["_hrs_calle"] = np.where(
                        _tr_util["dt_fin_cd_Final"].notna() & _tr_util["Fin_Ult_Tienda_Trip"].notna(),
                        ((_tr_util["Fin_Ult_Tienda_Trip"] - _tr_util["dt_fin_cd_Final"]).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=18.0),
                        np.nan,
                    )
                    _util_day = _tr_util.groupby(["Operacion", "Interno", "Fecha_Reparto"], as_index=False).agg(
                        Kms_Dia=("KMS_Total", "sum"),
                        Hrs_Calle_Dia=("_hrs_calle", "sum"),
                    )
                    _util_by_int = _util_day.groupby(["Operacion", "Interno"], as_index=False).agg(
                        Med_Kms_Dia=("Kms_Dia", "median"),
                        Med_Hrs_Calle_Dia=("Hrs_Calle_Dia", "median"),
                    )
                else:
                    _util_by_int = pd.DataFrame(columns=["Operacion", "Interno", "Med_Kms_Dia", "Med_Hrs_Calle_Dia"])

                df_perfil = (
                    df_cam_tda.merge(_cd_by_int, on=["Operacion", "Interno"], how="left")
                    .merge(_v1_by_int, on=["Operacion", "Interno"], how="left")
                    .merge(_util_by_int, on=["Operacion", "Interno"], how="left")
                )
                df_perfil = df_perfil[df_perfil["Visitas"] >= int(_pf_min)].sort_values(["% >60m Tienda", "Visitas"], ascending=[False, False]).reset_index(drop=True)
                for _rc in ["Med_Tda", "Med_CD", "Med_1ra", "Kms_Viaje", "Med_Kms_Dia"]:
                    df_perfil[_rc] = df_perfil[_rc].round(0)
                df_perfil["Vel_1ra"] = df_perfil["Vel_1ra"].round(1)
                df_perfil["Med_Hrs_Calle_Dia"] = df_perfil["Med_Hrs_Calle_Dia"].round(1)

                _top_pf = df_perfil.head(15).copy()
                if not _top_pf.empty:
                    _top_pf["Lbl"] = "Int. " + _top_pf["Interno"].astype(str) + " (CD " + _top_pf["CD"].astype(str) + ")"
                    fig_pf = go.Figure()
                    fig_pf.add_trace(go.Bar(y=_top_pf["Lbl"], x=_top_pf["Est_le60"], name="≤60 min", orientation="h", marker_color="#16a34a"))
                    fig_pf.add_trace(go.Bar(y=_top_pf["Lbl"], x=_top_pf["Est_60_90"], name="1:00–1:30", orientation="h", marker_color="#2563eb"))
                    fig_pf.add_trace(go.Bar(y=_top_pf["Lbl"], x=_top_pf["Est_90_120"], name="1:30–2:00", orientation="h", marker_color="#f59e0b"))
                    fig_pf.add_trace(go.Bar(y=_top_pf["Lbl"], x=_top_pf["Est_gt120"], name=">2:00", orientation="h", marker_color="#dc2626"))
                    fig_pf.update_layout(
                        barmode="stack",
                        title=dict(text="Top 15 Internos con mayor % de Estadías >60 min en Tienda", y=0.96, yanchor="top"),
                        height=max(330, len(_top_pf) * 24 + 100),
                        margin=dict(l=15, r=15, t=78, b=20),
                        yaxis=dict(autorange="reversed"),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                    )
                    st.plotly_chart(fig_pf, use_container_width=True)

                st.caption(f"Mostrando **{len(df_perfil):,}** internos (ordenados por `% >60m Tienda`).")
                st.dataframe(
                    df_perfil[[
                        "Interno", "CD", "Dominio", "Camion", "Viajes", "Visitas",
                        "Est_le60", "Est_60_90", "Est_90_120", "Est_gt120", "% >60m Tienda",
                        "Med_CD", "Pct_CD_gt90", "Med_1ra", "Vel_1ra", "Kms_Viaje", "Med_Kms_Dia", "Med_Hrs_Calle_Dia", "Med_Tda"
                    ]].rename(columns={
                        "Camion": "Camión",
                        "Est_le60": "≤60 min",
                        "Est_60_90": "1:00–1:30",
                        "Est_90_120": "1:30–2:00",
                        "Est_gt120": ">2:00",
                        "Med_CD": "Med. CD (min)",
                        "Pct_CD_gt90": "% Viajes >90m en CD",
                        "Med_1ra": "Med. CD→1ªT (min)",
                        "Vel_1ra": "Vel. (km/h)",
                        "Kms_Viaje": "Med. km/Viaje",
                        "Med_Kms_Dia": "km/día",
                        "Med_Hrs_Calle_Dia": "hs en calle/día",
                        "Med_Tda": "Med. en Tienda (min)",
                    }),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                        "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                        "% >60m Tienda": st.column_config.ProgressColumn("% >60m Tienda", format="%.0f%%", min_value=0, max_value=100, width="small"),
                        "% Viajes >90m en CD": st.column_config.NumberColumn("% Viajes >90m en CD", format="%.0f%%"),
                    },
                )

                # Detalle de visitas >60 min realizadas por los internos filtrados (con horarios completos y etapas)
                st.markdown("#### 📋 Detalle de Visitas >60 min")
                _det_gt60 = _sc[_sc["Tiempo de Estadia"] > 60].copy()
                if not _det_gt60.empty:
                    _det_gt60["Fecha"] = _det_gt60["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
                    _det_gt60["CD"] = _det_gt60["Operacion"].astype(int).astype(str)
                    _det_gt60["Total"] = _det_gt60["Tiempo de Estadia"].round(0).map(lambda v: f"{int(v)} min" if pd.notna(v) else "Sin dato")
                    _det_gt60["Llegada"] = _det_gt60["dt_ini_real"].dt.strftime("%H:%M").fillna("Sin dato")
                    _det_gt60["Salida"] = _det_gt60["dt_fin_real"].dt.strftime("%H:%M").fillna("Sin dato")
                    if "dt_apertura_puerta" in _det_gt60.columns and "dt_cierre_puerta" in _det_gt60.columns:
                        _esp_g = (_det_gt60["dt_apertura_puerta"] - _det_gt60["dt_ini_real"]).dt.total_seconds() / 60.0
                        _desc_g = (_det_gt60["dt_cierre_puerta"] - _det_gt60["dt_apertura_puerta"]).dt.total_seconds() / 60.0
                        _egr_g = (_det_gt60["dt_fin_real"] - _det_gt60["dt_cierre_puerta"]).dt.total_seconds() / 60.0
                        _ok_pg = _det_gt60["dt_apertura_puerta"].notna() & _det_gt60["dt_cierre_puerta"].notna() & (_desc_g >= 2.0) & (_esp_g >= -2.0) & (_egr_g >= -2.0)
                        _det_gt60["Ini. Desc."] = np.where(_ok_pg, _det_gt60["dt_apertura_puerta"].dt.strftime("%H:%M"), "Sin dato")
                        _det_gt60["Fin Desc."] = np.where(_ok_pg, _det_gt60["dt_cierre_puerta"].dt.strftime("%H:%M"), "Sin dato")
                        _det_gt60["Espera"] = [f"{int(round(max(0.0, v)))} min" if ok else "Sin dato" for v, ok in zip(_esp_g, _ok_pg)]
                        _det_gt60["Descarga"] = [f"{int(round(v))} min" if ok else "Sin dato" for v, ok in zip(_desc_g, _ok_pg)]
                        _det_gt60["Post Desc."] = [f"{int(round(max(0.0, v)))} min" if ok else "Sin dato" for v, ok in zip(_egr_g, _ok_pg)]
                    else:
                        for _cg in ["Ini. Desc.", "Fin Desc.", "Espera", "Descarga", "Post Desc."]:
                            _det_gt60[_cg] = "Sin dato"
                    _det_gt60["_est_ord"] = _det_gt60["Tiempo de Estadia"].round(0)
                    _det_gt60_v = _det_gt60.sort_values("_est_ord", ascending=False).head(600)[[
                        "Fecha", "CD", "Interno", "Ref_Clean", "Tipo_Vehiculo", "Tipo_Viaje", "Tienda_Cod", "Localidad",
                        "Total", "Llegada", "Ini. Desc.", "Fin Desc.", "Salida", "Espera", "Descarga", "Post Desc."
                    ]].rename(columns={"Ref_Clean": "Contador Transp.", "Tipo_Vehiculo": "Camión", "Tipo_Viaje": "Viaje", "Tienda_Cod": "Tienda"})
                    st.dataframe(
                        _style_detalle_estadias(_det_gt60_v),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                            "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                            "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                        },
                    )
                else:
                    st.info("No hay visitas >60 min para los filtros seleccionados.")



        st.divider()

        # =====================================================================
        # BLOQUE 5: AUDITORÍA DE FLOTA — INTERNOS SIN GPS Y SIN SENSOR DE PUERTA
        # =====================================================================
        st.markdown("### 5. Auditoría de Flota: Internos sin GPS y sin Sensor de Puerta")
        st.caption(
            "Un viaje se marca **sin sensor** cuando **ninguna** parada del viaje registró apertura ni cierre de puerta. "
            "El gráfico muestra el **Top 15** y la tabla incluye **todos** los internos."
        )
        if not st_raw_s4.empty:
            _has_door_row = st_raw_s4["dt_apertura_puerta"].notna() | st_raw_s4["dt_cierre_puerta"].notna()
            _trip_sensor = (
                st_raw_s4.assign(_has_d=_has_door_row, _vis=st_raw_s4["visita_efectiva"])
                .groupby("Id Viaje", as_index=False)
                .agg(
                    Operacion=("Operacion", "first"),
                    Fecha=("Fecha_Reparto", "first"),
                    Interno=("Interno", "first"),
                    Dominio=("Dominio", "first"),
                    Camion=("Tipo_Vehiculo", "first"),
                    Satelital=("Satelital", "first"),
                    Tiene_Sensor=("_has_d", "any"),
                    Visitas_GPS=("_vis", "sum"),
                )
            )
            _trip_sensor["Sin_Sensor"] = (~_trip_sensor["Tiene_Sensor"]).astype("int8")
            _trip_sensor["Viaje_Ciego"] = (_trip_sensor["Visitas_GPS"] == 0).astype("int8")

            df_sens_int = _trip_sensor.groupby(["Operacion", "Interno"], as_index=False).agg(
                Dominio=("Dominio", "first"),
                Camion=("Camion", "first"),
                Satelital=("Satelital", "first"),
                Viajes=("Id Viaje", "count"),
                Viajes_Sin_Sensor=("Sin_Sensor", "sum"),
                Viajes_Ciegos=("Viaje_Ciego", "sum"),
                Dias_Sin_Sensor=("Fecha", lambda s: s[_trip_sensor.loc[s.index, "Sin_Sensor"] == 1].dt.date.nunique()),
                Ultimo_Dia_Sin_Sensor=("Fecha", lambda s: s[_trip_sensor.loc[s.index, "Sin_Sensor"] == 1].max()),
            )
            df_sens_int["% Sin Sensor"] = np.where(df_sens_int["Viajes"] > 0, (df_sens_int["Viajes_Sin_Sensor"] / df_sens_int["Viajes"] * 100).round(1), 0.0)
            df_sens_int["% Sin GPS"] = np.where(df_sens_int["Viajes"] > 0, (df_sens_int["Viajes_Ciegos"] / df_sens_int["Viajes"] * 100).round(1), 0.0)
            df_sens_int["CD"] = df_sens_int["Operacion"].astype(int).astype(str)
            df_sens_int["Estado Sensor"] = np.where(
                df_sens_int["% Sin Sensor"] >= 90,
                "🔴 Colocar sensor",
                np.where(df_sens_int["% Sin Sensor"] >= 30, "🟡 Intermitente", "🟢 OK"),
            )
            df_sens_int["Últ. Día s/Sensor"] = pd.to_datetime(df_sens_int["Ultimo_Dia_Sin_Sensor"], errors="coerce").dt.strftime("%d/%m/%y").fillna("—")

            sf0, sf1, sf2, sf3 = st.columns([0.85, 0.9, 0.9, 0.9])
            with sf0:
                _sf_cd = st.multiselect("CD(s):", options=sorted(df_sens_int["CD"].unique().tolist()), default=[], placeholder="Todos", key="s4_sf_cd")
            with sf1:
                _sf_est = st.selectbox("Estado Sensor:", options=["Todos", "🔴 Colocar sensor", "🟡 Intermitente", "🟢 OK"], index=0, key="s4_sf_est")
            with sf2:
                _sf_sat = st.multiselect("Satelital:", options=sorted([str(s) for s in df_sens_int["Satelital"].dropna().unique()]), default=[], placeholder="Todos", key="s4_sf_sat")
            with sf3:
                _sf_int = st.selectbox("Interno:", options=["Todos"] + sorted([str(i) for i in df_sens_int["Interno"].dropna().unique()]), index=0, key="s4_sf_int")

            _df_sf = df_sens_int.copy()
            if _sf_cd:
                _df_sf = _df_sf[_df_sf["CD"].isin(set(_sf_cd))]
            if _sf_est != "Todos":
                _df_sf = _df_sf[_df_sf["Estado Sensor"] == _sf_est]
            if _sf_sat:
                _df_sf = _df_sf[_df_sf["Satelital"].astype(str).isin(set(_sf_sat))]
            if _sf_int != "Todos":
                _df_sf = _df_sf[_df_sf["Interno"].astype(str) == _sf_int]

            _df_sf = _df_sf.sort_values(["Viajes_Sin_Sensor", "% Sin Sensor"], ascending=[False, False]).reset_index(drop=True)
            _top_sf = _df_sf[_df_sf["Viajes_Sin_Sensor"] > 0].head(15).copy()
            if not _top_sf.empty:
                _top_sf["Lbl"] = "Int. " + _top_sf["Interno"].astype(str) + " (CD " + _top_sf["CD"].astype(str) + ")"
                fig_sf = go.Figure()
                fig_sf.add_trace(go.Bar(y=_top_sf["Lbl"], x=_top_sf["Viajes_Sin_Sensor"], name="Viajes sin sensor", orientation="h", marker_color="#dc2626", text=_top_sf["Viajes_Sin_Sensor"], textposition="outside"))
                fig_sf.update_layout(
                    title=dict(text="Top 15 Internos con más Viajes sin Sensor de Puerta", y=0.96, yanchor="top"),
                    height=max(320, len(_top_sf) * 24 + 90),
                    margin=dict(l=15, r=40, t=72, b=20),
                    yaxis=dict(autorange="reversed"),
                    showlegend=False,
                )
                st.plotly_chart(fig_sf, use_container_width=True)

            st.caption(f"Mostrando **{len(_df_sf):,}** internos.")
            st.dataframe(
                _df_sf[[
                    "Interno", "CD", "Dominio", "Camion", "Satelital", "Viajes",
                    "Viajes_Sin_Sensor", "% Sin Sensor", "Dias_Sin_Sensor", "Últ. Día s/Sensor",
                    "Estado Sensor", "Viajes_Ciegos", "% Sin GPS"
                ]].rename(columns={
                    "Camion": "Camión",
                    "Viajes_Sin_Sensor": "Viajes s/Sensor",
                    "Dias_Sin_Sensor": "Días s/Sensor",
                    "Viajes_Ciegos": "Viajes s/GPS",
                }),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                    "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                    "% Sin Sensor": st.column_config.ProgressColumn("% s/Sensor", format="%.0f%%", min_value=0, max_value=100, width="small"),
                    "% Sin GPS": st.column_config.ProgressColumn("% s/GPS", format="%.0f%%", min_value=0, max_value=100, width="small"),
                },
            )

        st.divider()

        # =====================================================================
        # BLOQUE 6: VELOCIDAD POR TIPO DE CAMIÓN Y CD (3 TRAMOS)
        # =====================================================================
        st.markdown("### 6. Velocidad por Tipo de Camión y CD")
        vt_1, vt_2, vt_3 = st.tabs(["🏭 Salida CD → 1ª Tienda", "🛣️ Entre Tiendas", "🔄 Retorno al CD (UNIGIS)"])
        with vt_1:
            if not _df_1ra_kpi.empty:
                _piv_v1 = _df_1ra_kpi.assign(CD_Str="CD " + _df_1ra_kpi["Operacion"].astype(int).astype(str)).pivot_table(index="CD_Str", columns="Tipo_Vehiculo", values="Vel_1ra_kmh", aggfunc="median").round(1)
                st.dataframe(_piv_v1.reset_index().rename(columns={"CD_Str": "CD"}), use_container_width=True, hide_index=True)
        with vt_2:
            _et_v = st_raw_s4[(st_raw_s4["Orden Visita Tienda"] > 1) & st_raw_s4["visita_efectiva"]].copy()
            if s4_cat_top != "Todas":
                _et_v = _et_v[_et_v["Categoria"] == s4_cat_top]
            _et_v = _et_v[(_et_v["KMS Parada_num"].fillna(0) >= _MIN_DIST_S4) & (_et_v["Tiempo en Viaje"].fillna(0) > 0) & (_et_v["Tiempo en Viaje"].fillna(0) <= 360)].copy()
            _et_v["_v_et"] = _et_v["KMS Parada_num"] / (_et_v["Tiempo en Viaje"] / 60.0)
            _et_v = _et_v[(_et_v["_v_et"] >= _MIN_VEL_S4) & (_et_v["_v_et"] <= _MAX_VEL_S4)]
            if not _et_v.empty:
                _piv_v2 = _et_v.assign(CD_Str="CD " + _et_v["Operacion"].astype(int).astype(str)).pivot_table(index="CD_Str", columns="Tipo_Vehiculo", values="_v_et", aggfunc="median").round(1)
                st.dataframe(_piv_v2.reset_index().rename(columns={"CD_Str": "CD"}), use_container_width=True, hide_index=True)
        with vt_3:
            if not _df_ret_kpi.empty:
                _rt_v = _df_ret_kpi.copy()
                _rt_v["_v_rt"] = _rt_v["KMS_Retorno"] / (_rt_v["Tiempo_Retorno"] / 60.0)
                _rt_v = _rt_v[(_rt_v["_v_rt"] >= _MIN_VEL_S4) & (_rt_v["_v_rt"] <= _MAX_VEL_S4)]
                if not _rt_v.empty:
                    _piv_v3 = _rt_v.assign(CD_Str="CD " + _rt_v["Operacion"].astype(int).astype(str)).pivot_table(index="CD_Str", columns="Tipo_Vehiculo", values="_v_rt", aggfunc="median").round(1)
                    st.dataframe(_piv_v3.reset_index().rename(columns={"CD_Str": "CD"}), use_container_width=True, hide_index=True)

        st.divider()

        # =====================================================================
        # BLOQUE 7: REGISTROS EXCLUIDOS EN CAMIONES (AUDITORÍA DE LIMPIEZA)
        # =====================================================================
        with st.expander("🔍 Ver Registros Excluidos en Camiones (Auditoría de Limpieza Automática)", expanded=False):
            st.caption(
                "Reglas fijas aplicadas automáticamente: distancia **`≥ 0,5 km`**, velocidad **`5–110 km/h`**, "
                "estadía en CD **`15–480 min` (8 hs)** y exclusión de **solapamientos horarios** (salida CD en SIAL posterior a la entrada a 1ª tienda)."
            )
            _excl_mask = ~_ok_1ra
            df_ex4 = tr_raw_s4[_excl_mask].copy()
            if not df_ex4.empty:
                df_ex4["Motivo"] = np.select(
                    [_sial_solape[_excl_mask], _r1_dist[_excl_mask], _r1_time[_excl_mask], _r1_vel[_excl_mask]],
                    ["Solapamiento horario (SIAL vs 1ª Tda.)", "Distancia < 0,5 km", "Sin tiempo de viaje", "Velocidad fuera de rango (5–110 km/h)"],
                    default="Otro",
                )
                df_ex4["Fecha"] = df_ex4["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
                df_ex4["CD"] = df_ex4["Operacion"].astype(int).astype(str)
                df_ex4["Kms"] = df_ex4["_kms_1ra"].round(1)
                df_ex4["Min."] = df_ex4["Tiempo_CD_1ra_min"].round(0)
                df_ex4["Vel."] = df_ex4["Vel_1ra_kmh"].round(1)

                ec0, ec1, ec2, ec3, ec4 = st.columns([0.9, 0.65, 0.75, 0.75, 1.0])
                with ec0:
                    ex4_f = st.selectbox("Fecha:", options=["Todas"] + sorted([f for f in df_ex4["Fecha"].unique() if f], reverse=True), key="s4_ex_f")
                if ex4_f != "Todas":
                    df_ex4 = df_ex4[df_ex4["Fecha"] == ex4_f]
                with ec1:
                    ex4_cd = st.selectbox("CD:", options=["Todos"] + sorted(df_ex4["CD"].unique().tolist()), key="s4_ex_cd")
                if ex4_cd != "Todos":
                    df_ex4 = df_ex4[df_ex4["CD"] == ex4_cd]
                with ec2:
                    ex4_tda = st.selectbox("Tienda:", options=["Todas"] + sorted([str(t) for t in df_ex4["_tda_1ra"].dropna().unique().tolist()]), key="s4_ex_tda")
                if ex4_tda != "Todas":
                    df_ex4 = df_ex4[df_ex4["_tda_1ra"].astype(str) == str(ex4_tda)]
                with ec3:
                    ex4_int = st.selectbox("Interno:", options=["Todos"] + sorted([str(i) for i in df_ex4["Interno"].dropna().unique().tolist()]), key="s4_ex_int")
                if ex4_int != "Todos":
                    df_ex4 = df_ex4[df_ex4["Interno"].astype(str) == str(ex4_int)]
                with ec4:
                    ex4_ref = st.selectbox("Contador Transp.:", options=["Todos"] + sorted([str(r) for r in df_ex4["Ref_Clean"].dropna().unique().tolist()]), key="s4_ex_ref")
                if ex4_ref != "Todos":
                    df_ex4 = df_ex4[df_ex4["Ref_Clean"].astype(str) == str(ex4_ref)]

                st.caption(f"Total viajes excluidos: **{len(df_ex4):,}**")
                st.dataframe(
                    df_ex4[["Fecha", "CD", "Ref_Clean", "Interno", "_tda_1ra", "Kms", "Min.", "Vel.", "Fuente_1ra_Tda", "Motivo"]]
                    .head(1500)
                    .rename(columns={"Ref_Clean": "Contador Transp.", "_tda_1ra": "1ª Tienda", "Fuente_1ra_Tda": "Fuente"}),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Fecha": st.column_config.TextColumn("Fecha", pinned=True),
                        "CD": st.column_config.TextColumn("CD", pinned=True, width="small"),
                        "Interno": st.column_config.TextColumn("Interno", pinned=True, width="small"),
                    },
                )
            else:
                st.info("No hay registros excluidos para los filtros activos.")

    _render_tab4_fragment()

# =============================================================================
# HELPER COMPARTIDO DE EVALUACION REAL vs. ESTADIA CD AJUSTABLE (SOLAPAS 5 Y 6)
# =============================================================================
def _get_s5_s6_evaluated_datasets(
    trips_pre_in: pd.DataFrame,
    usar_cd_ajust: bool,
    cd_std_items: tuple,
    min_cd_j: int,
    max_cd_real_j: int,
    max_dist_act_km: float,
    min_dur_v: float,
    max_dur_v: float,
    min_dur_j: float,
    max_dur_j: float,
):
    trips_eval, jornadas_real_all, jornadas_ajust_all = _eval_viajes_jornadas_s5_cached(
        trips_pre_in,
        cd_std_items,
        int(min_cd_j),
        int(max_cd_real_j),
        float(max_dist_act_km),
        float(min_dur_v),
        float(max_dur_v),
        float(min_dur_j),
        float(max_dur_j),
    )

    trips_eval = trips_eval.copy()
    trips_eval["_viajes_dia_unidad"] = (
        trips_eval.groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"])["Id Viaje"]
        .transform("nunique")
    )
    trips_eval["Rotacion_Vuelta"] = np.where(
        trips_eval["_viajes_dia_unidad"] == 1,
        "Rotación 1",
        "Rotación 2+",
    )
    if usar_cd_ajust:
        trips_eval["Viaje_OK_Activo"] = trips_eval["Viaje_OK_Ajust"]
        trips_eval["dt_ini_cd_Activo"] = trips_eval["dt_ini_cd_Ajust"]
        trips_eval["Estadia_CD_Activa_min"] = trips_eval["Estadia_CD_Ajust_min"]
        trips_eval["Duracion_Viaje_hs"] = trips_eval["Duracion_Viaje_Ajust_hs"]
        jornadas_all = jornadas_ajust_all
    else:
        trips_eval["Viaje_OK_Activo"] = trips_eval["Viaje_OK_Real"]
        trips_eval["dt_ini_cd_Activo"] = trips_eval["dt_ini_cd"]
        trips_eval["Estadia_CD_Activa_min"] = trips_eval["Estadia_CD_Origen"]
        trips_eval["Duracion_Viaje_hs"] = trips_eval["Duracion_Viaje_Real_hs"]
        jornadas_all = jornadas_real_all

    trips_eval["Tiempo_CD_hs"] = (trips_eval["Estadia_CD_Activa_min"].fillna(0) / 60.0).round(2)
    trips_eval["Tiempo_Tiendas_hs"] = (trips_eval["Suma_Estadia_Tiendas_min"].fillna(0) / 60.0).round(2)
    trips_eval["Tiempo_Ruta_hs"] = (
        (trips_eval["Duracion_Viaje_hs"] - trips_eval["Tiempo_CD_hs"] - trips_eval["Tiempo_Tiendas_hs"])
        .clip(lower=0.0)
        .round(2)
    )

    j_fases_day = (
        trips_eval[trips_eval["Viaje_OK_Activo"]]
        .groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"], as_index=False)
        .agg(
            J_CD_hs=("Tiempo_CD_hs", "sum"),
            J_Ruta_hs=("Tiempo_Ruta_hs", "sum"),
            J_Tiendas_hs=("Tiempo_Tiendas_hs", "sum"),
        )
    )

    viajes_ok = trips_eval[trips_eval["Viaje_OK_Activo"]].copy()

    if not jornadas_all.empty:
        jornadas_clean = jornadas_all[jornadas_all["Jornada_Limpia"]].merge(
            j_fases_day, on=["Operacion", "Fecha_Reparto", "Dominio_Clean"], how="left"
        )
        jornadas_clean["J_CD_hs"] = jornadas_clean["J_CD_hs"].fillna(0.0).round(2)
        jornadas_clean["J_Ruta_hs"] = jornadas_clean["J_Ruta_hs"].fillna(0.0).round(2)
        jornadas_clean["J_Tiendas_hs"] = jornadas_clean["J_Tiendas_hs"].fillna(0.0).round(2)
        jornadas_clean["J_Entre_Vueltas_hs"] = (
            (
                jornadas_clean["Duracion_Jornada_hs"]
                - jornadas_clean["J_CD_hs"]
                - jornadas_clean["J_Ruta_hs"]
                - jornadas_clean["J_Tiendas_hs"]
            )
            .clip(lower=0.0)
            .round(2)
        )
        # Calcular motivo exacto por cada viaje no válido
        _te_bad = trips_eval[~trips_eval["Viaje_OK_Activo"]].copy()
        if not _te_bad.empty:
            _mot_list = []
            for _row in _te_bad.itertuples(index=False):
                _reasons = []
                if not getattr(_row, "CD_Real_OK_Flag", False):
                    if not getattr(_row, "CD_Origen_OK", False):
                        _reasons.append("Sin dato CD")
                    else:
                        _reasons.append("Estadía CD fuera de rango")
                if not getattr(_row, "Todas_Tiendas_OK", False):
                    _reasons.append("Tienda(s) sin GPS")
                elif getattr(_row, "Tiene_Solape", False):
                    _reasons.append("Solapamiento horario")
                else:
                    _min_e = getattr(_row, "Min_Estadia_Tienda", np.nan)
                    _max_e = getattr(_row, "Max_Estadia_Tienda", np.nan)
                    _tv_m = str(getattr(_row, "Tipo_Viaje", ""))
                    _lim_min = 15.0 if _tv_m == "1 tienda" else (10.0 if _tv_m == "2 tiendas" else (7.0 if _tv_m == "3 tiendas" else 5.0))
                    _lim_max = 600.0 if getattr(_row, "Categoria", "") == "Lejana" else 480.0
                    if pd.isna(_min_e) or _min_e < _lim_min or (pd.notna(_max_e) and _max_e > _lim_max):
                        _reasons.append("Estadía tienda fuera de rango")
                _kms_t = getattr(_row, "KMS_Total", np.nan)
                if pd.isna(_kms_t) or _kms_t <= 0 or _kms_t > 1500:
                    _reasons.append("Sin KMS / KMS inválido")
                _dur_v = getattr(_row, "Duracion_Viaje_hs", np.nan)
                if pd.notna(_dur_v) and (_dur_v < float(min_dur_v) or _dur_v > float(max_dur_v)):
                    _reasons.append("Duración viaje fuera de rango")
                # Motivo principal único (sin concatenar "+") para facilitar el análisis
                _mot_list.append(_reasons[0] if _reasons else "Anomalía no clasificada")
            _te_bad["_mot_viaje"] = _mot_list
            _mot_day_df = (
                _te_bad.groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"], as_index=False)["_mot_viaje"]
                .agg(lambda s: " | ".join(sorted(set(s))))
                .rename(columns={"_mot_viaje": "_mot_det"})
            )
        else:
            _mot_day_df = pd.DataFrame(columns=["Operacion", "Fecha_Reparto", "Dominio_Clean", "_mot_det"])

        jornadas_excl = jornadas_all[~jornadas_all["Jornada_Limpia"]].copy()
        if not _mot_day_df.empty and not jornadas_excl.empty:
            jornadas_excl = jornadas_excl.merge(_mot_day_df, on=["Operacion", "Fecha_Reparto", "Dominio_Clean"], how="left")
        else:
            jornadas_excl["_mot_det"] = np.nan
        jornadas_excl["Motivo_Exclusion_Jornada"] = np.where(
            ~jornadas_excl["Todos_Viajes_OK"],
            jornadas_excl["_mot_det"].fillna("Falta de datos / anomalía en viaje"),
            "Duración de jornada fuera de rango físico",
        )
        jornadas_clean["Vueltas_Label"] = np.select(
            [jornadas_clean["Viajes_Plan_Dia"] == 1, jornadas_clean["Viajes_Plan_Dia"] == 2],
            ["1 Vuelta", "2 Vueltas"],
            default="3 Vueltas",
        )
    else:
        jornadas_clean = pd.DataFrame()
        jornadas_excl = pd.DataFrame()

    return trips_eval, viajes_ok, jornadas_all, jornadas_clean, jornadas_excl, jornadas_real_all, jornadas_ajust_all


def _render_shared_cd_scenario_controls(prefix_key: str):
    ctrl_1, ctrl_2 = st.columns([1.35, 1.65])
    with ctrl_1:
        usar_cd_ajust = st.toggle(
            "🔄 Aplicar Estadía CD Ajustable (cuando falta dato o es > 3 hs)",
            value=st.session_state.get("shared_usar_cd_ajust", False),
            help=(
                "APAGADO (Real): usa únicamente los viajes que registraron entrada/salida real en el CD dentro del rango válido. "
                "ENCENDIDO (Estimado): si un viaje tiene 100% de tiendas OK pero le falta estadía en CD o supera 3 hs (guarda en predio), "
                "imputa la estadía estándar configurada para ese CD y recalcula inicio de viaje y jornada."
            ),
            key=f"{prefix_key}_usar_cd_ajust",
        )
        st.session_state["shared_usar_cd_ajust"] = usar_cd_ajust
    with ctrl_2:
        if usar_cd_ajust:
            st.info("**Modo activo: ESTIMADO TOTAL** — Se imputan las estadías estándar por CD en viajes sin dato CD o con estadía > 3 hs.")
        else:
            st.success("**Modo activo: SOLO DATOS REALES** — Únicamente viajes y jornadas con estadía real medida en CD.")

    with st.expander("⏱️ Tiempos Estándar de Estadía en CD por Operación y Parámetros de Limpieza", expanded=False):
        with st.form(f"form_params_{prefix_key}", border=False):
            st.markdown("**1. Estadía Estándar en CD (en minutos) — Se aplica si no hay dato en CD o si supera las 3 hs (180 min):**")
            cd_c1, cd_c2, cd_c3, cd_c4, cd_c5, cd_c6 = st.columns(6)
            with cd_c1:
                est_501 = st.number_input("CD 501 (1:15 = 75m):", min_value=15, max_value=240, value=75, step=5, key=f"{prefix_key}_std_501")
            with cd_c2:
                est_503 = st.number_input("CD 503 (1:22 = 82m):", min_value=15, max_value=240, value=82, step=1, key=f"{prefix_key}_std_503")
            with cd_c3:
                est_504 = st.number_input("CD 504 (1:41 = 101m):", min_value=15, max_value=240, value=101, step=1, key=f"{prefix_key}_std_504")
            with cd_c4:
                est_508 = st.number_input("CD 508 (1:50 = 110m):", min_value=15, max_value=240, value=110, step=5, key=f"{prefix_key}_std_508")
            with cd_c5:
                est_509 = st.number_input("CD 509 (1:05 = 65m):", min_value=15, max_value=240, value=65, step=5, key=f"{prefix_key}_std_509")
            with cd_c6:
                est_514 = st.number_input("CD 514 (1:51 = 111m):", min_value=15, max_value=240, value=111, step=1, key=f"{prefix_key}_std_514")

            st.markdown("**2. Parámetros Físicos de Limpieza de Viajes y Jornadas:**")
            jc1, jc2, jc3, jc4 = st.columns(4)
            with jc1:
                min_cd_j = st.number_input("Estadía mín. CD Real (min):", min_value=0, max_value=60, value=10, step=5, key=f"{prefix_key}_min_cd")
                max_cd_real_j = st.number_input(
                    "Tope máx. CD Real (min):",
                    min_value=60,
                    max_value=720,
                    value=180,
                    step=30,
                    help="Por defecto 180 min (3 hs). Por encima de este valor se considera guarda en predio.",
                    key=f"{prefix_key}_max_cd",
                )
            with jc2:
                min_dur_v = st.number_input("Duración mín. Viaje (hs):", min_value=0.2, max_value=3.0, value=0.5, step=0.1, key=f"{prefix_key}_min_dv")
                max_dur_v = st.number_input("Duración máx. Viaje (hs):", min_value=8.0, max_value=24.0, value=16.0, step=1.0, key=f"{prefix_key}_max_dv")
            with jc3:
                min_dur_j = st.number_input("Duración mín. Jornada (hs):", min_value=0.5, max_value=4.0, value=1.0, step=0.5, key=f"{prefix_key}_min_dj")
                max_dur_j = st.number_input("Duración máx. Jornada (hs):", min_value=10.0, max_value=24.0, value=18.0, step=1.0, key=f"{prefix_key}_max_dj")
            with jc4:
                max_dist_act_km = st.number_input(
                    "Dist. máx. Activación CD (km):",
                    min_value=0.5,
                    max_value=999.0,
                    value=5.0,
                    step=0.5,
                    help="Al imputar estadía CD, exige que el viaje se haya activado dentro de este radio del CD (default 5,0 km) para no truncar el tramo de ruta. Poné 999 para desactivar el tope.",
                    key=f"{prefix_key}_max_act_km",
                )
                tukey_j = st.checkbox("Bigotes estadísticos Tukey (Q1/Q3 ± 1.5·IQR)", value=True, key=f"{prefix_key}_tukey")
            st.form_submit_button("✅ Aplicar tiempos estándar y parámetros")

    cd_std_items = (
        (501, float(est_501)),
        (503, float(est_503)),
        (504, float(est_504)),
        (508, float(est_508)),
        (509, float(est_509)),
        (514, float(est_514)),
    )
    return usar_cd_ajust, cd_std_items, int(min_cd_j), int(max_cd_real_j), float(max_dist_act_km), float(min_dur_v), float(max_dur_v), float(min_dur_j), float(max_dur_j), bool(tukey_j)


# =============================================================================
# SOLAPA 5: VIAJES (DURACIÓN, COMPOSICIÓN Y EFICIENCIA POR RECORRIDO)
# =============================================================================
with tab5:
    @_ui_fragment
    def _render_tab5_viajes_only_fragment():
        st.subheader("Viajes: Duración, Composición y Eficiencia por Recorrido")
        st.caption(
            "Analiza cada **viaje individual** desde el inicio de carga en CD hasta la salida de la última tienda (`Estadía CD + Tiempo en Viaje + Estadía Tiendas`). "
            "Prioriza **SIAL** para entrada/salida y estadía en CD cuando está disponible y sin solapamiento; si no, usa **UNIGIS**."
        )

        cat_v5_top_sel = st.radio(
            "Filtrar Categoría de Viaje (actualiza todas las tarjetas, gráficos y rankings de esta solapa):",
            options=["Todas", "Cercana", "Lejana"],
            index=0,
            horizontal=True,
            key="s5_cat_top_radio",
        )

        # Reglas fijas automáticas (SIAL prioritario sobre UNIGIS, sin controles ajustables)
        usar_estadia_cd_ajust = False
        _ops_s5_f = sorted(trips_pre_filt["Operacion"].dropna().unique().tolist())
        cd_std_items = tuple((int(op), 90.0) for op in _ops_s5_f)
        min_cd_j = 15
        max_cd_real_j = 480
        max_dist_act_km = 999.0
        min_dur_v = 0.5
        max_dur_v = 20.0
        min_dur_j = 1.0
        max_dur_j = 20.0
        tukey_j = True

        cd_std_map = dict(cd_std_items)
        med_std_fallback = float(np.mean(list(cd_std_map.values())))

        trips_pre_s5_cat = (
            trips_pre_filt[trips_pre_filt["Categoria"].fillna("Sin dato").astype(str) == cat_v5_top_sel].copy()
            if cat_v5_top_sel != "Todas"
            else trips_pre_filt
        )

        (
            trips_eval_s5,
            viajes_ok_s5,
            jornadas_all,
            jornadas_clean_s5,
            jornadas_excl_s5,
            jornadas_real_all,
            jornadas_ajust_all,
        ) = _get_s5_s6_evaluated_datasets(
            trips_pre_s5_cat,
            usar_estadia_cd_ajust,
            cd_std_items,
            min_cd_j,
            max_cd_real_j,
            max_dist_act_km,
            min_dur_v,
            max_dur_v,
            min_dur_j,
            max_dur_j,
        )

        # KPIs enfocados 100% en Viajes
        tot_v_s5 = int(len(trips_eval_s5))
        ok_v_real = int(trips_eval_s5["Viaje_OK_Real"].sum())
        ok_v_ajust = int(trips_eval_s5["Viaje_OK_Ajust"].sum())
        pct_v_real = (ok_v_real / tot_v_s5 * 100) if tot_v_s5 > 0 else 0.0
        pct_v_ajust = (ok_v_ajust / tot_v_s5 * 100) if tot_v_s5 > 0 else 0.0
        gain_v = ok_v_ajust - ok_v_real

        ok_v_act = int(len(viajes_ok_s5))
        modo_lbl_v = "Estimado" if usar_estadia_cd_ajust else "Real"

        v_cerc = viajes_ok_s5[viajes_ok_s5["Categoria"] == "Cercana"] if ok_v_act > 0 else pd.DataFrame()
        v_lej = viajes_ok_s5[viajes_ok_s5["Categoria"] == "Lejana"] if ok_v_act > 0 else pd.DataFrame()
        med_dur_v_tot = float(viajes_ok_s5["Duracion_Viaje_hs"].median()) if ok_v_act > 0 else 0.0
        med_dur_v_cerc = float(v_cerc["Duracion_Viaje_hs"].median()) if len(v_cerc) > 0 else 0.0
        med_dur_v_lej = float(v_lej["Duracion_Viaje_hs"].median()) if len(v_lej) > 0 else 0.0

        med_cd_v_min = float(viajes_ok_s5["Estadia_CD_Activa_min"].median()) if ok_v_act > 0 else 0.0
        med_ru_v_min = float(viajes_ok_s5["Tiempo_Ruta_hs"].median() * 60.0) if ok_v_act > 0 else 0.0
        med_ti_v_min = float(viajes_ok_s5["Suma_Estadia_Tiendas_min"].median()) if ok_v_act > 0 else 0.0

        kv1, kv2, kv3, kv4 = st.columns(4)
        with kv1:
            st.markdown(
                _kpi_card_html(
                    "Viajes OK (Real vs. Ajustado)",
                    f"{_fmt_int(ok_v_real)} ({_fmt_pct(pct_v_real)})",
                    f"Con CD Ajustable: {_fmt_int(ok_v_ajust)} ({_fmt_pct(pct_v_ajust)}) [+{_fmt_int(gain_v)}]",
                    "#16a34a",
                    f"Total viajes TMS evaluados: <b>{_fmt_int(tot_v_s5)}</b>",
                ),
                unsafe_allow_html=True,
            )
        with kv2:
            st.markdown(
                _kpi_card_html(
                    f"Mediana Duración Viaje ({modo_lbl_v})",
                    f"{med_dur_v_tot:.1f} hs",
                    f"Cercana: {med_dur_v_cerc:.1f} hs  |  Lejana: {med_dur_v_lej:.1f} hs",
                    "#1d4ed8",
                    f"Muestra activa: <b>{_fmt_int(ok_v_act)}</b> viajes OK",
                ),
                unsafe_allow_html=True,
            )
        with kv3:
            st.markdown(
                _kpi_card_html(
                    f"Composición Mediana ({modo_lbl_v})",
                    f"{med_cd_v_min:.0f}m + {med_ru_v_min:.0f}m + {med_ti_v_min:.0f}m",
                    "Estadía CD + Conducción + Tiendas",
                    "#d97706",
                    f"Mediana KMS/viaje: <b>{float(viajes_ok_s5['KMS_Total'].median()) if ok_v_act > 0 else 0:.0f} km</b>",
                ),
                unsafe_allow_html=True,
            )
        with kv4:
            _n_cerc_v = int(len(v_cerc))
            _n_lej_v = int(len(v_lej))
            _pct_cerc_v = (_n_cerc_v / ok_v_act * 100) if ok_v_act > 0 else 0.0
            st.markdown(
                _kpi_card_html(
                    f"Mix Categoría Viajes ({modo_lbl_v})",
                    f"{_fmt_pct(_pct_cerc_v)} Cercana",
                    f"Cercana: {_fmt_int(_n_cerc_v)}  |  Lejana: {_fmt_int(_n_lej_v)}",
                    "#0f172a",
                    f"Promedio tiendas/viaje: <b>{float(viajes_ok_s5['Tiendas_Plan_Viaje'].mean()) if ok_v_act > 0 else 0:.1f}</b>",
                ),
                unsafe_allow_html=True,
            )

        with st.expander("📊 Ver Cobertura por CD y Motivos de Exclusión de Viajes", expanded=False):
            _m_ciego_v5 = (trips_eval_s5["Tiendas_OK_Viaje"] == 0) & (~trips_eval_s5["CD_Origen_OK"])
            _m_tienda_parcial_v5 = (~_m_ciego_v5) & (~trips_eval_s5["Tiendas_y_KMS_OK_Flag"])
            _m_sin_cd_v5 = trips_eval_s5["Tiendas_y_KMS_OK_Flag"] & (~trips_eval_s5["CD_Real_OK_Flag"])
            _m_recup_cd_v5 = _m_sin_cd_v5 & trips_eval_s5["Viaje_OK_Ajust"]
            _m_no_recup_cd_v5 = _m_sin_cd_v5 & (~trips_eval_s5["Viaje_OK_Ajust"])

            _n_ciego = int(_m_ciego_v5.sum())
            _n_t_parc = int(_m_tienda_parcial_v5.sum())
            _n_sin_cd = int(_m_sin_cd_v5.sum())
            _n_recup = int(_m_recup_cd_v5.sum())
            _n_no_recup = int(_m_no_recup_cd_v5.sum())

            st.caption(
                f"**¿Por qué no llegamos al 100% de {_fmt_int(tot_v_s5)} viajes?** "
                f"① **Activación Tarde (sin dato en el CD, pero con estadías OK en tiendas): {_fmt_int(_n_sin_cd)} ({_fmt_pct(_n_sin_cd / tot_v_s5 * 100 if tot_v_s5 else 0)})** "
                f"— de los cuales **{_fmt_int(_n_recup)}** se recuperan al activar el Ajuste CD (y **{_fmt_int(_n_no_recup)}** quedan excluidos porque el viaje se activó ya avanzado en ruta, a >{max_dist_act_km:.0f} km del CD, perdiendo el primer tramo de conducción) · "
                f"② **Falta estadía o anomalía en tienda (casos puntuales del viaje): {_fmt_int(_n_t_parc)} ({_fmt_pct(_n_t_parc / tot_v_s5 * 100 if tot_v_s5 else 0)})** · "
                f"③ **Viajes ciegos (sin datos GPS de nada): {_fmt_int(_n_ciego)} ({_fmt_pct(_n_ciego / tot_v_s5 * 100 if tot_v_s5 else 0)})**."
            )
            cov_rows_v = []
            for op_s5 in sorted(trips_eval_s5["Operacion"].dropna().unique()):
                sub_t5 = trips_eval_s5[trips_eval_s5["Operacion"] == op_s5]
                tv_op = len(sub_t5)
                vr_op = int(sub_t5["Viaje_OK_Real"].sum())
                va_op = int(sub_t5["Viaje_OK_Ajust"].sum())
                recup_op = max(0, va_op - vr_op)
                cov_rows_v.append(
                    {
                        "CD": str(int(op_s5)),
                        "Estadía Std. CD": f"{int(cd_std_map.get(int(op_s5), med_std_fallback))} min",
                        "Viajes Totales": tv_op,
                        "Viajes Solo Reales": f"{vr_op:,} ({(vr_op/tv_op*100 if tv_op else 0):.1f}%)".replace(",", "."),
                        "Viajes con Ajuste CD": f"{va_op:,} ({(va_op/tv_op*100 if tv_op else 0):.1f}%) [+{recup_op:,}]".replace(",", "."),
                    }
                )
            if cov_rows_v:
                st.dataframe(pd.DataFrame(cov_rows_v), use_container_width=True, hide_index=True)

        st.divider()

        # BLOQUE 1: DURACION Y COMPOSICION DE VIAJES
        st.markdown("### 1. Duración, Composición y Evolución Temporal de Viajes")

        ops_s5_v_disp = sorted(viajes_ok_s5["Operacion"].dropna().astype(int).unique().tolist()) if not viajes_ok_s5.empty else []
        cds_s5_v_sel = st.multiselect(
            "Comparar almacenes (CDs) en este gráfico (por defecto todos los filtrados):",
            options=ops_s5_v_disp,
            default=ops_s5_v_disp,
            format_func=lambda x: f"CD {x}",
            placeholder="Seleccioná al menos un CD",
            key="s5_v_cds_sel",
        )

        cat_v5_sel = cat_v5_top_sel

        v_dim_map = {
            "Tipo de Viaje (1 / 2 / 3 / Rutas +3 tiendas)": "Tipo_Viaje",
            "Rotación del Interno en el Día": "Rotacion_Vuelta",
            "Evolución por Mes": "Evol_Mes",
            "Evolución por Semana": "Evol_Semana",
            "Evolución por Fecha (Día)": "Evol_Dia",
            "Tipo de Vehículo (Nómina)": "Tipo_Vehiculo",
            "Operación (CD)": "Operacion",
            "Categoría (Cercana vs. Lejana)": "Categoria",
        }
        v_sub_map = {
            "Sin sub-corte": None,
            "Categoría (Cercana vs. Lejana)": "Categoria",
            "Rotación del Interno en el Día": "Rotacion_Vuelta",
            "Tipo de Viaje": "Tipo_Viaje",
            "Tipo de Vehículo (Nómina)": "Tipo_Vehiculo",
            "Operación (CD)": "Operacion",
        }

        vc_1, vc_2, vc_3 = st.columns([1.25, 1.05, 0.7])
        with vc_1:
            v_dim_lbl = st.selectbox("Agrupar viajes por (segmento o período):", list(v_dim_map.keys()), index=6, key="s5_v_dim")
        with vc_2:
            v_sub_lbl = st.selectbox(
                "Sub-dividir cajas por color:",
                list(v_sub_map.keys()),
                index=0,
                key="s5_v_sub",
            )
        with vc_3:
            st.write("")
            excl_out_s5v = st.checkbox("Excluir atípicos", value=True, key="s5_v_excl_out")

        v_dim_col = v_dim_map[v_dim_lbl]
        v_sub_col = v_sub_map[v_sub_lbl]
        if v_sub_col == v_dim_col or (cat_v5_sel != "Todas" and v_sub_col == "Categoria"):
            v_sub_col = None

        df_v_res = pd.DataFrame()
        if not viajes_ok_s5.empty and cds_s5_v_sel:
            df_vp_s5 = viajes_ok_s5[viajes_ok_s5["Operacion"].isin(cds_s5_v_sel)].copy()
            df_vt_s5 = trips_eval_s5[trips_eval_s5["Operacion"].isin(cds_s5_v_sel)].copy()
            if cat_v5_sel != "Todas":
                df_vp_s5 = df_vp_s5[df_vp_s5["Categoria"] == cat_v5_sel].copy()
                df_vt_s5 = df_vt_s5[df_vt_s5["Categoria"] == cat_v5_sel].copy()

            if v_dim_col == "Evol_Dia":
                sems_v5_disp = (
                    df_vp_s5[["Semana_Sort", "Semana_Label"]]
                    .drop_duplicates()
                    .sort_values("Semana_Sort")["Semana_Label"]
                    .tolist()
                )
                def_sems_v5 = sems_v5_disp[-2:] if len(sems_v5_disp) >= 2 else sems_v5_disp
                sems_v5_sel = st.multiselect(
                    "Drill-down — Seleccioná semana(s) para abrir viajes por día (por defecto últimas 2):",
                    options=sems_v5_disp,
                    default=def_sems_v5,
                    placeholder="Todas las semanas",
                    key="s5_v_sems_dia",
                )
                if sems_v5_sel:
                    df_vp_s5 = df_vp_s5[df_vp_s5["Semana_Label"].isin(sems_v5_sel)].copy()
                    df_vt_s5 = df_vt_s5[df_vt_s5["Semana_Label"].isin(sems_v5_sel)].copy()

            def _prep_v_dim(d_in: pd.DataFrame, col_m: str) -> pd.DataFrame:
                d = d_in.copy()
                if col_m == "Evol_Mes":
                    d["_p_sort"] = d["Fecha_Reparto"].dt.to_period("M").dt.start_time
                    d[col_m] = d["_p_sort"].dt.strftime("%Y-%m")
                elif col_m == "Evol_Semana":
                    d[col_m] = d["Semana_Label"]
                elif col_m == "Evol_Dia":
                    d["_p_sort"] = d["Fecha_Reparto"].dt.floor("D")
                    d[col_m] = d["_p_sort"].dt.dayofweek.map(dias_es) + " " + d["_p_sort"].dt.strftime("%d/%m")
                elif col_m == "Operacion":
                    d[col_m] = "CD " + d[col_m].astype(str)
                else:
                    d[col_m] = d[col_m].fillna("Sin dato").astype(str)
                return d

            df_vp_s5 = _prep_v_dim(df_vp_s5, v_dim_col)
            df_vt_s5 = _prep_v_dim(df_vt_s5, v_dim_col)
            if v_sub_col is not None:
                df_vp_s5 = _prep_v_dim(df_vp_s5, v_sub_col)
                df_vt_s5 = _prep_v_dim(df_vt_s5, v_sub_col)

            fixed_ord_v5 = (
                ("1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas")
                if v_dim_col == "Tipo_Viaje"
                else (("Rotación 1", "Rotación 2+") if v_dim_col == "Rotacion_Vuelta" else None)
            )
            fixed_sub_v5 = ("Rotación 1", "Rotación 2+") if v_sub_col == "Rotacion_Vuelta" else None
            nice_v_dim = {
                "Evol_Mes": "Mes",
                "Evol_Semana": "Semana",
                "Evol_Dia": "Fecha",
                "Tipo_Viaje": "Tipo de Viaje",
                "Rotacion_Vuelta": "Rotación",
                "Tipo_Vehiculo": "Tipo de Vehículo",
                "Operacion": "Operación",
                "Categoria": "Categoría",
            }.get(v_dim_col, v_dim_col)

            fig_vbox_s5, df_v_res = _build_grouped_boxplot_cached(
                df_vp_s5,
                df_vt_s5,
                val_col="Duracion_Viaje_hs",
                dim_col=v_dim_col,
                sub_col=v_sub_col,
                unit_suffix="hs",
                y_title="Duración del Viaje (horas)",
                use_tukey=bool(tukey_j),
                y_range=(0, float(max_dur_v) + 1.0),
                y_dtick=2,
                fixed_dim_order=fixed_ord_v5,
                fixed_sub_order=fixed_sub_v5,
                compute_summary_table=True,
                nice_dim_name=nice_v_dim,
                summary_mode="viajes",
                exclude_outliers=bool(excl_out_s5v),
            )
            st.plotly_chart(fig_vbox_s5, use_container_width=True)

            box_x_order_v5 = (
                df_v_res[nice_v_dim].drop_duplicates().tolist()
                if (not df_v_res.empty and nice_v_dim in df_v_res.columns)
                else []
            )

            with st.expander("🧩 Composición del Viaje: Horas y % por Etapa (Estadía CD + Tiempo en Viaje + Estadía Tiendas)", expanded=True):
                st.caption(
                    "Sincronizado con los filtros y la agrupación del diagrama de cajas superior. "
                    "Cada segmento muestra las **horas medianas de esa etapa** y el **% de participación** sobre el tiempo del viaje."
                )
                grp_cols_cv = [v_dim_col] if v_sub_col is None else [v_dim_col, v_sub_col]
                tot_cv_map = df_vt_s5.groupby(grp_cols_cv).size().to_dict()

                cv_rows = []
                for keys_cv, gv in df_vp_s5.groupby(grp_cols_cv):
                    if not isinstance(keys_cv, tuple):
                        keys_cv = (keys_cv,)
                    lk_cv = keys_cv[0] if len(keys_cv) == 1 else keys_cv
                    n_tot_cv = int(tot_cv_map.get(lk_cv, len(gv)))
                    n_ok_cv = int(len(gv))
                    pct_rep_cv = round((n_ok_cv / n_tot_cv * 100), 1) if n_tot_cv > 0 else 100.0

                    m_cd = float(gv["Tiempo_CD_hs"].median())
                    m_ru = float(gv["Tiempo_Ruta_hs"].median())
                    m_ti = float(gv["Tiempo_Tiendas_hs"].median())
                    s_tot = m_cd + m_ru + m_ti
                    p_cd = round(m_cd / s_tot * 100, 1) if s_tot > 0 else 0.0
                    p_ru = round(m_ru / s_tot * 100, 1) if s_tot > 0 else 0.0
                    p_ti = round(100.0 - p_cd - p_ru, 1) if s_tot > 0 else 0.0

                    x_bar_lbl = str(keys_cv[0]) if v_sub_col is None else f"{keys_cv[0]} · {keys_cv[1]}"
                    row_cv = {nice_v_dim: keys_cv[0]}
                    if v_sub_col is not None:
                        row_cv["Sub-corte"] = keys_cv[1]
                    row_cv.update(
                        {
                            "_x_bar": x_bar_lbl,
                            "_ord_main": box_x_order_v5.index(keys_cv[0]) if keys_cv[0] in box_x_order_v5 else 999,
                            "_ord_sub": str(keys_cv[1]) if v_sub_col is not None else "",
                            "Viajes Totales": n_tot_cv,
                            "Viajes OK": n_ok_cv,
                            "% Represent.": pct_rep_cv,
                            "Estadía CD (hs)": round(m_cd, 2),
                            "% Tiempo CD": p_cd,
                            "Tiempo en Viaje (hs)": round(m_ru, 2),
                            "% Tiempo Viaje": p_ru,
                            "Estadía Tiendas (hs)": round(m_ti, 2),
                            "% Tiempo Tiendas": p_ti,
                            "Suma Fases (hs)": round(s_tot, 2),
                            "Mediana Viaje Total (hs)": round(float(gv["Duracion_Viaje_hs"].median()), 2),
                        }
                    )
                    cv_rows.append(row_cv)

                df_cv_res = pd.DataFrame(cv_rows)
                if not df_cv_res.empty:
                    df_cv_res = df_cv_res.sort_values(["_ord_main", "_ord_sub"]).reset_index(drop=True)

                    fig_cv = go.Figure()
                    fig_cv.add_trace(
                        go.Bar(
                            x=df_cv_res["_x_bar"],
                            y=df_cv_res["Estadía CD (hs)"],
                            name="1. Estadía en CD (base)",
                            marker_color="#64748b",
                            text=[f"{h:.1f}h ({p:.0f}%)" for h, p in zip(df_cv_res["Estadía CD (hs)"], df_cv_res["% Tiempo CD"])],
                            textposition="inside",
                        )
                    )
                    fig_cv.add_trace(
                        go.Bar(
                            x=df_cv_res["_x_bar"],
                            y=df_cv_res["Tiempo en Viaje (hs)"],
                            name="2. Tiempo en Viaje (medio)",
                            marker_color="#1d4ed8",
                            text=[f"{h:.1f}h ({p:.0f}%)" for h, p in zip(df_cv_res["Tiempo en Viaje (hs)"], df_cv_res["% Tiempo Viaje"])],
                            textposition="inside",
                        )
                    )
                    fig_cv.add_trace(
                        go.Bar(
                            x=df_cv_res["_x_bar"],
                            y=df_cv_res["Estadía Tiendas (hs)"],
                            name="3. Estadía en Tiendas (tope)",
                            marker_color="#d97706",
                            text=[f"{h:.1f}h ({p:.0f}%)" for h, p in zip(df_cv_res["Estadía Tiendas (hs)"], df_cv_res["% Tiempo Tiendas"])],
                            textposition="inside",
                        )
                    )
                    fig_cv.add_trace(
                        go.Scatter(
                            x=df_cv_res["_x_bar"],
                            y=df_cv_res["Suma Fases (hs)"],
                            mode="text",
                            text=[f"<b>{tot_h:.2f}h</b>" for tot_h in df_cv_res["Suma Fases (hs)"]],
                            textposition="top center",
                            textfont=dict(size=11.5, color="#0f172a"),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    max_bar_v = float(df_cv_res["Suma Fases (hs)"].max()) if not df_cv_res.empty else 8.0
                    fig_cv.update_layout(
                        barmode="stack",
                        height=360,
                        margin=dict(l=20, r=20, t=36, b=20),
                        yaxis=dict(title="Horas (Mediana por Etapa)", range=[0, max_bar_v * 1.16]),
                        xaxis=dict(tickangle=-30 if len(df_cv_res) > 8 else 0),
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1,
                            traceorder="normal",
                        ),
                    )
                    st.plotly_chart(fig_cv, use_container_width=True)

                    cols_cv_show = [c for c in df_cv_res.columns if not c.startswith("_")]
                    st.dataframe(
                        df_cv_res[cols_cv_show],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "% Represent.": st.column_config.NumberColumn("% Represent.", format="%.1f%%"),
                            "% Tiempo CD": st.column_config.NumberColumn("% Tiempo CD", format="%.1f%%"),
                            "% Tiempo Viaje": st.column_config.NumberColumn("% Tiempo Viaje", format="%.1f%%"),
                            "% Tiempo Tiendas": st.column_config.NumberColumn("% Tiempo Tiendas", format="%.1f%%"),
                        },
                    )

        st.divider()

        # BLOQUE 2: RANKING DE INTERNOS POR VIAJE Y EVOLUCION CRONOLOGICA
        modo_str_v = "Base Estimada con CD Ajustable" if usar_estadia_cd_ajust else "Base Solo Datos Reales"
        st.markdown(f"### 2. Ranking de Internos por Viaje y Evolución Puntual ({modo_str_v})")
        st.caption(
            "Compara cada unidad contra la **mediana exacta de su segmento** (`Tipo Camión × Categoría × Tipo de Viaje`) "
            "para detectar internos con demoras recurrentes en carga, conducción o descarga."
        )

        if viajes_ok_s5.empty:
            st.info("No hay viajes OK en el modo activo para construir el ranking de internos.")
        else:
            v_ok_rk = viajes_ok_s5.copy()
            v_ok_rk["_tv"] = v_ok_rk["Tipo_Vehiculo"].fillna("Sin dato").astype(str)
            v_ok_rk["_cat"] = v_ok_rk["Categoria"].fillna("Sin dato").astype(str)
            v_ok_rk["_tpv"] = v_ok_rk["Tipo_Viaje"].fillna("Sin dato").astype(str)

            seg_v_ref = (
                v_ok_rk.groupby(["_tv", "_cat", "_tpv"], as_index=False)
                .agg(
                    Med_Seg_hs=("Duracion_Viaje_hs", "median"),
                    N_Seg=("Duracion_Viaje_hs", "count"),
                )
            )

            cds_v_opts = ["Todos"] + sorted(v_ok_rk["Operacion"].dropna().astype(int).astype(str).unique().tolist())
            tv_v_opts = ["Todos"] + sorted(v_ok_rk["_tv"].unique().tolist())
            tpv_v_opts = ["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"]

            f1, f2, f3, f4, f5, f6 = st.columns([0.85, 0.75, 0.85, 1.15, 0.95, 1.15])
            with f1:
                cd_v_sel = st.selectbox("CD:", options=cds_v_opts, index=0, key="s5_rkv_cd")
            with f2:
                top_n_v = st.selectbox("Top:", options=[10, 15, 20, 30], index=1, key="s5_rkv_top")
            with f3:
                min_v_int = st.number_input("Mín. viajes:", min_value=1, max_value=200, value=5, step=1, key="s5_rkv_min")
            with f4:
                tv_v_sel = st.selectbox("Tipo Camión:", options=tv_v_opts, index=0, key="s5_rkv_tv")
            with f5:
                cat_v_rk = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, key="s5_rkv_cat")
            with f6:
                tpv_v_rk = st.selectbox("Tipo de Viaje:", options=tpv_v_opts, index=0, key="s5_rkv_tpv")

            ord_v_rk = st.radio(
                "Ordenar ranking de viajes por:",
                options=["Demora Extra vs. Segmento (+hs)", "Duración Mediana Absoluta (hs)"],
                index=0,
                horizontal=True,
                key="s5_rkv_ord",
            )

            v_tot_sub = trips_eval_s5.copy()
            v_sub = v_ok_rk.merge(seg_v_ref, on=["_tv", "_cat", "_tpv"], how="left")
            if cd_v_sel != "Todos":
                v_tot_sub = v_tot_sub[v_tot_sub["Operacion"].astype(int).astype(str) == str(cd_v_sel)]
                v_sub = v_sub[v_sub["Operacion"].astype(int).astype(str) == str(cd_v_sel)]
            if tv_v_sel != "Todos":
                v_tot_sub = v_tot_sub[v_tot_sub["Tipo_Vehiculo"].fillna("Sin dato").astype(str) == tv_v_sel]
                v_sub = v_sub[v_sub["_tv"] == tv_v_sel]
            if cat_v_rk != "Todas":
                v_tot_sub = v_tot_sub[v_tot_sub["Categoria"].fillna("Sin dato").astype(str) == cat_v_rk]
                v_sub = v_sub[v_sub["_cat"] == cat_v_rk]
            if tpv_v_rk != "Todos":
                v_tot_sub = v_tot_sub[v_tot_sub["Tipo_Viaje"].fillna("Sin dato").astype(str) == tpv_v_rk]
                v_sub = v_sub[v_sub["_tpv"] == tpv_v_rk]

            tot_v_cnt = (
                v_tot_sub.groupby(["Operacion", "Interno_Clean"], as_index=False)
                .size()
                .rename(columns={"size": "Viajes_Totales"})
            )

            if not v_sub.empty:
                v_sub["_diff_v"] = v_sub["Duracion_Viaje_hs"] - v_sub["Med_Seg_hs"]
                v_sub["_seg_lbl"] = v_sub["_tpv"].str.split(" ").str[0] + " · " + v_sub["_cat"]
                agg_vi = (
                    v_sub.groupby(["Operacion", "Interno_Clean"], as_index=False)
                    .agg(
                        Dominio=("Dominio", lambda s: " / ".join(sorted(s.dropna().astype(str).unique()))),
                        Tipo_Camion=("_tv", lambda s: s.value_counts().index[0]),
                        Seg_Ppal=("_seg_lbl", lambda s: s.value_counts().index[0]),
                        Viajes_OK=("Duracion_Viaje_hs", "count"),
                        Med_Viaje_hs=("Duracion_Viaje_hs", "median"),
                        Med_Ref_hs=("Med_Seg_hs", "median"),
                        Demora_Extra_hs=("_diff_v", "median"),
                        Med_CD_hs=("Tiempo_CD_hs", "median"),
                        Med_Ruta_hs=("Tiempo_Ruta_hs", "median"),
                        Med_Tiendas_hs=("Tiempo_Tiendas_hs", "median"),
                        Med_KMS=("KMS_Total", "median"),
                    )
                    .merge(tot_v_cnt, on=["Operacion", "Interno_Clean"], how="left")
                )
                agg_vi = agg_vi[agg_vi["Viajes_OK"] >= int(min_v_int)].copy()

                if not agg_vi.empty:
                    agg_vi["CD"] = agg_vi["Operacion"].astype(int).astype(str)
                    agg_vi["Demora_Extra_hs"] = agg_vi["Demora_Extra_hs"].round(2)
                    agg_vi["Med_Viaje_hs"] = agg_vi["Med_Viaje_hs"].round(2)
                    agg_vi["Med_Ref_hs"] = agg_vi["Med_Ref_hs"].round(2)
                    agg_vi["Int_Label"] = (
                        "Int. "
                        + agg_vi["Interno_Clean"]
                        + " ("
                        + agg_vi["Dominio"]
                        + " | CD "
                        + agg_vi["CD"]
                        + " · "
                        + agg_vi["Tipo_Camion"]
                        + ")"
                    )
                    m_col_v = "Demora_Extra_hs" if ord_v_rk == "Demora Extra vs. Segmento (+hs)" else "Med_Viaje_hs"
                    m_lbl_v = "Demora Extra vs. Segmento (hs)" if m_col_v == "Demora_Extra_hs" else "Mediana Duración Viaje (hs)"
                    agg_vi = agg_vi.sort_values(m_col_v, ascending=False).reset_index(drop=True)

                    cv_hi, cv_lo = st.columns(2)
                    with cv_hi:
                        src_v_hi = agg_vi[agg_vi["Demora_Extra_hs"] > 0] if m_col_v == "Demora_Extra_hs" else agg_vi
                        top_v_hi = src_v_hi.head(int(top_n_v)).iloc[::-1].copy()
                        col_vhi = ["#dc2626" if v > 0 else "#16a34a" for v in top_v_hi["Demora_Extra_hs"]]
                        fig_vhi = go.Figure(
                            data=go.Bar(
                                x=top_v_hi[m_col_v],
                                y=top_v_hi["Int_Label"],
                                orientation="h",
                                marker_color=col_vhi,
                                text=[f"{v:+.2f}h" if m_col_v == "Demora_Extra_hs" else f"{v:.2f}h" for v in top_v_hi[m_col_v]],
                                textposition="outside",
                                customdata=np.dstack(
                                    (
                                        top_v_hi["Med_Viaje_hs"],
                                        top_v_hi["Med_Ref_hs"],
                                        top_v_hi["Demora_Extra_hs"],
                                        top_v_hi["Seg_Ppal"],
                                        top_v_hi["Viajes_OK"],
                                        top_v_hi["Viajes_Totales"],
                                        top_v_hi["Med_CD_hs"],
                                        top_v_hi["Med_Ruta_hs"],
                                        top_v_hi["Med_Tiendas_hs"],
                                        top_v_hi["Med_KMS"],
                                    )
                                )[0],
                                hovertemplate=(
                                    "<b>%{y}</b><br>"
                                    "Segmento Ppal: <b>%{customdata[3]}</b><br>"
                                    "Mediana Viaje: <b>%{customdata[0]:.2f} hs</b> | Ref. Segmento: <b>%{customdata[1]:.2f} hs</b> (%{customdata[2]:+.2f} hs)<br>"
                                    "Desglose Mediano: CD %{customdata[6]:.2f}h + Viaje %{customdata[7]:.2f}h + Tiendas %{customdata[8]:.2f}h | KMS: %{customdata[9]:.0f}<br>"
                                    "Muestra: <b>%{customdata[4]:.0f} viajes OK</b> de %{customdata[5]:.0f} totales<extra></extra>"
                                ),
                            )
                        )
                        max_vh = float(top_v_hi[m_col_v].max()) if not top_v_hi.empty else 5.0
                        fig_vhi.update_layout(
                            title=f"🔴 Top {len(top_v_hi)} Mayor Demora — {m_lbl_v}",
                            height=max(340, len(top_v_hi) * 26 + 90),
                            margin=dict(l=10, r=55, t=40, b=20),
                            xaxis_title=m_lbl_v,
                            yaxis_title="",
                            xaxis=dict(range=[min(0.0, float(top_v_hi[m_col_v].min())), max(0.5, max_vh * 1.25)]),
                        )
                        st.plotly_chart(fig_vhi, use_container_width=True)

                    with cv_lo:
                        src_v_lo = agg_vi[agg_vi["Demora_Extra_hs"] < 0] if m_col_v == "Demora_Extra_hs" else agg_vi
                        top_v_lo = src_v_lo.tail(int(top_n_v)).copy().sort_values(m_col_v, ascending=False)
                        col_vlo = ["#16a34a" if v <= 0 else ("#3b82f6" if v <= 0.5 else "#f59e0b") for v in top_v_lo["Demora_Extra_hs"]]
                        fig_vlo = go.Figure(
                            data=go.Bar(
                                x=top_v_lo[m_col_v],
                                y=top_v_lo["Int_Label"],
                                orientation="h",
                                marker_color=col_vlo,
                                text=[f"{v:+.2f}h" if m_col_v == "Demora_Extra_hs" else f"{v:.2f}h" for v in top_v_lo[m_col_v]],
                                textposition="outside",
                                customdata=np.dstack(
                                    (
                                        top_v_lo["Med_Viaje_hs"],
                                        top_v_lo["Med_Ref_hs"],
                                        top_v_lo["Demora_Extra_hs"],
                                        top_v_lo["Seg_Ppal"],
                                        top_v_lo["Viajes_OK"],
                                        top_v_lo["Viajes_Totales"],
                                        top_v_lo["Med_CD_hs"],
                                        top_v_lo["Med_Ruta_hs"],
                                        top_v_lo["Med_Tiendas_hs"],
                                        top_v_lo["Med_KMS"],
                                    )
                                )[0],
                                hovertemplate=(
                                    "<b>%{y}</b><br>"
                                    "Segmento Ppal: <b>%{customdata[3]}</b><br>"
                                    "Mediana Viaje: <b>%{customdata[0]:.2f} hs</b> | Ref. Segmento: <b>%{customdata[1]:.2f} hs</b> (%{customdata[2]:+.2f} hs)<br>"
                                    "Desglose Mediano: CD %{customdata[6]:.2f}h + Viaje %{customdata[7]:.2f}h + Tiendas %{customdata[8]:.2f}h | KMS: %{customdata[9]:.0f}<br>"
                                    "Muestra: <b>%{customdata[4]:.0f} viajes OK</b> de %{customdata[5]:.0f} totales<extra></extra>"
                                ),
                            )
                        )
                        min_vl = float(top_v_lo[m_col_v].min()) if not top_v_lo.empty else -2.0
                        max_vl = float(top_v_lo[m_col_v].max()) if not top_v_lo.empty else 2.0
                        fig_vlo.update_layout(
                            title=f"🟢 Top {len(top_v_lo)} Más Ágiles — {m_lbl_v}",
                            height=max(340, len(top_v_lo) * 26 + 90),
                            margin=dict(l=10, r=55, t=40, b=20),
                            xaxis_title=m_lbl_v,
                            yaxis_title="",
                            xaxis=dict(range=[min_vl * 1.45 if min_vl < 0 else 0.0, 0.15 if (m_col_v == 'Demora_Extra_hs' and max_vl <= 0) else max(0.5, max_vl * 1.25)]),
                        )
                        st.plotly_chart(fig_vlo, use_container_width=True)
                else:
                    st.info("Ningún interno alcanza el mínimo de viajes OK con los filtros seleccionados.")

        with st.expander("📈 Ver Evolución Viaje por Viaje de un Interno Puntual (Desglose CD + Viaje + Tiendas)", expanded=True):
            f_v5_c1, f_v5_c2, f_v5_c3 = st.columns([1.2, 0.85, 1.15])
            internos_opts_v5 = sorted(
                trips_eval_s5["Interno_Clean"].dropna().unique().tolist(),
                key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
            )
            with f_v5_c1:
                interno_sel_v5 = st.selectbox(
                    "Interno:",
                    options=internos_opts_v5,
                    index=0 if internos_opts_v5 else None,
                    placeholder="Seleccioná un interno",
                    key="s5_v_interno_sel",
                )
            cds_int_v5 = (
                sorted(
                    trips_eval_s5[trips_eval_s5["Interno_Clean"] == interno_sel_v5]["Operacion"]
                    .dropna()
                    .astype(int)
                    .astype(str)
                    .unique()
                    .tolist()
                )
                if interno_sel_v5
                else []
            )
            with f_v5_c2:
                cd_sel_v5 = st.selectbox("CD:", options=["Todos"] + cds_int_v5, index=0, key="s5_v_cd_sel")
            with f_v5_c3:
                tpv_int_v5 = st.selectbox(
                    "Tipo de Viaje:",
                    options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"],
                    index=0,
                    key="s5_v_int_tpv_sel",
                )

            if interno_sel_v5:
                sub_t_int = trips_eval_s5[trips_eval_s5["Interno_Clean"] == interno_sel_v5].copy()
                if cd_sel_v5 != "Todos":
                    sub_t_int = sub_t_int[sub_t_int["Operacion"].astype(int).astype(str) == str(cd_sel_v5)].copy()
                if tpv_int_v5 != "Todos":
                    sub_t_int = sub_t_int[sub_t_int["Tipo_Viaje"].fillna("Sin dato").astype(str) == tpv_int_v5].copy()

                dom_info = " / ".join(sorted(sub_t_int["Dominio"].dropna().astype(str).unique()))
                tv_info = " / ".join(sorted(sub_t_int["Tipo_Vehiculo"].dropna().astype(str).unique()))
                cd_titulo_int = f"CD {cd_sel_v5}" if cd_sel_v5 != "Todos" else f"CD {', '.join(cds_int_v5)}"
                v_ok_int = sub_t_int[sub_t_int["Viaje_OK_Activo"]].copy()

                st.caption(
                    f"**{cd_titulo_int} · Interno {interno_sel_v5}** ({dom_info} · {tv_info}) — "
                    f"Viajes OK: **{len(v_ok_int)} / {len(sub_t_int)}**"
                )

                if not v_ok_int.empty and not viajes_ok_s5.empty:
                    ref_v_all = (
                        viajes_ok_s5.assign(
                            _tv=viajes_ok_s5["Tipo_Vehiculo"].fillna("Sin dato").astype(str),
                            _cat=viajes_ok_s5["Categoria"].fillna("Sin dato").astype(str),
                            _tpv=viajes_ok_s5["Tipo_Viaje"].fillna("Sin dato").astype(str),
                        )
                        .groupby(["_tv", "_cat", "_tpv"], as_index=False)["Duracion_Viaje_hs"]
                        .median()
                        .rename(columns={"Duracion_Viaje_hs": "Ref_Seg_hs"})
                    )
                    v_ok_int["_tv"] = v_ok_int["Tipo_Vehiculo"].fillna("Sin dato").astype(str)
                    v_ok_int["_cat"] = v_ok_int["Categoria"].fillna("Sin dato").astype(str)
                    v_ok_int["_tpv"] = v_ok_int["Tipo_Viaje"].fillna("Sin dato").astype(str)
                    v_ok_int = v_ok_int.merge(ref_v_all, on=["_tv", "_cat", "_tpv"], how="left")
                    v_ok_int["Desvio_hs"] = (v_ok_int["Duracion_Viaje_hs"] - v_ok_int["Ref_Seg_hs"]).round(2)
                    v_ok_int = v_ok_int.sort_values(["Fecha_Reparto", "Hora_Reparto"]).copy()
                    v_ok_int["Fecha_Lbl"] = (
                        v_ok_int["Fecha_Reparto"].dt.dayofweek.map(dias_es)
                        + " "
                        + v_ok_int["Fecha_Reparto"].dt.strftime("%d/%m")
                        + " ("
                        + v_ok_int["Ref_Clean"].astype(str)
                        + ")"
                    )

                    fig_line_v = go.Figure()
                    fig_line_v.add_trace(
                        go.Bar(
                            x=v_ok_int["Fecha_Lbl"],
                            y=v_ok_int["Tiempo_CD_hs"],
                            name="Estadía CD (hs)",
                            marker_color="#64748b",
                            hovertemplate="<b>%{x}</b><br>Estadía CD: <b>%{y:.2f} hs</b><extra></extra>",
                        )
                    )
                    fig_line_v.add_trace(
                        go.Bar(
                            x=v_ok_int["Fecha_Lbl"],
                            y=v_ok_int["Tiempo_Ruta_hs"],
                            name="Tiempo en Viaje (hs)",
                            marker_color="#1d4ed8",
                            hovertemplate="<b>%{x}</b><br>Tiempo en Viaje: <b>%{y:.2f} hs</b><extra></extra>",
                        )
                    )
                    fig_line_v.add_trace(
                        go.Bar(
                            x=v_ok_int["Fecha_Lbl"],
                            y=v_ok_int["Tiempo_Tiendas_hs"],
                            name="Estadía Tiendas (hs)",
                            marker_color="#d97706",
                            hovertemplate="<b>%{x}</b><br>Estadía Tiendas: <b>%{y:.2f} hs</b><extra></extra>",
                        )
                    )
                    fig_line_v.add_trace(
                        go.Scatter(
                            x=v_ok_int["Fecha_Lbl"],
                            y=v_ok_int["Ref_Seg_hs"],
                            mode="lines+markers",
                            name="Ref. Esperada Segmento (hs)",
                            line=dict(color="#dc2626", width=2.2, dash="dot"),
                            marker=dict(size=7, color="#dc2626"),
                            customdata=np.dstack(
                                (
                                    v_ok_int["Duracion_Viaje_hs"],
                                    v_ok_int["Ref_Seg_hs"],
                                    v_ok_int["Desvio_hs"],
                                    v_ok_int["Tipo_Viaje"],
                                    v_ok_int["Categoria"],
                                    v_ok_int["KMS_Total"],
                                )
                            )[0],
                            hovertemplate=(
                                "<b>%{x}</b><br>"
                                "Segmento: <b>%{customdata[3]} · %{customdata[4]}</b> (%{customdata[5]:.0f} km)<br>"
                                "Duración Total: <b>%{customdata[0]:.2f} hs</b> | Ref. Segmento: <b>%{customdata[1]:.2f} hs</b> (%{customdata[2]:+.2f} hs)"
                                "<extra></extra>"
                            ),
                        )
                    )
                    fig_line_v.update_layout(
                        barmode="stack",
                        title=f"{cd_titulo_int} · Interno {interno_sel_v5} — Desglose Cronológico de Viajes OK vs. Referencia del Segmento",
                        height=380,
                        margin=dict(l=20, r=20, t=42, b=20),
                        yaxis=dict(title="Horas", range=[0, float(max_dur_v) + 1.0], dtick=2),
                        xaxis=dict(tickangle=-35 if len(v_ok_int) > 10 else 0),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, traceorder="normal"),
                        hovermode="closest",
                    )
                    st.plotly_chart(fig_line_v, use_container_width=True)

                    tbl_v_int = v_ok_int[
                        [
                            "Fecha_Reparto",
                            "Ref_Clean",
                            "Tipo_Viaje",
                            "Categoria",
                            "Tiendas_Plan_Viaje",
                            "KMS_Total",
                            "Tiempo_CD_hs",
                            "Tiempo_Ruta_hs",
                            "Tiempo_Tiendas_hs",
                            "Duracion_Viaje_hs",
                            "Ref_Seg_hs",
                            "Desvio_hs",
                        ]
                    ].copy()
                    tbl_v_int["Fecha"] = tbl_v_int["Fecha_Reparto"].dt.strftime("%d/%m/%Y")
                    tbl_v_int = tbl_v_int[
                        [
                            "Fecha",
                            "Ref_Clean",
                            "Tipo_Viaje",
                            "Categoria",
                            "Tiendas_Plan_Viaje",
                            "KMS_Total",
                            "Tiempo_CD_hs",
                            "Tiempo_Ruta_hs",
                            "Tiempo_Tiendas_hs",
                            "Duracion_Viaje_hs",
                            "Ref_Seg_hs",
                            "Desvio_hs",
                        ]
                    ].rename(
                        columns={
                            "Ref_Clean": "Viaje",
                            "Tipo_Viaje": "Tipo de Viaje",
                            "Categoria": "Categoría",
                            "Tiendas_Plan_Viaje": "Tiendas",
                            "KMS_Total": "KMS",
                            "Tiempo_CD_hs": "Estadía CD (hs)",
                            "Tiempo_Ruta_hs": "Tiempo en Viaje (hs)",
                            "Tiempo_Tiendas_hs": "Estadía Tiendas (hs)",
                            "Duracion_Viaje_hs": "Total Viaje (hs)",
                            "Ref_Seg_hs": "Ref. Segmento (hs)",
                            "Desvio_hs": "Desvío (+/- hs)",
                        }
                    )
                    st.dataframe(
                        tbl_v_int,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Desvío (+/- hs)": st.column_config.NumberColumn("Desvío (+/- hs)", format="%+.2f hs"),
                        },
                    )
                else:
                    st.info(f"El Interno {interno_sel_v5} no tiene viajes limpios en el modo activo con estos filtros.")

        st.divider()

        if st.button("⚙️ Preparar Excel de Viajes y Jornadas (.xlsx)", key="prep_xl_t5"):
            v_clean_exp = viajes_ok_s5.copy()
            v_clean_exp["Fecha Reparto"] = v_clean_exp["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
            j_clean_exp = jornadas_clean_s5.copy()
            j_clean_exp["Fecha Reparto"] = j_clean_exp["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
            j_excl_exp = jornadas_excl_s5.copy()
            j_excl_exp["Fecha Reparto"] = j_excl_exp["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
            st.session_state["_xl_t5_bytes"] = build_viajes_jornadas_excel(df_v_res, pd.DataFrame(), v_clean_exp, j_clean_exp, j_excl_exp)
        if st.session_state.get("_xl_t5_bytes"):
            st.download_button(
                label="📥 Descargar Base Limpia de Viajes y Jornadas (.xlsx)",
                data=st.session_state["_xl_t5_bytes"],
                file_name="Analisis_Viajes_y_Jornadas.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_xl_t5",
            )

    _render_tab5_viajes_only_fragment()


# =============================================================================
# SOLAPA 6: JORNADAS Y ROTACIÓN (PERFIL SEMANAL x CD, BOXPLOT+COMPOSICIÓN, CAMIÓN MODELO Y TRAZABILIDAD)
# =============================================================================
with tab6:
    @_ui_fragment
    def _render_tab6_jornadas_rotacion_fragment():
        st.subheader("Jornadas y Rotación")
        st.caption(
            "Análisis de **jornadas diarias por interno** (desde entrada al CD del 1er viaje hasta salida de la última tienda del día), "
            "priorizando **SIAL** para el CD cuando está disponible y con respaldo automático en **UNIGIS**."
        )

        # Diccionario interno de localidades por CD (solo para columna Localidad en tabla)
        _CD_LOC_MAP = {
            "501": "Vicente López",
            "503": "Burzaco",
            "504": "Garín",
            "508": "Esteban Echeverría",
            "509": "Paraná",
            "514": "Garín",
        }

        # Limpieza estadística fija (sin parámetros manuales ajustables)
        _MIN_CD_J6, _MAX_CD_J6 = 15, 480
        _MIN_DUR_V6, _MAX_DUR_V6 = 0.5, 24.0
        _MIN_DUR_J6, _MAX_DUR_J6 = 1.0, 24.0
        _CD_STD_FIXED_6 = ((501, 75.0), (503, 82.0), (504, 101.0), (508, 110.0), (509, 65.0), (514, 111.0))

        # Filtros superiores rápidos: Categoría | Operación (CD) | Tipo de Viaje | Tipo de Camión
        t6_f0, t6_f1, t6_f2, t6_f3 = st.columns([0.95, 1.0, 1.2, 1.15])
        with t6_f0:
            cat_j6_top = st.radio("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, horizontal=True, key="s6_cat_top_new")
        with t6_f1:
            _cd_opts_t6 = sorted(trips_pre_filt["Operacion"].dropna().astype(int).astype(str).unique().tolist()) if not trips_pre_filt.empty else []
            cd_j6_ms = st.multiselect(
                "Operación (CD):",
                options=_cd_opts_t6,
                default=[],
                placeholder="Todos los CDs",
                key="s6_cd_top_ms",
            )
        with t6_f2:
            tv_j6_ms = st.multiselect(
                "Tipo de Viaje:",
                options=["1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"],
                default=[],
                placeholder="Todos los tipos",
                key="s6_tv_top_ms",
            )
        with t6_f3:
            _cam_opts_t6 = sorted([str(c) for c in trips_pre_filt["Tipo_Vehiculo"].dropna().unique()]) if not trips_pre_filt.empty else []
            cam_j6_ms = st.multiselect(
                "Tipo de Camión:",
                options=_cam_opts_t6,
                default=[],
                placeholder="Todos los camiones",
                key="s6_cam_top_ms",
            )

        trips_pre_s6 = trips_pre_filt
        if cat_j6_top != "Todas":
            trips_pre_s6 = trips_pre_s6[trips_pre_s6["Categoria"].fillna("Sin dato").astype(str) == cat_j6_top].copy()
        if cd_j6_ms:
            trips_pre_s6 = trips_pre_s6[trips_pre_s6["Operacion"].astype(int).astype(str).isin(set(cd_j6_ms))].copy()
        if tv_j6_ms:
            trips_pre_s6 = trips_pre_s6[trips_pre_s6["Tipo_Viaje"].fillna("Sin dato").astype(str).isin(set(tv_j6_ms))].copy()
        if cam_j6_ms:
            trips_pre_s6 = trips_pre_s6[trips_pre_s6["Tipo_Vehiculo"].fillna("Sin dato").astype(str).isin(set(cam_j6_ms))].copy()

        # Evaluar únicamente datos reales (SIAL prioritario + UNIGIS respaldo)
        trips_eval_s6, viajes_ok_s6, jornadas_all_s6, jornadas_clean_s6, jornadas_excl_s6, _, _ = _get_s5_s6_evaluated_datasets(
            trips_pre_s6,
            usar_cd_ajust=False,
            cd_std_items=_CD_STD_FIXED_6,
            min_cd_j=_MIN_CD_J6,
            max_cd_real_j=_MAX_CD_J6,
            max_dist_act_km=999.0,
            min_dur_v=_MIN_DUR_V6,
            max_dur_v=_MAX_DUR_V6,
            min_dur_j=_MIN_DUR_J6,
            max_dur_j=_MAX_DUR_J6,
        )

        # Calcular Retorno Real entre 1ª y 2ª+ vuelta usando entrada al CD de SIAL (o UNIGIS)
        _ret_s6_df = trips_eval_s6.sort_values(["Operacion", "Fecha_Reparto", "Dominio_Clean", "dt_ini_cd_Activo"]).copy()
        _next_ini_cd_s6 = _ret_s6_df.groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"])["dt_ini_cd_Activo"].shift(-1)
        _next_ref_s6 = _ret_s6_df.groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"])["Ref_Clean"].shift(-1)
        _next_fte_s6 = _ret_s6_df.groupby(["Operacion", "Fecha_Reparto", "Dominio_Clean"])["Fuente_CD_S5"].shift(-1) if "Fuente_CD_S5" in _ret_s6_df.columns else pd.Series("UNIGIS", index=_ret_s6_df.index)
        _has_2v_s6 = _next_ref_s6.notna() & (_ret_s6_df["Ref_Clean"] != _next_ref_s6)
        _t_ret_s6 = np.where(
            _has_2v_s6 & _next_ini_cd_s6.notna() & _ret_s6_df["Fin_Ult_Tienda_Trip"].notna(),
            (_next_ini_cd_s6 - _ret_s6_df["Fin_Ult_Tienda_Trip"]).dt.total_seconds() / 60.0,
            np.nan,
        )
        _ret_s6_df["Ret_Real_2V_min"] = pd.Series(_t_ret_s6, index=_ret_s6_df.index)
        _ret_s6_df["Fuente_Ret_2V"] = np.where(_has_2v_s6, _next_fte_s6, "Sin 2ª vuelta")
        _ret_ok_2v = _ret_s6_df[(_ret_s6_df["Ret_Real_2V_min"] >= 5.0) & (_ret_s6_df["Ret_Real_2V_min"] <= 360.0)].copy()
        _n_ret_2v = int(len(_ret_ok_2v))
        _n_ret_2v_sial = int((_ret_ok_2v["Fuente_Ret_2V"] == "SIAL").sum())
        _n_ret_2v_uni = int((_ret_ok_2v["Fuente_Ret_2V"] == "UNIGIS").sum())
        _med_ret_2v = float(_ret_ok_2v["Ret_Real_2V_min"].median()) if _n_ret_2v > 0 else 0.0

        # KPIs superiores (6 tarjetas incluyendo Retorno Real 2ª Vuelta)
        _tot_j = int(len(jornadas_all_s6))
        _ok_j = int(len(jornadas_clean_s6))
        _pct_ok_j = (_ok_j / _tot_j * 100) if _tot_j > 0 else 0.0
        _med_dur_j = float(jornadas_clean_s6["Duracion_Jornada_hs"].median()) if _ok_j > 0 else 0.0
        _p90_dur_j = float(jornadas_clean_s6["Duracion_Jornada_hs"].quantile(0.9)) if _ok_j > 0 else 0.0
        _r1_cnt = int((jornadas_clean_s6["Viajes_Plan_Dia"] == 1).sum()) if _ok_j > 0 else 0
        _r2_cnt = int((jornadas_clean_s6["Viajes_Plan_Dia"] == 2).sum()) if _ok_j > 0 else 0
        _r3_cnt = int((jornadas_clean_s6["Viajes_Plan_Dia"] >= 3).sum()) if _ok_j > 0 else 0
        _pct_r2p = ((_r2_cnt + _r3_cnt) / _ok_j * 100) if _ok_j > 0 else 0.0
        _n_sial_j = int((trips_eval_s6["Fuente_CD_S5"] == "SIAL").sum()) if "Fuente_CD_S5" in trips_eval_s6.columns else 0
        _pct_sial_j = (_n_sial_j / len(trips_eval_s6) * 100) if len(trips_eval_s6) > 0 else 0.0
        _med_kms_j = float(jornadas_clean_s6["KMS_Dia"].median()) if _ok_j > 0 else 0.0
        _km_r1 = float(jornadas_clean_s6.loc[jornadas_clean_s6["Viajes_Plan_Dia"] == 1, "KMS_Dia"].median()) if _r1_cnt > 0 else 0.0
        _km_r2 = float(jornadas_clean_s6.loc[jornadas_clean_s6["Viajes_Plan_Dia"] == 2, "KMS_Dia"].median()) if _r2_cnt > 0 else 0.0
        _km_r3 = float(jornadas_clean_s6.loc[jornadas_clean_s6["Viajes_Plan_Dia"] >= 3, "KMS_Dia"].median()) if _r3_cnt > 0 else 0.0
        _km_rot_str = f"1V: {_km_r1:.0f} | 2V: {_km_r2:.0f} | 3V: {_km_r3:.0f} km" if _ok_j > 0 else "Suma kms x viaje del día"

        k6_1, k6_2, k6_3, k6_4, k6_5, k6_6 = st.columns(6)
        with k6_1:
            st.markdown(
                _kpi_card_html(
                    "Jornadas Válidas",
                    f"{_fmt_int(_ok_j)}",
                    f"{_pct_ok_j:.1f}% de {_fmt_int(_tot_j)} totales",
                    "#16a34a" if _pct_ok_j >= 70 else "#d97706",
                    f"Excluidas: <b>{_fmt_int(_tot_j - _ok_j)}</b>",
                ),
                unsafe_allow_html=True,
            )
        with k6_2:
            st.markdown(
                _kpi_card_html(
                    "Mediana Jornada",
                    f"{_med_dur_j:.1f} hs",
                    f"P90 crítico: {_p90_dur_j:.1f} hs",
                    "#1d4ed8",
                    "Entrada CD → Salida últ. tda.",
                ),
                unsafe_allow_html=True,
            )
        with k6_3:
            st.markdown(
                _kpi_card_html(
                    "Rotación Diaria",
                    f"{_pct_r2p:.1f}% ≥2V",
                    f"1V: {_fmt_int(_r1_cnt)} | 2V: {_fmt_int(_r2_cnt)} | 3V: {_fmt_int(_r3_cnt)}",
                    "#7c3aed",
                    "Meta Cercanas: Rot. 2 → 3",
                ),
                unsafe_allow_html=True,
            )
        with k6_4:
            st.markdown(
                _kpi_card_html(
                    "Estadías en CD (SIAL)",
                    f"{_pct_sial_j:.1f}%",
                    f"{_fmt_int(_n_sial_j)} viajes con SIAL",
                    "#0f172a",
                    "Viajes con horario real SIAL (resto: UNIGIS)",
                ),
                unsafe_allow_html=True,
            )
        with k6_5:
            st.markdown(
                _kpi_card_html(
                    "Mediana km / Jornada",
                    f"{_med_kms_j:.0f} km",
                    "Recorrido diario x interno",
                    "#d97706",
                    _km_rot_str,
                ),
                unsafe_allow_html=True,
            )
        with k6_6:
            st.markdown(
                _kpi_card_html(
                    "Retorno Real (2ª Vuelta)",
                    f"{_med_ret_2v:.0f} min" if _n_ret_2v > 0 else "S/D",
                    f"{_fmt_int(_n_ret_2v)} tramos medidos",
                    "#0891b2",
                    f"Solo 2ª+ vueltas (sal. últ. tda. → entr. CD)",
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        # =====================================================================
        # BLOQUE 1: INTERNOS POR ROTACIÓN (INCLUYE DÍA POR ALMACÉN Y PERFIL SEMANAL)
        # =====================================================================
        st.markdown("### 1. Cantidad de Internos por Rotación")
        st.caption(
            "Declaración **total de internos citados y su rotación diaria** (`1`, `2` o `3` vueltas), "
            "**sin descartar viajes por falta de GPS o estadía**."
        )
        if not jornadas_all_s6.empty:
            _j_rot_base = jornadas_all_s6.copy()
            if "Vueltas_Label" not in _j_rot_base.columns:
                _j_rot_base["Vueltas_Label"] = np.select(
                    [_j_rot_base["Viajes_Plan_Dia"] == 1, _j_rot_base["Viajes_Plan_Dia"] == 2],
                    ["1 Vuelta", "2 Vueltas"],
                    default="3 Vueltas",
                )
            _cds_j6 = sorted(_j_rot_base["Operacion"].dropna().astype(int).astype(str).unique().tolist())
            _meses_j6 = sorted(_j_rot_base["Mes_Label"].dropna().astype(str).unique().tolist())

            r6_0, r6_cat, r6_1, r6_2, r6_3, r6_4, r6_5 = st.columns([1.02, 0.78, 0.65, 0.70, 0.78, 0.78, 0.72])
            with r6_0:
                _r6_grp = st.selectbox(
                    "Agrupar por:",
                    ["Semana (N° Sem)", "Día (Perfil semanal)", "Día por CD (comparar almacenes)", "Mes", "CD", "Tipo de Viaje", "Tipo de Camión"],
                    index=0,
                    key="s6_r_grp",
                )
            with r6_cat:
                _r6_cat = st.multiselect("Categoría:", options=["Cercana", "Lejana", "Mixta"], default=[], placeholder="Todas", key="s6_r_cat")
            with r6_1:
                _r6_mes = st.multiselect("Mes(es):", options=_meses_j6, default=[], placeholder="Todos", key="s6_r_mes")
            with r6_2:
                _default_cds_cmp = [c for c in ["501", "503", "514"] if c in _cds_j6] if _r6_grp == "Día por CD (comparar almacenes)" else []
                _r6_cd = st.multiselect("CD(s):", options=_cds_j6, default=_default_cds_cmp, placeholder="Todos", key="s6_r_cd")
            with r6_3:
                _r6_tv = st.multiselect("Tipo de Viaje:", options=["1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], default=[], placeholder="Todos", key="s6_r_tv")
            with r6_4:
                _r6_cam = st.multiselect("Tipo de Camión:", options=sorted([str(c) for c in _j_rot_base["Tipo_Vehiculo"].dropna().unique()]), default=[], placeholder="Todos", key="s6_r_cam")
            with r6_5:
                _r6_modo = st.radio("Barras en:", options=["Cantidad", "% del total"], index=0, horizontal=True, key="s6_r_modo")

            _df_r6 = _j_rot_base.copy()
            if _r6_cat:
                _df_r6 = _df_r6[_df_r6["Categoria_Jornada"].astype(str).isin(set(_r6_cat))]
            if _r6_mes:
                _df_r6 = _df_r6[_df_r6["Mes_Label"].astype(str).isin(set(_r6_mes))]
            if _r6_cd:
                _df_r6 = _df_r6[_df_r6["Operacion"].astype(int).astype(str).isin(set(_r6_cd))]
            if _r6_tv:
                _tv_p_map = {"1 tienda": "1T", "2 tiendas": "2T", "3 tiendas": "3T", "Rutas +3 tiendas": "Rutas+3"}
                _mask_tv_r6 = pd.Series(False, index=_df_r6.index)
                for _tvi in _r6_tv:
                    _mask_tv_r6 = _mask_tv_r6 | _df_r6["Detalle_Viajes_Dia"].fillna("").str.contains(_tv_p_map[_tvi], regex=False)
                _df_r6 = _df_r6[_mask_tv_r6]
            if _r6_cam:
                _df_r6 = _df_r6[_df_r6["Tipo_Vehiculo"].astype(str).isin(set(_r6_cam))]

            # Filtro de semanas para vistas diarias
            if _r6_grp in ("Día (Perfil semanal)", "Día por CD (comparar almacenes)") and not _df_r6.empty:
                _sems_r6_disp = _df_r6[["Semana_Sort", "Semana_Label"]].drop_duplicates().sort_values("Semana_Sort")["Semana_Label"].tolist()
                _def_s_r6 = _sems_r6_disp[-1:] if _r6_grp == "Día (Perfil semanal)" else (_sems_r6_disp[-2:] if len(_sems_r6_disp) >= 2 else _sems_r6_disp)
                _r6_sem_sel = st.multiselect("Filtrar Semana(s) (para ver perfil semanal o comparar días):", options=_sems_r6_disp, default=_def_s_r6, key="s6_r_sem_sel")
                if _r6_sem_sel:
                    _df_r6 = _df_r6[_df_r6["Semana_Label"].isin(set(_r6_sem_sel))]

            if not _df_r6.empty:
                _rot_colors = {"1 Vuelta": "#2563eb", "2 Vueltas": "#16a34a", "3 Vueltas": "#f59e0b"}
                _rot_cols_ord = ["1 Vuelta", "2 Vueltas", "3 Vueltas"]

                if _r6_grp == "Día por CD (comparar almacenes)":
                    _df_r6["_sort_k"] = _df_r6["Fecha_Reparto"].dt.floor("D")
                    _df_r6["_gx"] = _df_r6["Fecha_Reparto"].dt.dayofweek.map(dias_es) + " " + _df_r6["Fecha_Reparto"].dt.strftime("%d/%m")
                    _ord_gx = _df_r6[["_sort_k", "_gx"]].drop_duplicates().sort_values("_sort_k")["_gx"].tolist()
                    _cds_cmp_list = sorted(_df_r6["Operacion"].dropna().astype(int).astype(str).unique().tolist())

                    fig_rot = make_subplots(
                        rows=1,
                        cols=len(_cds_cmp_list),
                        subplot_titles=[f"CD {c}" for c in _cds_cmp_list],
                        shared_yaxes=True,
                        horizontal_spacing=0.04,
                    )
                    for _ci, _cd_c in enumerate(_cds_cmp_list, start=1):
                        _sub_c = _df_r6[_df_r6["Operacion"].astype(int).astype(str) == _cd_c]
                        _piv_c = pd.crosstab(_sub_c["_gx"], _sub_c["Vueltas_Label"]).reindex(index=_ord_gx, columns=_rot_cols_ord, fill_value=0)
                        if _r6_modo == "% del total":
                            _piv_c_p = _piv_c.div(_piv_c.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
                        else:
                            _piv_c_p = _piv_c
                        for _rlbl in _rot_cols_ord:
                            _yv = _piv_c_p[_rlbl]
                            _tx = [f"{v:.0f}%" if (_r6_modo == "% del total" and v >= 10) else (f"{int(v)}" if (_r6_modo == "Cantidad" and v > 0) else "") for v in _yv]
                            fig_rot.add_trace(
                                go.Bar(
                                    x=_piv_c_p.index.tolist(),
                                    y=_yv,
                                    name=_rlbl,
                                    legendgroup=_rlbl,
                                    showlegend=(_ci == 1),
                                    marker_color=_rot_colors[_rlbl],
                                    text=_tx,
                                    textposition="inside",
                                ),
                                row=1,
                                col=_ci,
                            )
                        fig_rot.update_xaxes(type="category", tickangle=-35, row=1, col=_ci)
                    fig_rot.update_layout(
                        barmode="stack",
                        title=dict(text=f"Comparativa Diaria por CD — Internos por Rotación ({_r6_modo})", y=0.96, yanchor="top"),
                        height=410,
                        margin=dict(l=15, r=15, t=88, b=35),
                        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0, traceorder="normal"),
                    )
                    if _r6_modo == "% del total":
                        fig_rot.update_yaxes(range=[0, 102])
                    st.plotly_chart(fig_rot, use_container_width=True)
                else:
                    if _r6_grp == "Semana (N° Sem)":
                        _df_r6["_sort_k"] = _df_r6["Fecha_Reparto"].dt.isocalendar().year * 100 + _df_r6["Fecha_Reparto"].dt.isocalendar().week
                        _df_r6["_gx"] = "Sem " + _df_r6["Fecha_Reparto"].dt.isocalendar().week.astype(str).str.zfill(2) + " (" + _df_r6["Semana_Sort"].dt.strftime("%d/%m") + ")"
                    elif _r6_grp == "Día (Perfil semanal)":
                        _df_r6["_sort_k"] = _df_r6["Fecha_Reparto"].dt.floor("D")
                        _df_r6["_gx"] = _df_r6["Fecha_Reparto"].dt.dayofweek.map(dias_es) + " " + _df_r6["Fecha_Reparto"].dt.strftime("%d/%m")
                    elif _r6_grp == "Mes":
                        _df_r6["_sort_k"] = _df_r6["Mes_Label"].astype(str)
                        _df_r6["_gx"] = _df_r6["Mes_Label"].astype(str)
                    else:
                        _df_r6["_sort_k"] = _df_r6["Operacion"].astype(int)
                        _df_r6["_gx"] = "CD " + _df_r6["Operacion"].astype(int).astype(str)

                    _ord_gx = _df_r6[["_sort_k", "_gx"]].drop_duplicates().sort_values("_sort_k")["_gx"].tolist()
                    _piv_rot = pd.crosstab(_df_r6["_gx"], _df_r6["Vueltas_Label"]).reindex(index=_ord_gx, columns=_rot_cols_ord, fill_value=0)
                    if _r6_modo == "% del total":
                        _piv_plot = _piv_rot.div(_piv_rot.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
                    else:
                        _piv_plot = _piv_rot

                    fig_rot = go.Figure()
                    for _rlbl in _rot_cols_ord:
                        _yv = _piv_plot[_rlbl]
                        _tx = [f"{v:.0f}%" if (_r6_modo == "% del total" and v >= 6) else (f"{int(v)}" if (_r6_modo == "Cantidad" and v > 0) else "") for v in _yv]
                        fig_rot.add_trace(go.Bar(x=_piv_plot.index.tolist(), y=_yv, name=_rlbl, marker_color=_rot_colors[_rlbl], text=_tx, textposition="inside"))
                    fig_rot.update_layout(
                        barmode="stack",
                        title=dict(text=f"Internos por Rotación ({_r6_modo})", y=0.96, yanchor="top"),
                        height=380,
                        margin=dict(l=15, r=15, t=78, b=30),
                        xaxis=dict(type="category", tickangle=-25 if len(_ord_gx) > 8 else 0),
                        yaxis=dict(range=[0, 102]) if _r6_modo == "% del total" else None,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                    )
                    st.plotly_chart(fig_rot, use_container_width=True)
        else:
            st.info("No hay jornadas válidas para graficar rotación.")

        st.divider()

        # =====================================================================
        # BLOQUE 2: DISTRIBUCIÓN DE JORNADAS POR RANGOS (CON FILTROS CD, ROTACIÓN, MES/FECHA)
        # =====================================================================
        st.markdown("### 2. Distribución de Jornadas por Rangos de Horas")
        if not jornadas_clean_s6.empty:
            _cds_b2 = sorted(jornadas_clean_s6["Operacion"].dropna().astype(int).astype(str).unique().tolist())
            _meses_b2 = sorted(jornadas_clean_s6["Mes_Label"].dropna().astype(str).unique().tolist())

            jf0, jf_cat, jf_tv, jf1, jf2, jf3 = st.columns([0.95, 0.72, 0.88, 0.72, 0.82, 0.82])
            with jf0:
                _j6_grp = st.selectbox("Agrupar por:", ["Operación (CD)", "Rotación (Vueltas)", "Semana (N° Sem)", "Evolución Diaria", "Evolución Mensual"], index=0, key="s6_j_grp")
            with jf_cat:
                _j6_cat = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, key="s6_j_cat")
            with jf_tv:
                _j6_tv = st.selectbox("Tipo de Viaje:", options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], index=0, key="s6_j_tv")
            with jf1:
                _j6_cd = st.multiselect("CD(s):", options=_cds_b2, default=[], placeholder="Todos", key="s6_j_cd")
            with jf2:
                _j6_rot = st.multiselect("Rotación:", options=["1 Vuelta", "2 Vueltas", "3 Vueltas"], default=[], placeholder="Todas", key="s6_j_rot")
            with jf3:
                _j6_mes = st.multiselect("Mes(es):", options=_meses_b2, default=[], placeholder="Todos", key="s6_j_mes")

            rc1, rc2, rc3, rc4 = st.columns([0.8, 0.8, 0.8, 1.0])
            with rc1:
                _j_c1 = st.number_input("Corte 1 (hs):", min_value=2.0, max_value=14.0, value=6.0, step=0.5, key="s6_c1")
            with rc2:
                _j_c2 = st.number_input("Corte 2 (hs):", min_value=4.0, max_value=16.0, value=9.0, step=0.5, key="s6_c2")
            with rc3:
                _j_c3 = st.number_input("Corte 3 (hs):", min_value=6.0, max_value=18.0, value=12.0, step=0.5, key="s6_c3")
            with rc4:
                _j_modo = st.radio("Barras en:", options=["Cantidad", "% del total"], index=0, horizontal=True, key="s6_j_modo")

            _df_j6 = jornadas_clean_s6.copy()
            if _j6_cat != "Todas":
                _df_j6 = _df_j6[_df_j6["Categoria_Jornada"] == _j6_cat]
            if _j6_tv != "Todos":
                _tv_prefix = {"1 tienda": "1T", "2 tiendas": "2T", "3 tiendas": "3T", "Rutas +3 tiendas": "Rutas+3"}[_j6_tv]
                _df_j6 = _df_j6[_df_j6["Detalle_Viajes_Dia"].fillna("").str.contains(_tv_prefix, regex=False)]
            if _j6_cd:
                _df_j6 = _df_j6[_df_j6["Operacion"].astype(int).astype(str).isin(set(_j6_cd))]
            if _j6_rot:
                _df_j6 = _df_j6[_df_j6["Vueltas_Label"].isin(set(_j6_rot))]
            if _j6_mes:
                _df_j6 = _df_j6[_df_j6["Mes_Label"].astype(str).isin(set(_j6_mes))]

            if _j6_grp == "Evolución Diaria" and not _df_j6.empty:
                _sems_j6_disp = _df_j6[["Semana_Sort", "Semana_Label"]].drop_duplicates().sort_values("Semana_Sort")["Semana_Label"].tolist()
                _j6_sem_sel = st.multiselect("Filtrar Semana(s) en vista diaria (últimas 2 por defecto):", options=_sems_j6_disp, default=_sems_j6_disp[-2:] if len(_sems_j6_disp) >= 2 else _sems_j6_disp, key="s6_j_sem_sel")
                if _j6_sem_sel:
                    _df_j6 = _df_j6[_df_j6["Semana_Label"].isin(set(_j6_sem_sel))]

            if not _df_j6.empty:
                _c1, _c2, _c3 = sorted([float(_j_c1), float(_j_c2), float(_j_c3)])
                _jl1, _jl2, _jl3, _jl4 = f"< {_c1:.1f}h", f"{_c1:.1f}–{_c2:.1f}h", f"{_c2:.1f}–{_c3:.1f}h", f"> {_c3:.1f}h"
                _j_labels = [_jl1, _jl2, _jl3, _jl4]
                _j_colors = {_jl1: "#16a34a", _jl2: "#2563eb", _jl3: "#f59e0b", _jl4: "#dc2626"}

                _df_j6["Rango_J"] = np.select(
                    [_df_j6["Duracion_Jornada_hs"] < _c1, _df_j6["Duracion_Jornada_hs"] < _c2, _df_j6["Duracion_Jornada_hs"] < _c3],
                    [_jl1, _jl2, _jl3],
                    default=_jl4,
                )
                if _j6_grp == "Operación (CD)":
                    _df_j6["_sort_j"] = _df_j6["Operacion"].astype(int)
                    _df_j6["_gj"] = "CD " + _df_j6["Operacion"].astype(int).astype(str)
                elif _j6_grp == "Rotación (Vueltas)":
                    _df_j6["_sort_j"] = _df_j6["Vueltas_Label"].map({"1 Vuelta": 1, "2 Vueltas": 2, "3 Vueltas": 3}).fillna(9)
                    _df_j6["_gj"] = _df_j6["Vueltas_Label"].astype(str)
                elif _j6_grp == "Semana (N° Sem)":
                    _df_j6["_sort_j"] = _df_j6["Fecha_Reparto"].dt.isocalendar().year * 100 + _df_j6["Fecha_Reparto"].dt.isocalendar().week
                    _df_j6["_gj"] = "Sem " + _df_j6["Fecha_Reparto"].dt.isocalendar().week.astype(str).str.zfill(2) + " (" + _df_j6["Semana_Sort"].dt.strftime("%d/%m") + ")"
                elif _j6_grp == "Evolución Diaria":
                    _df_j6["_sort_j"] = _df_j6["Fecha_Reparto"].dt.floor("D")
                    _df_j6["_gj"] = _df_j6["Fecha_Reparto"].dt.dayofweek.map(dias_es) + " " + _df_j6["Fecha_Reparto"].dt.strftime("%d/%m")
                else:
                    _df_j6["_sort_j"] = _df_j6["Mes_Label"].astype(str)
                    _df_j6["_gj"] = _df_j6["Mes_Label"].astype(str)

                _ord_gj = _df_j6[["_sort_j", "_gj"]].drop_duplicates().sort_values("_sort_j")["_gj"].tolist()
                _piv_j = pd.crosstab(_df_j6["_gj"], _df_j6["Rango_J"]).reindex(index=_ord_gj, columns=_j_labels, fill_value=0)
                if _j_modo == "% del total":
                    _piv_jp = _piv_j.div(_piv_j.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
                else:
                    _piv_jp = _piv_j

                jl, jr = st.columns([1.25, 1.0])
                with jl:
                    fig_jr = go.Figure()
                    for _rn in _j_labels:
                        _yv = _piv_jp[_rn]
                        _tx = [f"{v:.0f}%" if (_j_modo == "% del total" and v >= 6) else (f"{int(v)}" if (_j_modo == "Cantidad" and v > 0) else "") for v in _yv]
                        fig_jr.add_trace(go.Bar(x=_piv_jp.index.tolist(), y=_yv, name=_rn, marker_color=_j_colors[_rn], text=_tx, textposition="inside"))
                    fig_jr.update_layout(
                        barmode="stack",
                        title=dict(text=f"Jornadas por Rango ({_j_modo})", y=0.96, yanchor="top"),
                        height=380,
                        margin=dict(l=15, r=15, t=78, b=30),
                        xaxis=dict(type="category", tickangle=-25 if len(_ord_gj) > 8 else 0),
                        yaxis=dict(range=[0, 102]) if _j_modo == "% del total" else None,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                    )
                    st.plotly_chart(fig_jr, use_container_width=True)
                with jr:
                    _med_j_g = _df_j6.groupby("_gj")["Duracion_Jornada_hs"].agg(["median", lambda s: s.quantile(0.9)]).reindex(_ord_gj).reset_index()
                    _med_j_g.columns = ["Grupo", "Mediana", "P90"]
                    fig_jm = go.Figure()
                    fig_jm.add_trace(go.Bar(x=_med_j_g["Grupo"], y=_med_j_g["Mediana"].round(1), name="Mediana (hs)", marker_color="#1d4ed8", text=[f"{v:.1f}h" for v in _med_j_g["Mediana"]], textposition="outside"))
                    fig_jm.add_trace(go.Scatter(x=_med_j_g["Grupo"], y=_med_j_g["P90"].round(1), name="P90 (hs)", mode="markers", marker=dict(symbol="diamond", size=9, color="#dc2626")))
                    fig_jm.update_layout(
                        title=dict(text="Mediana y P90 de Jornada (hs)", y=0.96, yanchor="top"),
                        height=380,
                        margin=dict(l=15, r=15, t=78, b=30),
                        xaxis=dict(type="category", tickangle=-25 if len(_ord_gj) > 8 else 0),
                        yaxis=dict(range=[0, float(_med_j_g["P90"].max()) * 1.22]),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                    )
                    st.plotly_chart(fig_jm, use_container_width=True)

        st.divider()

        # =====================================================================
        # BLOQUE 3: DURACIÓN, COMPOSICIÓN Y DIAGRAMA DE CAJAS DE JORNADAS (DEDICADO)
        # =====================================================================
        st.markdown("### 3. Duración, Composición y Diagrama de Cajas de Jornadas")
        st.caption(
            "**¿Qué suma cada componente en la Composición Mediana de la Jornada?**  \n"
            "• **`Med. CD (hs)`**: suma de las estadías en CD de **todos los viajes del día** (en rotación 2, suma las 2 cargas en CD).  \n"
            "• **`Med. Viaje (hs)`**: tiempo total en ruta sumando **todos los viajes del día** (`CD → Tiendas`, excluye retorno).  \n"
            "• **`Med. Tiendas (hs)`**: suma de las estadías de descarga en **todas las tiendas** del día.  \n"
            "• **`Med. Entre Vueltas (hs)` / `Retorno`**: tiempo transcurrido entre el fin de un viaje y el ingreso al CD del siguiente."
        )
        if not jornadas_clean_s6.empty:
            _cds_b3 = sorted(jornadas_clean_s6["Operacion"].dropna().astype(int).astype(str).unique().tolist())
            bx_c0, bx_c1, bx_c2, bx_c3, bx_c4, bx_c5, bx_c6 = st.columns([0.92, 0.82, 0.68, 0.72, 0.82, 0.82, 0.76])
            with bx_c0:
                _bx_dim_lbl = st.selectbox(
                    "Agrupar por:",
                    ["Operación (CD)", "Rotación (Vueltas)", "Tipo de Vehículo", "Categoría (Cercana vs. Lejana)", "Evolución por Semana", "Evolución por Mes"],
                    index=0,
                    key="s6_bx_dim_sel",
                )
            with bx_c1:
                _bx_sub_lbl = st.selectbox(
                    "Sub-corte:",
                    ["Rotación (Vueltas)", "Categoría (Cercana vs. Lejana)", "Sin sub-corte"],
                    index=2,
                    key="s6_bx_sub_sel",
                )
            with bx_c2:
                _bx_cd = st.multiselect("CD(s):", options=_cds_b3, default=[], placeholder="Todos", key="s6_bx_cd")
            with bx_c3:
                _bx_cat = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana", "Mixta"], index=0, key="s6_bx_cat")
            with bx_c4:
                _bx_tv = st.multiselect("Tipo de Viaje:", options=["1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], default=[], placeholder="Todos", key="s6_bx_tv")
            with bx_c5:
                _bx_cam = st.multiselect("Tipo de Camión:", options=sorted([str(c) for c in jornadas_clean_s6["Tipo_Vehiculo"].dropna().unique()]), default=[], placeholder="Todos", key="s6_bx_cam")
            with bx_c6:
                _bx_rot = st.multiselect("Rotación:", options=["1 Vuelta", "2 Vueltas", "3 Vueltas"], default=["2 Vueltas"], placeholder="Todas", key="s6_bx_rot")

            def _apply_b3_filters(df_in: pd.DataFrame) -> pd.DataFrame:
                d = df_in.copy()
                if "Vueltas_Label" not in d.columns:
                    d["Vueltas_Label"] = np.select(
                        [d["Viajes_Plan_Dia"] == 1, d["Viajes_Plan_Dia"] == 2],
                        ["1 Vuelta", "2 Vueltas"],
                        default="3 Vueltas",
                    )
                if _bx_cd:
                    d = d[d["Operacion"].astype(int).astype(str).isin(set(_bx_cd))]
                if _bx_cat != "Todas":
                    d = d[d["Categoria_Jornada"].astype(str) == _bx_cat]
                if _bx_tv:
                    _tv_p_bx = {"1 tienda": "1T", "2 tiendas": "2T", "3 tiendas": "3T", "Rutas +3 tiendas": "Rutas+3"}
                    _mask_tv_bx = pd.Series(False, index=d.index)
                    for _tvi in _bx_tv:
                        _mask_tv_bx = _mask_tv_bx | d["Detalle_Viajes_Dia"].fillna("").str.contains(_tv_p_bx[_tvi], regex=False)
                    d = d[_mask_tv_bx]
                if _bx_cam:
                    d = d[d["Tipo_Vehiculo"].astype(str).isin(set(_bx_cam))]
                if _bx_rot:
                    d = d[d["Vueltas_Label"].isin(set(_bx_rot))]
                return d

            _df_bx = _apply_b3_filters(jornadas_clean_s6)
            _df_bx_tot = _apply_b3_filters(jornadas_all_s6)

            if not _df_bx.empty:
                _dim_map_bx = {
                    "Operación (CD)": "Operacion",
                    "Rotación (Vueltas)": "Vueltas_Label",
                    "Tipo de Vehículo": "Tipo_Vehiculo",
                    "Categoría (Cercana vs. Lejana)": "Categoria_Jornada",
                    "Evolución por Semana": "Semana_Label",
                    "Evolución por Mes": "Mes_Label",
                }
                _sub_map_bx = {
                    "Rotación (Vueltas)": "Vueltas_Label",
                    "Categoría (Cercana vs. Lejana)": "Categoria_Jornada",
                    "Sin sub-corte": None,
                }
                _dcol_bx = _dim_map_bx[_bx_dim_lbl]
                _scol_bx = _sub_map_bx[_bx_sub_lbl]
                if _scol_bx == _dcol_bx:
                    _scol_bx = None

                if _dcol_bx == "Operacion":
                    _df_bx["Operacion"] = "CD " + _df_bx["Operacion"].astype(int).astype(str)
                    _df_bx_tot["Operacion"] = "CD " + _df_bx_tot["Operacion"].astype(int).astype(str)

                # Composición mediana apilada (CD + Ruta + Tiendas + Entre Vueltas)
                _grp_comp = [_dcol_bx] if _scol_bx is None else [_dcol_bx, _scol_bx]
                _tot_by_grp = _df_bx_tot.groupby(_grp_comp, as_index=False).size().rename(columns={"size": "Jornadas_Totales"})
                _comp_tbl = _df_bx.groupby(_grp_comp, as_index=False).agg(
                    Jornadas_Analizadas=("Duracion_Jornada_hs", "count"),
                    Med_KMS_Dia=("KMS_Dia", "median"),
                    Med_Tiendas_Dia=("Tiendas_Dia", "median"),
                    J_CD_hs=("J_CD_hs", "median"),
                    J_Ruta_hs=("J_Ruta_hs", "median"),
                    J_Tiendas_hs=("J_Tiendas_hs", "median"),
                    J_Entre_Vueltas_hs=("J_Entre_Vueltas_hs", "median"),
                    Med_Duracion_hs=("Duracion_Jornada_hs", "median"),
                    P90_Duracion_hs=("Duracion_Jornada_hs", lambda s: s.quantile(0.9)),
                )
                _comp_tbl = _comp_tbl.merge(_tot_by_grp, on=_grp_comp, how="left")
                _comp_tbl["Jornadas_Totales"] = _comp_tbl["Jornadas_Totales"].fillna(_comp_tbl["Jornadas_Analizadas"]).astype(int)
                _comp_tbl["Pct_Represent"] = np.where(
                    _comp_tbl["Jornadas_Totales"] > 0,
                    (_comp_tbl["Jornadas_Analizadas"] / _comp_tbl["Jornadas_Totales"] * 100.0).round(1),
                    100.0,
                )
                _comp_tbl["_x_comp"] = (
                    _comp_tbl[_dcol_bx].astype(str) + "<br>(n=" + _comp_tbl["Jornadas_Analizadas"].astype(int).astype(str) + ")"
                    if _scol_bx is None
                    else (_comp_tbl[_dcol_bx].astype(str) + " · " + _comp_tbl[_scol_bx].astype(str) + "<br>(n=" + _comp_tbl["Jornadas_Analizadas"].astype(int).astype(str) + ")")
                )

                fig_comp_b3 = go.Figure()
                fig_comp_b3.add_trace(go.Bar(x=_comp_tbl["_x_comp"], y=_comp_tbl["J_CD_hs"].round(2), name="Med. Estadía CD (hs)", marker_color="#64748b", text=[f"{v:.1f}h" for v in _comp_tbl["J_CD_hs"]], textposition="inside"))
                fig_comp_b3.add_trace(go.Bar(x=_comp_tbl["_x_comp"], y=_comp_tbl["J_Ruta_hs"].round(2), name="Med. Tiempo en Viaje (hs)", marker_color="#2563eb", text=[f"{v:.1f}h" for v in _comp_tbl["J_Ruta_hs"]], textposition="inside"))
                fig_comp_b3.add_trace(go.Bar(x=_comp_tbl["_x_comp"], y=_comp_tbl["J_Tiendas_hs"].round(2), name="Med. Estadía Tiendas (hs)", marker_color="#16a34a", text=[f"{v:.1f}h" for v in _comp_tbl["J_Tiendas_hs"]], textposition="inside"))
                _ev_half = (_comp_tbl["J_Entre_Vueltas_hs"] * 0.6).round(2)
                _ret_half = (_comp_tbl["J_Entre_Vueltas_hs"] * 0.4).round(2)
                fig_comp_b3.add_trace(go.Bar(x=_comp_tbl["_x_comp"], y=_ev_half, name="Med. Entre Vueltas (hs)", marker_color="#f59e0b", text=[f"{v:.1f}h" if v >= 0.55 else "" for v in _ev_half], textposition="inside", textfont=dict(size=10, color="#0f172a")))
                fig_comp_b3.add_trace(go.Bar(x=_comp_tbl["_x_comp"], y=_ret_half, name="Med. Retorno (hs)", marker_color="#a855f7", text=[f"{v:.1f}h" if v >= 0.55 else "" for v in _ret_half], textposition="inside", textfont=dict(size=10, color="#ffffff")))
                fig_comp_b3.update_layout(
                    barmode="stack",
                    title=dict(text="Composición Mediana de la Jornada (hs)", y=0.96, yanchor="top"),
                    height=380,
                    margin=dict(l=15, r=15, t=78, b=35),
                    xaxis=dict(tickangle=-25 if len(_comp_tbl) > 7 else 0),
                    yaxis_title="Horas (Mediana)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                )
                st.plotly_chart(fig_comp_b3, use_container_width=True)
                with st.expander("📦 Ver Diagrama de Cajas de Duración de Jornada", expanded=False):
                    _fig_bx_main, _ = _build_grouped_boxplot_cached(
                        _df_bx, None, val_col="Duracion_Jornada_hs", dim_col=_dcol_bx, sub_col=_scol_bx,
                        unit_suffix="hs", y_title="Duración de Jornada (hs)", use_tukey=True, exclude_outliers=True,
                    )
                    st.plotly_chart(_fig_bx_main, use_container_width=True)

                # Tabla resumen de composición
                _cols_show_c3 = _grp_comp + ["Jornadas_Totales", "Jornadas_Analizadas", "Pct_Represent", "Med_KMS_Dia", "Med_Tiendas_Dia", "J_CD_hs", "J_Ruta_hs", "J_Tiendas_hs", "J_Entre_Vueltas_hs", "Med_Duracion_hs", "P90_Duracion_hs"]
                _ren_c3 = {
                    _dcol_bx: _bx_dim_lbl,
                    "Jornadas_Totales": "Jornadas Totales",
                    "Jornadas_Analizadas": "Jornadas Analizadas",
                    "Pct_Represent": "% Represent.",
                    "Med_KMS_Dia": "Med. km/Día",
                    "Med_Tiendas_Dia": "Med. Tiendas/Día",
                    "J_CD_hs": "Med. CD (hs)",
                    "J_Ruta_hs": "Med. Viaje (hs)",
                    "J_Tiendas_hs": "Med. Tiendas (hs)",
                    "J_Entre_Vueltas_hs": "Med. Entre Vueltas (hs)",
                    "Med_Duracion_hs": "Med. Duración (hs)",
                    "P90_Duracion_hs": "P90 Duración (hs)",
                }
                if _scol_bx is not None:
                    _ren_c3[_scol_bx] = _bx_sub_lbl
                _comp_disp = _comp_tbl[_cols_show_c3].copy()
                for _cc in ["Med_KMS_Dia", "Med_Tiendas_Dia"]:
                    _comp_disp[_cc] = _comp_disp[_cc].round(0)
                for _cc in ["J_CD_hs", "J_Ruta_hs", "J_Tiendas_hs", "J_Entre_Vueltas_hs", "Med_Duracion_hs", "P90_Duracion_hs"]:
                    _comp_disp[_cc] = _comp_disp[_cc].round(2)
                st.dataframe(
                    _comp_disp.rename(columns=_ren_c3),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "% Represent.": st.column_config.NumberColumn("% Represent.", format="%.1f%%"),
                        "Med. km/Día": st.column_config.NumberColumn("Med. km/Día", format="%.0f"),
                        "Med. Tiendas/Día": st.column_config.NumberColumn("Med. Tiendas/Día", format="%.0f"),
                        "Med. CD (hs)": st.column_config.NumberColumn("Med. CD (hs)", format="%.2f"),
                        "Med. Viaje (hs)": st.column_config.NumberColumn("Med. Viaje (hs)", format="%.2f"),
                        "Med. Tiendas (hs)": st.column_config.NumberColumn("Med. Tiendas (hs)", format="%.2f"),
                        "Med. Entre Vueltas (hs)": st.column_config.NumberColumn("Med. Entre Vueltas (hs)", format="%.2f"),
                        "Med. Duración (hs)": st.column_config.NumberColumn("Med. Duración (hs)", format="%.2f"),
                        "P90 Duración (hs)": st.column_config.NumberColumn("P90 Duración (hs)", format="%.2f"),
                    },
                )

        st.divider()

        # =====================================================================
        # BLOQUE 5: TRAZABILIDAD COMPLETA DE LA JORNADA POR INTERNO (COMPACTA, SIN SCROLL)
        # =====================================================================
        st.markdown("### 4. Trazabilidad Completa de la Jornada por Interno")
        st.caption("Filtrá por **Rango de Jornada**, **Fecha**, **CD**, **Rotación**, **Interno** o **Tienda** para ver el detalle paso a paso.")

        _t6_src_u = data["audit_raw_u"].copy()
        _t6_src_u = _t6_src_u[(_t6_src_u["Fecha_Reparto"] >= d_start) & (_t6_src_u["Fecha_Reparto"] <= d_end)]
        if filter_ops_active:
            _t6_src_u = _t6_src_u[_t6_src_u["Operacion"].isin(set(selected_ops))]
        if selected_trans:
            _t6_src_u = _t6_src_u[_t6_src_u["Transportista"].isin(set(selected_trans))]

        if not _t6_src_u.empty:
            _t6_src_u["_f_str"] = _t6_src_u["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
            _t6_src_u["_cd_str"] = _t6_src_u["Operacion"].astype("Int64").astype(str)
            _t6_src_u["_int_str"] = _t6_src_u["Interno"].fillna("S/D").astype(str).str.strip()
            _t6_src_u["_rot_dia"] = _t6_src_u.groupby(["_f_str", "_cd_str", "_int_str"])["Id Viaje"].transform("nunique")

            # Cruzar SIAL ANTES de calcular la duración de la jornada (D.J.) para que tome la entrada real al CD (SIAL)
            _sial_t6_pre = data.get("sial_lut", pd.DataFrame())
            if not _sial_t6_pre.empty and "Ref_Clean" in _t6_src_u.columns:
                _t6_src_u = _t6_src_u.merge(
                    _sial_t6_pre[["Ref_Clean", "SIAL_dt_ini", "SIAL_dt_fin", "SIAL_Estadia_min"]],
                    on="Ref_Clean",
                    how="left",
                )
            else:
                _t6_src_u["SIAL_dt_ini"] = pd.NaT
                _t6_src_u["SIAL_dt_fin"] = pd.NaT
                _t6_src_u["SIAL_Estadia_min"] = np.nan

            _is_cd_orig_pre = (_t6_src_u["Tipo de Zona"] == "CD - Carga") & (_t6_src_u.get("cd_seq", pd.Series(0, index=_t6_src_u.index)) == 1)
            _is_ret_pre = (_t6_src_u["Tipo de Zona"] == "CD - Carga") & (_t6_src_u.get("cd_seq", pd.Series(0, index=_t6_src_u.index)) > 1)
            _use_sial_pre = _is_cd_orig_pre & _t6_src_u["SIAL_dt_ini"].notna() & _t6_src_u["SIAL_dt_fin"].notna()
            _t6_src_u["_dt_ini_calc"] = pd.to_datetime(np.where(_use_sial_pre, _t6_src_u["SIAL_dt_ini"], _t6_src_u["dt_ini_real"]), errors="coerce")
            _t6_src_u["_dt_fin_calc"] = pd.to_datetime(np.where(_use_sial_pre, _t6_src_u["SIAL_dt_fin"], _t6_src_u["dt_fin_real"]), errors="coerce")
            # Para el fin de jornada priorizar salida de la última tienda (excluir fila de retorno si existe)
            _t6_src_u["_dt_fin_tda"] = pd.to_datetime(np.where(~_is_ret_pre, _t6_src_u["_dt_fin_calc"], pd.NaT), errors="coerce")

            # Calcular Duración de Jornada solo si TODAS las paradas (CD Origen + todas las tiendas) tienen timestamp completo
            _t6_src_u["_stop_req"] = ~_is_ret_pre
            _t6_src_u["_stop_ok"] = _t6_src_u["_stop_req"] & _t6_src_u["_dt_ini_calc"].notna() & _t6_src_u["_dt_fin_calc"].notna()
            _j_span = _t6_src_u.groupby(["_f_str", "_cd_str", "_int_str"], as_index=False).agg(
                _j_ini=("_dt_ini_calc", "min"),
                _j_fin=("_dt_fin_tda", "max"),
                _j_req=("_stop_req", "sum"),
                _j_ok=("_stop_ok", "sum"),
            )
            _j_comp = (_j_span["_j_req"] > 0) & (_j_span["_j_req"] == _j_span["_j_ok"])
            _j_span["_j_hs"] = np.where(
                _j_comp,
                ((_j_span["_j_fin"] - _j_span["_j_ini"]).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=24.0),
                np.nan,
            )
            _j_span["_j_rng"] = np.select(
                [~_j_comp, _j_span["_j_hs"] < 6.0, _j_span["_j_hs"] < 9.0, _j_span["_j_hs"] < 12.0],
                ["Incompleto (S/D)", "< 6h", "6–9h", "9–12h"],
                default="> 12h",
            )
            _t6_src_u = _t6_src_u.merge(_j_span[["_f_str", "_cd_str", "_int_str", "_j_hs", "_j_rng"]], on=["_f_str", "_cd_str", "_int_str"], how="left")

            # Mapear Tipo de Viaje (1 tienda / 2 tiendas / 3 tiendas / Rutas +3 tiendas) desde dq_trips_filt
            _tv_map_t6 = dq_trips_filt.set_index("Id Viaje")["Tipo_Viaje"].to_dict() if not dq_trips_filt.empty else {}
            _t6_src_u["Tipo_Viaje"] = _t6_src_u["Id Viaje"].map(_tv_map_t6).fillna("Sin dato")

            _tf_cat, _tf_tv, _tf0, _tf1, _tf2, _tf3, _tf4, _tf5, _tf_ref = st.columns([0.66, 0.78, 0.68, 0.68, 0.52, 0.64, 0.64, 0.64, 0.86])
            with _tf_cat:
                _sel_cat_t6 = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana", "Mixta"], index=0, key="s6_traz_cat")
            if _sel_cat_t6 == "Todas":
                _df_tr_cat = _t6_src_u
            elif _sel_cat_t6 == "Mixta":
                _j_mix_refs = set()
                if not jornadas_clean_s6.empty:
                    for _rj in jornadas_clean_s6[jornadas_clean_s6["Categoria_Jornada"] == "Mixta"]["Refs_Viajes_Dia"].dropna():
                        for _rf in str(_rj).split("|"):
                            if _rf.strip():
                                _j_mix_refs.add(_rf.strip())
                _df_tr_cat = _t6_src_u[_t6_src_u["Ref_Clean"].isin(_j_mix_refs)]
            else:
                _df_tr_cat = _t6_src_u[_t6_src_u["Categoria"].fillna("Sin dato").astype(str) == _sel_cat_t6]
            with _tf_tv:
                _sel_tv_t6 = st.selectbox("Tipo Viaje:", options=["Todos", "1 tienda", "2 tiendas", "3 tiendas", "Rutas +3 tiendas"], index=0, key="s6_traz_tv")
            _df_tr_tv = _df_tr_cat if _sel_tv_t6 == "Todos" else _df_tr_cat[_df_tr_cat["Tipo_Viaje"] == _sel_tv_t6]
            with _tf0:
                _sel_rng_t6 = st.selectbox("Rango Jornada:", options=["Todos", "< 6h", "6–9h", "9–12h", "> 12h"], index=0, key="s6_traz_rng")
            _df_tr0 = _df_tr_tv if _sel_rng_t6 == "Todos" else _df_tr_tv[_df_tr_tv["_j_rng"] == _sel_rng_t6]

            _f_opts_t6 = ["Todas"] + sorted([x for x in _df_tr0["_f_str"].unique().tolist() if x], key=lambda s: pd.to_datetime(s, format="%d/%m/%y", errors="coerce"), reverse=True)
            with _tf1:
                _sel_f_t6 = st.selectbox("Fecha:", options=_f_opts_t6, index=1 if len(_f_opts_t6) > 1 else 0, key="s6_traz_fecha")
            _df_tr1 = _df_tr0 if _sel_f_t6 == "Todas" else _df_tr0[_df_tr0["_f_str"] == _sel_f_t6]

            _cd_opts_t6 = ["Todos"] + sorted([x for x in _df_tr1["_cd_str"].unique().tolist() if x and x != "<NA>"])
            with _tf2:
                _sel_cd_t6 = st.selectbox("CD:", options=_cd_opts_t6, index=0, key="s6_traz_cd")
            _df_tr2 = _df_tr1 if _sel_cd_t6 == "Todos" else _df_tr1[_df_tr1["_cd_str"] == _sel_cd_t6]

            with _tf3:
                _sel_rot_t6 = st.selectbox("Rotación:", options=["Todas", "1 vuelta", "2 vueltas", "3 vueltas"], index=0, key="s6_traz_rot")
            if _sel_rot_t6 == "1 vuelta":
                _df_tr2 = _df_tr2[_df_tr2["_rot_dia"] == 1]
            elif _sel_rot_t6 == "2 vueltas":
                _df_tr2 = _df_tr2[_df_tr2["_rot_dia"] == 2]
            elif _sel_rot_t6 == "3 vueltas":
                _df_tr2 = _df_tr2[_df_tr2["_rot_dia"] >= 3]

            _int_opts_t6 = ["Todos"] + sorted([x for x in _df_tr2["_int_str"].unique().tolist() if x and x != "nan"])
            with _tf4:
                _sel_int_t6 = st.selectbox("Interno:", options=_int_opts_t6, index=0, key="s6_traz_int")
            _df_tr3 = _df_tr2 if _sel_int_t6 == "Todos" else _df_tr2[_df_tr2["_int_str"] == _sel_int_t6]

            _tda_opts_t6 = ["Todas"] + sorted([str(x) for x in _df_tr3["Tienda_Cod"].dropna().unique().tolist() if str(x) not in ("", "nan")])
            with _tf5:
                _sel_tda_t6 = st.selectbox("Tienda:", options=_tda_opts_t6, index=0, key="s6_traz_tda")
            if _sel_tda_t6 != "Todas":
                _df_tr3 = _df_tr3[_df_tr3["Tienda_Cod"].astype(str) == _sel_tda_t6]

            _ref_opts_t6 = ["Todas"] + sorted([str(x) for x in _df_tr3["Ref_Clean"].dropna().unique().tolist() if str(x) not in ("", "nan")])
            with _tf_ref:
                _sel_ref_t6 = st.selectbox("Ref. Externa:", options=_ref_opts_t6, index=0, key="s6_traz_ref")
            if _sel_ref_t6 != "Todas":
                _df_tr3 = _df_tr3[_df_tr3["Ref_Clean"].astype(str) == _sel_ref_t6]

            _df_tr3 = _df_tr3.copy()
            if not _df_tr3.empty:
                # SIAL ya fue cruzado arriba antes de calcular _j_span (evita merge duplicado)

                _is_cd_orig_t6 = (_df_tr3["Tipo de Zona"] == "CD - Carga") & (_df_tr3.get("cd_seq", pd.Series(0, index=_df_tr3.index)) == 1)
                _is_ret_t6 = (_df_tr3["Tipo de Zona"] == "CD - Carga") & (_df_tr3.get("cd_seq", pd.Series(0, index=_df_tr3.index)) > 1)
                _is_tda_t6 = ~(_is_cd_orig_t6 | _is_ret_t6)
                _use_sial_t6 = _is_cd_orig_t6 & _df_tr3["SIAL_dt_ini"].notna() & _df_tr3["SIAL_dt_fin"].notna()

                _df_tr3["_dt_ini_show"] = pd.to_datetime(np.where(_use_sial_t6, _df_tr3["SIAL_dt_ini"], _df_tr3["dt_ini_real"]), errors="coerce")
                _df_tr3["_dt_fin_show"] = pd.to_datetime(np.where(_use_sial_t6, _df_tr3["SIAL_dt_fin"], _df_tr3["dt_fin_real"]), errors="coerce")
                _df_tr3["_est_show"] = np.where(_use_sial_t6, _df_tr3["SIAL_Estadia_min"], _df_tr3["Tiempo de Estadia"])
                _df_tr3["_fuente_show"] = np.where(_use_sial_t6, "SIAL", "UNIGIS")

                # Ordenar agrupando cada viaje junto (CD Origen -> Tiendas -> Retorno CD)
                _df_tr3["_ord_grp"] = np.where(_is_cd_orig_t6, 0, np.where(_is_ret_t6, 2, 1))
                _df_tr3 = _df_tr3.sort_values(["_f_str", "_int_str", "Ref_Clean", "_ord_grp", "_dt_ini_show"], na_position="last").reset_index(drop=True)
                # RECALCULAR máscaras después del sort/reset_index para evitar desfasaje de filas en Zona/I.Desc/F.Desc/Viaje/Kms/Vel
                _is_cd_orig_t6 = (_df_tr3["Tipo de Zona"] == "CD - Carga") & (_df_tr3.get("cd_seq", pd.Series(0, index=_df_tr3.index)) == 1)
                _is_ret_t6 = (_df_tr3["Tipo de Zona"] == "CD - Carga") & (_df_tr3.get("cd_seq", pd.Series(0, index=_df_tr3.index)) > 1)
                _is_tda_t6 = ~(_is_cd_orig_t6 | _is_ret_t6)

                _t6_geo = dq_stores_filt[["Tienda_Cod", "Localidad"]].dropna(subset=["Tienda_Cod"]).drop_duplicates("Tienda_Cod").set_index("Tienda_Cod")["Localidad"].to_dict()
                _df_tr3["Zona"] = np.where(
                    _is_cd_orig_t6,
                    "CD " + _df_tr3["_cd_str"],
                    np.where(_is_ret_t6, "Ret. " + _df_tr3["_cd_str"], _df_tr3["Tienda_Cod"].fillna("").astype(str)),
                )
                _df_tr3["Localidad"] = np.where(
                    _df_tr3["Tipo de Zona"] == "CD - Carga",
                    _df_tr3["_cd_str"].map(_CD_LOC_MAP).fillna("None"),
                    _df_tr3["Tienda_Cod"].map(_t6_geo).fillna("None"),
                )

                # Regla explícita: si DEBERÍA tener dato y no está -> "None"; si NO corresponde -> "-"
                _lleg_s = _df_tr3["_dt_ini_show"].dt.strftime("%H:%M")
                _sal_s = _df_tr3["_dt_fin_show"].dt.strftime("%H:%M")
                _df_tr3["Lleg."] = _lleg_s.fillna("None")
                _df_tr3["Sal."] = _sal_s.fillna("None")

                if "dt_apertura_puerta" in _df_tr3.columns:
                    _ap_s = _df_tr3["dt_apertura_puerta"].dt.strftime("%H:%M").fillna("None")
                    _df_tr3["I.Desc"] = np.where(_is_tda_t6, _ap_s, "-")
                else:
                    _df_tr3["I.Desc"] = np.where(_is_tda_t6, "None", "-")

                if "dt_cierre_puerta" in _df_tr3.columns:
                    _ci_s = _df_tr3["dt_cierre_puerta"].dt.strftime("%H:%M").fillna("None")
                    _df_tr3["F.Desc"] = np.where(_is_tda_t6, _ci_s, "-")
                else:
                    _df_tr3["F.Desc"] = np.where(_is_tda_t6, "None", "-")

                _est_fmt = pd.to_numeric(_df_tr3["_est_show"], errors="coerce").round(0).map(lambda v: f"{int(v)}" if pd.notna(v) else "None")
                _df_tr3["Est.(m)"] = np.where(_is_ret_t6, "-", _est_fmt)

                _tv_fmt = pd.to_numeric(_df_tr3["Tiempo en Viaje"], errors="coerce").round(0).map(lambda v: f"{int(v)}" if pd.notna(v) else "None") if "Tiempo en Viaje" in _df_tr3.columns else pd.Series("None", index=_df_tr3.index)
                _df_tr3["Viaje(m)"] = np.where(_is_cd_orig_t6, "-", _tv_fmt)

                _km_fmt = pd.to_numeric(_df_tr3["KMS Parada_num"], errors="coerce").round(1).map(lambda v: f"{v:.1f}" if pd.notna(v) else "None") if "KMS Parada_num" in _df_tr3.columns else pd.Series("None", index=_df_tr3.index)
                _df_tr3["Kms"] = np.where(_is_cd_orig_t6, "-", _km_fmt)

                _vl_fmt = pd.to_numeric(_df_tr3["Velocidad Real Calculada_num"], errors="coerce").round(1).map(lambda v: f"{v:.1f}" if pd.notna(v) else "None") if "Velocidad Real Calculada_num" in _df_tr3.columns else pd.Series("None", index=_df_tr3.index)
                _df_tr3["Vel."] = np.where(_is_cd_orig_t6, "-", _vl_fmt)

                _df_tr3["D.J."] = _df_tr3["_j_hs"].round(1).map(lambda v: f"{v:.1f}h" if pd.notna(v) else "S/D")

                # Duración por viaje: solo si CD Origen y TODAS las tiendas del viaje tienen timestamps completos
                _df_tr3["_v_req"] = ~_is_ret_t6
                _df_tr3["_v_ok"] = _df_tr3["_v_req"] & _df_tr3["_dt_ini_show"].notna() & _df_tr3["_dt_fin_show"].notna()
                _v_span = _df_tr3.groupby("Ref_Clean", as_index=False).agg(
                    _vi=("_dt_ini_show", "min"),
                    _vf=("_dt_fin_show", "max"),
                    _vr=("_v_req", "sum"),
                    _vo=("_v_ok", "sum"),
                )
                _v_comp = (_v_span["_vr"] > 0) & (_v_span["_vr"] == _v_span["_vo"])
                _v_hs_raw = ((_v_span["_vf"] - _v_span["_vi"]).dt.total_seconds() / 3600.0).clip(lower=0.0, upper=20.0).round(1)
                _v_span["D.V."] = [f"{v:.1f}h" if (ok and pd.notna(v)) else "S/D" for v, ok in zip(_v_hs_raw, _v_comp)]
                _df_tr3 = _df_tr3.merge(_v_span[["Ref_Clean", "D.V."]], on="Ref_Clean", how="left")

                _traz_view_t6 = (
                    _df_tr3[[
                        "_f_str", "_int_str", "Dominio", "Ref_Clean", "_rot_dia", "Tipo_Viaje", "Zona", "Localidad",
                        "Lleg.", "I.Desc", "F.Desc", "Sal.", "Est.(m)", "Viaje(m)",
                        "Kms", "Vel.", "D.V.", "D.J.", "_fuente_show"
                    ]]
                    .rename(columns={"_f_str": "Fecha", "_int_str": "Int.", "Dominio": "Dom.", "Ref_Clean": "Ref.", "_rot_dia": "Rot.", "Tipo_Viaje": "Tipo de Viaje", "_fuente_show": "Fte."})
                    .fillna("S/D")
                    .reset_index(drop=True)
                )

                def _style_traz_ref(df_in_s):
                    _styles = pd.DataFrame("", index=df_in_s.index, columns=df_in_s.columns)
                    _prev_ref = None
                    _use_tint = False
                    for _i_row, _r_val in zip(df_in_s.index, df_in_s["Ref."].astype(str)):
                        if _r_val != _prev_ref:
                            if _prev_ref is not None:
                                _use_tint = not _use_tint
                            _prev_ref = _r_val
                        if _use_tint:
                            _styles.loc[_i_row, :] = "background-color: #e0f2fe;"
                    return _styles

                try:
                    _traz_display_obj = _traz_view_t6.style.apply(_style_traz_ref, axis=None)
                except Exception:
                    _traz_display_obj = _traz_view_t6

                st.dataframe(
                    _traz_display_obj,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Fecha": st.column_config.TextColumn("Fecha", width=66),
                        "Int.": st.column_config.TextColumn("Int.", width=48),
                        "Dom.": st.column_config.TextColumn("Dom.", width=66),
                        "Ref.": st.column_config.TextColumn("Ref.", width=82),
                        "Rot.": st.column_config.NumberColumn("Rot.", format="%d", width=34),
                        "Tipo de Viaje": st.column_config.TextColumn("Tipo de Viaje", width=92),
                        "Zona": st.column_config.TextColumn("Zona", width=62),
                        "Localidad": st.column_config.TextColumn("Localidad", width=95),
                        "Lleg.": st.column_config.TextColumn("Lleg.", width=46),
                        "I.Desc": st.column_config.TextColumn("I.Desc", width=48),
                        "F.Desc": st.column_config.TextColumn("F.Desc", width=48),
                        "Sal.": st.column_config.TextColumn("Sal.", width=46),
                        "Est.(m)": st.column_config.TextColumn("Est.", width=42),
                        "Viaje(m)": st.column_config.TextColumn("Viaj.", width=42),
                        "Kms": st.column_config.TextColumn("Kms", width=42),
                        "Vel.": st.column_config.TextColumn("Vel.", width=42),
                        "D.V.": st.column_config.TextColumn("D.V.", width=44),
                        "D.J.": st.column_config.TextColumn("D.J.", width=44),
                        "Fte.": st.column_config.TextColumn("Fte.", width=48),
                    },
                )
        else:
            st.info("No hay registros de jornadas para el rango y filtros seleccionados.")

        st.divider()

        # -------------------------------------------------------------------------
        # BLOQUE 6: AUDITORÍA DE ROTACIÓN 1 EN CERCANAS (¿POR QUÉ ROTAN 1 VEZ?)
        # -------------------------------------------------------------------------
        st.markdown("### 5. Auditoría de Rotación 1 en Cercanas: Diagnóstico y Casos Puntuales")
        st.caption(
            "Análisis exclusivo de **viajes `Cercana`** (**excluye `Rutas +3 tiendas`** por defecto): "
            "desglose de rangos, motivos detectados, bitácora completa caso por caso y ranking de internos."
        )

        if not jornadas_clean_s6.empty:
            j_cerc_all = jornadas_clean_s6[jornadas_clean_s6["Categoria_Jornada"] == "Cercana"].copy()
            if not j_cerc_all.empty:
                r1_f1, r1_f2, r1_f3 = st.columns([1.0, 1.0, 1.15])
                cds_r1_opts = ["Todos"] + sorted(j_cerc_all["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                tv_r1_opts = ["Todos"] + sorted(j_cerc_all["Tipo_Vehiculo"].dropna().astype(str).unique().tolist())
                with r1_f1:
                    cd_r1_opts_ms = sorted(j_cerc_all["Operacion"].dropna().astype(int).astype(str).unique().tolist())
                    _def_cd_r1 = [c for c in ["501", "503", "514"] if c in cd_r1_opts_ms]
                    cd_r1_ms = st.multiselect("Operación (CD):", options=cd_r1_opts_ms, default=_def_cd_r1, placeholder="Todos", key="s6_r1_cd_ms")
                with r1_f2:
                    tv_r1_sel = st.selectbox("Tipo de Camión:", options=tv_r1_opts, index=0, key="s6_r1_tv")
                with r1_f3:
                    incl_rutas_r1 = st.checkbox(
                        "Incluir Rutas (+3 tiendas) en el universo Cercana",
                        value=False,
                        help="Por defecto excluye Rutas +3 tiendas porque estructuralmente hacen 1 sola vuelta.",
                        key="s6_r1_incl_rutas",
                    )

                j_cerc_sub = j_cerc_all.copy()
                if not incl_rutas_r1:
                    j_cerc_sub = j_cerc_sub[~j_cerc_sub["Detalle_Viajes_Dia"].fillna("").str.contains("Rutas", na=False)].copy()
                if cd_r1_ms:
                    j_cerc_sub = j_cerc_sub[j_cerc_sub["Operacion"].astype(int).astype(str).isin(set(cd_r1_ms))].copy()
                if tv_r1_sel != "Todos":
                    j_cerc_sub = j_cerc_sub[j_cerc_sub["Tipo_Vehiculo"].fillna("Sin dato").astype(str) == tv_r1_sel].copy()

                if not j_cerc_sub.empty:
                    j_cerc_sub["Tipo_Rot"] = np.where(j_cerc_sub["Viajes_Plan_Dia"] >= 2, "Rotación 2+", "Rotación 1")
                    j_cerc_sub["_dt_sal_cd"] = pd.to_datetime(j_cerc_sub["Salida_CD_1er_Viaje"], errors="coerce")
                    j_cerc_sub["_dt_fin_j"] = pd.to_datetime(j_cerc_sub["Fin_Jornada"], errors="coerce")
                    j_cerc_sub["_hr_sal_cd"] = j_cerc_sub["_dt_sal_cd"].dt.hour + j_cerc_sub["_dt_sal_cd"].dt.minute / 60.0
                    j_cerc_sub["_hr_fin_j"] = j_cerc_sub["_dt_fin_j"].dt.hour + j_cerc_sub["_dt_fin_j"].dt.minute / 60.0

                    # Clasificación automática de causa raíz para jornadas de Rotación 1 (CD y Tienda separados)
                    _cd_hs_r1 = pd.to_numeric(j_cerc_sub["J_CD_hs"], errors="coerce").fillna(0.0) if "J_CD_hs" in j_cerc_sub.columns else pd.Series(0.0, index=j_cerc_sub.index)
                    _tda_hs_r1 = pd.to_numeric(j_cerc_sub["J_Tiendas_hs"], errors="coerce").fillna(0.0) if "J_Tiendas_hs" in j_cerc_sub.columns else pd.Series(0.0, index=j_cerc_sub.index)
                    _tda_lim_r1 = np.where(j_cerc_sub["Tiendas_Dia"].fillna(1) >= 2, 2.0, 1.0)
                    _es_ruta_larga = (j_cerc_sub["Tiendas_Dia"] >= 3) | (j_cerc_sub["KMS_Dia"] > 80.0)
                    cond_causas_r1 = [
                        j_cerc_sub["Viajes_Plan_Dia"] >= 2,
                        _es_ruta_larga & bool(incl_rutas_r1),
                        _cd_hs_r1 > 1.5,
                        _tda_hs_r1 > _tda_lim_r1,
                        j_cerc_sub["_hr_sal_cd"] >= 10.0,
                        (j_cerc_sub["_hr_fin_j"] <= 14.5) & (j_cerc_sub["Duracion_Jornada_hs"] <= 6.0),
                    ]
                    choices_causas_r1 = [
                        "Rotación 2+ (OK)",
                        "1. Ruta larga / 3+ tiendas",
                        "2. Demora en CD (>1:30 hs)",
                        "3. Estadía Tda (>1h 1T/>2h Comp)",
                        "4. Salida tardía del CD (>=10:00 hs)",
                        "5. Margen (libre <=14:30)",
                    ]
                    j_cerc_sub["Causa_Rot1"] = np.select(cond_causas_r1, choices_causas_r1, default="6. Cierre vespertino sin 2ª vuelta")

                    tot_c_sub = int(len(j_cerc_sub))
                    r1_df = j_cerc_sub[j_cerc_sub["Tipo_Rot"] == "Rotación 1"].copy()
                    r2_df = j_cerc_sub[j_cerc_sub["Tipo_Rot"] == "Rotación 2+"].copy()
                    n_r1 = int(len(r1_df))
                    n_r2 = int(len(r2_df))
                    pct_r1 = (n_r1 / tot_c_sub * 100) if tot_c_sub > 0 else 0.0

                    _dt_ini_cd_r1 = pd.to_datetime(r1_df["Inicio_Jornada"], errors="coerce") if not r1_df.empty else pd.Series(dtype="datetime64[ns]")
                    _hr_ini_cd_r1 = _dt_ini_cd_r1.dt.hour + _dt_ini_cd_r1.dt.minute / 60.0
                    med_ini_hr = float(_hr_ini_cd_r1.median()) if not _hr_ini_cd_r1.dropna().empty else np.nan
                    ini_hhmm = f"{int(med_ini_hr):02d}:{int(round((med_ini_hr % 1) * 60)) % 60:02d} hs" if pd.notna(med_ini_hr) else "S/D"

                    med_sal_hr = float(r1_df["_hr_sal_cd"].median()) if not r1_df.empty else np.nan
                    sal_hhmm = f"{int(med_sal_hr):02d}:{int(round((med_sal_hr % 1) * 60)) % 60:02d} hs" if pd.notna(med_sal_hr) else "S/D"

                    med_fin_hr = float(r1_df["_hr_fin_j"].median()) if not r1_df.empty else np.nan
                    fin_hhmm = f"{int(med_fin_hr):02d}:{int(round((med_fin_hr % 1) * 60)) % 60:02d} hs" if pd.notna(med_fin_hr) else "S/D"

                    n_oportunidad = int((r1_df["Causa_Rot1"] == "5. Margen (libre <=14:30)").sum())
                    pct_oport = (n_oportunidad / n_r1 * 100) if n_r1 > 0 else 0.0

                    rk_k1, rk_k_ini, rk_k2, rk_k3 = st.columns(4)
                    with rk_k1:
                        st.markdown(
                            _kpi_card_html(
                                "Jornadas Rotación 1 (Cercana)",
                                f"{_fmt_int(n_r1)} ({_fmt_pct(pct_r1)})",
                                f"Rotación 2+: {_fmt_int(n_r2)} ({_fmt_pct(100 - pct_r1)})",
                                "#dc2626" if pct_r1 > 60 else "#d97706",
                                f"Sobre <b>{_fmt_int(tot_c_sub)}</b> jornadas Cercanas evaluadas",
                            ),
                            unsafe_allow_html=True,
                        )
                    with rk_k_ini:
                        st.markdown(
                            _kpi_card_html(
                                "Hora Entrada CD (Rot. 1 P50)",
                                ini_hhmm,
                                "Ingreso al depósito",
                                "#0891b2",
                                "Inicio real de la jornada",
                            ),
                            unsafe_allow_html=True,
                        )
                    with rk_k2:
                        st.markdown(
                            _kpi_card_html(
                                "Hora Salida CD (Rot. 1 P50)",
                                sal_hhmm,
                                f"Mediana estadía CD: {float(r1_df['J_CD_hs'].median() * 60) if not r1_df.empty else 0:.0f} min",
                                "#1d4ed8",
                                "Salida del depósito hacia la 1ª tienda",
                            ),
                            unsafe_allow_html=True,
                        )
                    _med_tda_r1_min = float(r1_df["J_Tiendas_hs"].median() * 60) if (not r1_df.empty and "J_Tiendas_hs" in r1_df.columns) else 0.0
                    with rk_k3:
                        st.markdown(
                            _kpi_card_html(
                                "Salida de Última Tienda (Rot. 1 P50)",
                                fin_hhmm,
                                f"Mediana estadía tiendas: {_med_tda_r1_min:.0f} min",
                                "#0f172a",
                                f"Suma de estadías del viaje · Jornada P50: {float(r1_df['Duracion_Jornada_hs'].median()) if not r1_df.empty else 0:.1f} hs",
                            ),
                            unsafe_allow_html=True,
                        )


                    # 3A. Gráfico Día por Día (Rotación 1 vs. Rotación 2 en Cercanas) + Desglose de Causas
                    g_r1_c1, g_r1_c2 = st.columns([1.45, 1.0])
                    with g_r1_c1:
                        r1_lc1, r1_lc2, r1_lc3 = st.columns([1.05, 0.95, 0.8])
                        with r1_lc1:
                            _r1_dim_lbl = st.selectbox(
                                "Agrupar Rotación 1 por:",
                                ["CD", "Día", "Semana", "Tipo de Camión"],
                                index=0,
                                key="s6_r1_stack_dim",
                            )
                        with r1_lc2:
                            _r1_cut_lbl = st.selectbox(
                                "Cortes de barras:",
                                ["Rango de Jornada (hs)", "Rango Estadía CD (min)", "Rango Estadía Tienda (min)"],
                                index=0,
                                key="s6_r1_stack_cut",
                            )
                        with r1_lc3:
                            _r1_modo = st.radio("Ver en:", ["Cantidad", "%"], index=0, horizontal=True, key="s6_r1_stack_modo")

                        _dr1_p = r1_df.copy()
                        if not _dr1_p.empty:
                            if _r1_dim_lbl == "CD":
                                _dr1_p["_gx"] = "CD " + _dr1_p["Operacion"].astype(int).astype(str)
                                _gx_ord = sorted(_dr1_p["_gx"].unique().tolist())
                            elif _r1_dim_lbl == "Día":
                                _dr1_p["_ps"] = _dr1_p["Fecha_Reparto"].dt.floor("D")
                                _dr1_p["_gx"] = _dr1_p["_ps"].dt.dayofweek.map(dias_es) + " " + _dr1_p["_ps"].dt.strftime("%d/%m")
                                _gx_ord = _dr1_p[["_ps", "_gx"]].drop_duplicates().sort_values("_ps")["_gx"].tolist()
                            elif _r1_dim_lbl == "Semana":
                                _dr1_p["_gx"] = _dr1_p["Semana_Label"].astype(str)
                                _gx_ord = _dr1_p[["Semana_Sort", "_gx"]].drop_duplicates().sort_values("Semana_Sort")["_gx"].tolist()
                            else:
                                _dr1_p["_gx"] = _dr1_p["Tipo_Vehiculo"].fillna("Sin dato").astype(str)
                                _gx_ord = sorted(_dr1_p["_gx"].unique().tolist())

                            if _r1_cut_lbl == "Rango de Jornada (hs)":
                                _r1_cats = ["< 5 hs", "5–7 hs", "7–9 hs", "> 9 hs"]
                                _r1_cols = {"< 5 hs": "#16a34a", "5–7 hs": "#2563eb", "7–9 hs": "#f59e0b", "> 9 hs": "#dc2626"}
                                _dr1_p["_rng"] = np.select(
                                    [_dr1_p["Duracion_Jornada_hs"] < 5.0, _dr1_p["Duracion_Jornada_hs"] < 7.0, _dr1_p["Duracion_Jornada_hs"] < 9.0],
                                    _r1_cats[:3],
                                    default=_r1_cats[3],
                                )
                            elif _r1_cut_lbl == "Rango Estadía CD (min)":
                                _r1_cats = ["< 60 min", "60–90 min", "90–120 min", "> 120 min"]
                                _r1_cols = {"< 60 min": "#16a34a", "60–90 min": "#2563eb", "90–120 min": "#f59e0b", "> 120 min": "#dc2626"}
                                _cd_m = pd.to_numeric(_dr1_p["J_CD_hs"], errors="coerce").fillna(0.0) * 60.0
                                _dr1_p["_rng"] = np.select(
                                    [_cd_m < 60.0, _cd_m < 90.0, _cd_m < 120.0],
                                    _r1_cats[:3],
                                    default=_r1_cats[3],
                                )
                            else:
                                _r1_cats = ["<= 1:00 h", "1:00–2:00 h", "2:00–3:00 h", "> 3:00 h"]
                                _r1_cols = {"<= 1:00 h": "#16a34a", "1:00–2:00 h": "#2563eb", "2:00–3:00 h": "#f59e0b", "> 3:00 h": "#dc2626"}
                                _tda_m = pd.to_numeric(_dr1_p["J_Tiendas_hs"], errors="coerce").fillna(0.0) * 60.0
                                _dr1_p["_rng"] = np.select(
                                    [_tda_m <= 60.0, _tda_m <= 120.0, _tda_m <= 180.0],
                                    _r1_cats[:3],
                                    default=_r1_cats[3],
                                )

                            _piv_r1s = pd.crosstab(_dr1_p["_gx"], _dr1_p["_rng"]).reindex(index=_gx_ord, columns=_r1_cats, fill_value=0)
                            _piv_r1p = (_piv_r1s.div(_piv_r1s.sum(axis=1).replace(0, np.nan), axis=0) * 100.0) if _r1_modo == "%" else _piv_r1s
                            fig_r1_stk = go.Figure()
                            for _rc_name in _r1_cats:
                                _yv = _piv_r1p[_rc_name]
                                _tx = [f"{v:.0f}%" if (_r1_modo == "%" and v >= 8) else (f"{int(v)}" if (_r1_modo == "Cantidad" and v > 0) else "") for v in _yv]
                                fig_r1_stk.add_trace(
                                    go.Bar(x=_piv_r1p.index.tolist(), y=_yv, name=_rc_name, marker_color=_r1_cols[_rc_name], text=_tx, textposition="inside")
                                )
                            fig_r1_stk.update_layout(
                                barmode="stack",
                                title=dict(text=f"Rotación 1 por {_r1_dim_lbl} — {_r1_cut_lbl}", y=0.96, yanchor="top"),
                                height=340,
                                margin=dict(l=15, r=15, t=68, b=30),
                                xaxis=dict(type="category", tickangle=-25 if len(_gx_ord) > 8 else 0),
                                yaxis=dict(range=[0, 102]) if _r1_modo == "%" else None,
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, traceorder="normal"),
                            )
                            st.plotly_chart(fig_r1_stk, use_container_width=True)
                        else:
                            st.info("Sin jornadas de Rotación 1 para los filtros seleccionados.")

                    with g_r1_c2:
                        st.markdown("**Motivos Detectados en Rotación 1**")
                        if not r1_df.empty:
                            c_r1_agg = (
                                r1_df.groupby("Causa_Rot1", as_index=False)
                                .agg(
                                    Jornadas=("Duracion_Jornada_hs", "count"),
                                    Med_Hs=("Duracion_Jornada_hs", "median"),
                                    Med_KMS=("KMS_Dia", "median"),
                                )
                                .sort_values("Jornadas", ascending=True)
                            )
                            c_r1_agg["Pct"] = (c_r1_agg["Jornadas"] / len(r1_df) * 100).round(1)
                            fig_causas = go.Figure(
                                data=go.Bar(
                                    x=c_r1_agg["Jornadas"],
                                    y=c_r1_agg["Causa_Rot1"],
                                    orientation="h",
                                    marker_color="#d97706",
                                    text=[f"{j:,} ({p:.0f}%)" for j, p in zip(c_r1_agg["Jornadas"], c_r1_agg["Pct"])],
                                    textposition="outside",
                                )
                            )
                            max_c_r1 = float(c_r1_agg["Jornadas"].max()) if not c_r1_agg.empty else 10.0
                            fig_causas.update_traces(cliponaxis=False)
                            fig_causas.update_layout(
                                height=380,
                                margin=dict(l=10, r=95, t=30, b=20),
                                xaxis=dict(title="Jornadas Rotación 1", range=[0, max_c_r1 * 1.48]),
                                yaxis_title="",
                            )
                            st.plotly_chart(fig_causas, use_container_width=True)

                    # 3C. Bitácora de Casos Puntuales de Rotación 1 (100% de las jornadas Rot. 1 Cercana)
                    st.markdown("#### 🔍 Bitácora de Casos Puntuales — ¿Qué hizo cada camión en su jornada de Rotación 1?")
                    with st.container():
                        # Base completa de Rotación 1 Cercana (incluye excluidas o sin datos de estadía)
                        _j_r1_all_base = jornadas_all_s6[
                            (jornadas_all_s6["Categoria_Jornada"] == "Cercana")
                            & (jornadas_all_s6["Viajes_Plan_Dia"] == 1)
                        ].copy() if not jornadas_all_s6.empty else pd.DataFrame()
                        if not _j_r1_all_base.empty:
                            if not incl_rutas_r1:
                                _j_r1_all_base = _j_r1_all_base[~_j_r1_all_base["Detalle_Viajes_Dia"].fillna("").str.contains("Rutas", na=False)].copy()
                            if cd_r1_ms:
                                _j_r1_all_base = _j_r1_all_base[_j_r1_all_base["Operacion"].astype(int).astype(str).isin(set(cd_r1_ms))].copy()
                            if tv_r1_sel != "Todos":
                                _j_r1_all_base = _j_r1_all_base[_j_r1_all_base["Tipo_Vehiculo"].fillna("Sin dato").astype(str) == tv_r1_sel].copy()

                        # Enriquecer con Motivo Detectado desde r1_df (las limpias) y marcar el resto como Excluido
                        if not _j_r1_all_base.empty:
                            if not r1_df.empty:
                                _r1_idx_df = r1_df.set_index(["Operacion", "Fecha_Reparto", "Dominio_Clean"])
                                _clean_mot_map = _r1_idx_df["Causa_Rot1"].to_dict()
                                _keys_r1 = list(zip(_j_r1_all_base["Operacion"], _j_r1_all_base["Fecha_Reparto"], _j_r1_all_base["Dominio_Clean"]))
                                def _det_mot_excl(_row_b):
                                    _ini_cd = pd.to_datetime(getattr(_row_b, "Inicio_Jornada", pd.NaT), errors="coerce")
                                    _sal_cd = pd.to_datetime(getattr(_row_b, "Salida_CD_1er_Viaje", pd.NaT), errors="coerce")
                                    _fin_t = pd.to_datetime(getattr(_row_b, "Fin_Jornada", pd.NaT), errors="coerce")
                                    _cd_ok = pd.notna(_ini_cd)
                                    _t_ok = pd.notna(_fin_t) and bool(getattr(_row_b, "Todos_Viajes_OK", True))
                                    if not _cd_ok:
                                        return "Excluido: Sin datos de CD"
                                    if not _t_ok:
                                        return "Excluido: Falta dato tienda"
                                    if pd.notna(_sal_cd) and pd.notna(_fin_t) and _fin_t < _sal_cd:
                                        return f"Excluido: Fin tda ({_fin_t.strftime('%d/%m %H:%M')}) < Sal. CD ({_sal_cd.strftime('%d/%m %H:%M')})"
                                    return "Excluido: Fuera de rango"

                                _j_r1_all_base["Causa_Rot1"] = [
                                    _clean_mot_map[k] if k in _clean_mot_map else _det_mot_excl(_rb)
                                    for k, _rb in zip(_keys_r1, _j_r1_all_base.itertuples(index=False))
                                ]
                                for _jc in ["J_CD_hs", "J_Ruta_hs", "J_Tiendas_hs"]:
                                    if _jc in _r1_idx_df.columns:
                                        _jc_map = _r1_idx_df[_jc].to_dict()
                                        _j_r1_all_base[_jc] = [_jc_map.get(k, np.nan) for k in _keys_r1]
                            else:
                                _j_r1_all_base["Causa_Rot1"] = "Excluido: Sin datos completos"

                            # Mapear Tiendas y Localidades concatenadas por Ref_Clean desde dq_stores_filt
                            _refs_r1 = set()
                            for _rf_s in _j_r1_all_base["Refs_Viajes_Dia"].dropna():
                                for _rf in str(_rf_s).split("|"):
                                    if _rf.strip():
                                        _refs_r1.add(_rf.strip())
                            _st_r1_sub = dq_stores_filt[dq_stores_filt["Ref_Clean"].isin(_refs_r1)][["Ref_Clean", "Tienda_Cod", "Localidad"]].copy() if (_refs_r1 and not dq_stores_filt.empty) else pd.DataFrame()
                            _tda_map_r1, _loc_map_r1 = {}, {}
                            if not _st_r1_sub.empty:
                                for _rk, _rg in _st_r1_sub.groupby("Ref_Clean"):
                                    _t_list = [str(x).strip() for x in _rg["Tienda_Cod"].dropna().unique().tolist() if str(x).strip() and str(x).strip() != "nan"]
                                    _l_list = [str(x).strip() for x in _rg["Localidad"].dropna().unique().tolist() if str(x).strip() and str(x).strip() not in ("nan", "Sin dato")]
                                    _tda_map_r1[_rk] = ", ".join(_t_list) if _t_list else "S/D"
                                    _loc_map_r1[_rk] = ", ".join(_l_list) if _l_list else "S/D"

                            def _concat_from_refs(refs_str, lut_map):
                                if pd.isna(refs_str) or not str(refs_str).strip():
                                    return "S/D"
                                vals = []
                                for _rf in str(refs_str).split("|"):
                                    v = lut_map.get(_rf.strip(), "")
                                    if v and v != "S/D" and v not in vals:
                                        vals.append(v)
                                return ", ".join(vals) if vals else "S/D"

                            _j_r1_all_base["Tiendas"] = _j_r1_all_base["Refs_Viajes_Dia"].apply(lambda s: _concat_from_refs(s, _tda_map_r1))
                            _j_r1_all_base["Localidades"] = _j_r1_all_base["Refs_Viajes_Dia"].apply(lambda s: _concat_from_refs(s, _loc_map_r1))
                        else:
                            _j_r1_all_base = r1_df.copy()
                            _j_r1_all_base["Tiendas"] = "S/D"
                            _j_r1_all_base["Localidades"] = "S/D"

                        b_c1, b_c2, b_c3 = st.columns([1.0, 1.2, 1.0])
                        internos_r1_opts = ["Todos"] + sorted(
                            _j_r1_all_base["Interno_Clean"].dropna().unique().tolist(),
                            key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)),
                        )
                        causas_r1_opts = ["Todas"] + sorted(_j_r1_all_base["Causa_Rot1"].dropna().unique().tolist())
                        with b_c1:
                            int_bit_sel = st.selectbox("Filtrar por Interno:", options=internos_r1_opts, index=0, key="s6_bit_int")
                        with b_c2:
                            causa_bit_sel = st.selectbox("Filtrar por Motivo:", options=causas_r1_opts, index=0, key="s6_bit_causa")
                        with b_c3:
                            fecha_bit_opts = ["Todas"] + [
                                pd.Timestamp(d).strftime("%d/%m/%Y")
                                for d in sorted(_j_r1_all_base["Fecha_Reparto"].dropna().unique(), reverse=True)
                            ]
                            fecha_bit_sel = st.selectbox("Filtrar por Fecha:", options=fecha_bit_opts, index=0, key="s6_bit_fecha")

                        bit_df = _j_r1_all_base.copy()
                        if int_bit_sel != "Todos":
                            bit_df = bit_df[bit_df["Interno_Clean"] == int_bit_sel].copy()
                        if causa_bit_sel != "Todas":
                            bit_df = bit_df[bit_df["Causa_Rot1"] == causa_bit_sel].copy()
                        if fecha_bit_sel != "Todas":
                            bit_df = bit_df[bit_df["Fecha_Reparto"].dt.strftime("%d/%m/%Y") == fecha_bit_sel].copy()

                        if not bit_df.empty:
                            bit_df = bit_df.sort_values(["Fecha_Reparto", "Operacion", "Interno_Clean"], ascending=[False, True, True]).copy()
                            bit_df["CD"] = bit_df["Operacion"].astype(int).astype(str)
                            bit_df["Fecha"] = bit_df["Fecha_Reparto"].dt.strftime("%d/%m/%Y")
                            bit_df["Inicio CD"] = pd.to_datetime(bit_df["Inicio_Jornada"], errors="coerce").dt.strftime("%H:%M").fillna("S/D")
                            bit_df["Salida CD"] = pd.to_datetime(bit_df["Salida_CD_1er_Viaje"], errors="coerce").dt.strftime("%H:%M").fillna("S/D")
                            _fin_tda_raw = pd.to_datetime(bit_df["Fin_Jornada"], errors="coerce")
                            _ok_fin_b = bit_df["Todos_Viajes_OK"].fillna(False) if "Todos_Viajes_OK" in bit_df.columns else pd.Series(True, index=bit_df.index)
                            _es_solape_b = bit_df["Causa_Rot1"].astype(str).str.contains("Fin tda", na=False)
                            bit_df["Fin Últ. Tienda"] = [
                                dt.strftime("%H:%M") if ((bool(ok) or bool(sol)) and pd.notna(dt)) else "S/D"
                                for dt, ok, sol in zip(_fin_tda_raw, _ok_fin_b, _es_solape_b)
                            ]

                            def _fmt_sd_num(s, dec=2):
                                return s.apply(lambda v: f"{float(v):.{dec}f}" if pd.notna(v) else "S/D")

                            for _c_src, _c_dst, _dec in [
                                ("KMS_Dia", "KMS", 1),
                                ("J_CD_hs", "CD (hs)", 2),
                                ("J_Ruta_hs", "Viaje (hs)", 2),
                                ("J_Tiendas_hs", "Tiendas (hs)", 2),
                                ("Duracion_Jornada_hs", "Total (hs)", 2),
                            ]:
                                if _c_src in bit_df.columns:
                                    if _c_src == "KMS_Dia":
                                        _todos_ok_k = bit_df["Todos_Viajes_OK"].fillna(False) if "Todos_Viajes_OK" in bit_df.columns else pd.Series(True, index=bit_df.index)
                                        _k_vals_b = pd.to_numeric(bit_df[_c_src], errors="coerce")
                                        bit_df[_c_dst] = [
                                            f"{float(v):.{_dec}f}" if ((bool(ok) or bool(sol)) and pd.notna(v) and float(v) > 0.0) else "S/D"
                                            for v, ok, sol in zip(_k_vals_b, _todos_ok_k, _es_solape_b)
                                        ]
                                    elif _c_src == "Duracion_Jornada_hs":
                                        _todos_ok_b = bit_df["Todos_Viajes_OK"].fillna(False) if "Todos_Viajes_OK" in bit_df.columns else pd.Series(True, index=bit_df.index)
                                        _dj_vals_b = pd.to_numeric(bit_df[_c_src], errors="coerce")
                                        bit_df[_c_dst] = [
                                            f"{float(v):.{_dec}f}" if (bool(ok) and pd.notna(v) and float(v) > 0.0) else "S/D"
                                            for v, ok in zip(_dj_vals_b, _todos_ok_b)
                                        ]
                                    else:
                                        bit_df[_c_dst] = _fmt_sd_num(bit_df[_c_src], _dec)
                                else:
                                    bit_df[_c_dst] = "S/D"

                            _n_bit_tot = int(len(bit_df))
                            _n_bit_excl = int(bit_df["Causa_Rot1"].astype(str).str.startswith("Excluido").sum())
                            _n_bit_ok = _n_bit_tot - _n_bit_excl

                            bit_view = bit_df[
                                [
                                    "Fecha",
                                    "CD",
                                    "Interno_Clean",
                                    "Dominio",
                                    "Tipo_Vehiculo",
                                    "Refs_Viajes_Dia",
                                    "Tiendas_Dia",
                                    "Tiendas",
                                    "Localidades",
                                    "KMS",
                                    "Inicio CD",
                                    "Salida CD",
                                    "Fin Últ. Tienda",
                                    "CD (hs)",
                                    "Viaje (hs)",
                                    "Tiendas (hs)",
                                    "Total (hs)",
                                    "Causa_Rot1",
                                ]
                            ].rename(
                                columns={
                                    "Interno_Clean": "Interno",
                                    "Tipo_Vehiculo": "Camión",
                                    "Refs_Viajes_Dia": "Viaje (Ref)",
                                    "Tiendas_Dia": "Cant. Tiendas",
                                    "Causa_Rot1": "Motivo Detectado",
                                }
                            )
                            st.caption(
                                f"Mostrando **{_n_bit_tot:,}** jornadas de Rotación 1 "
                                f"(**{_n_bit_ok:,}** analizadas | **{_n_bit_excl:,}** excluidas o sin datos)."
                            )
                            def _style_bit_r1(row):
                                styles = [""] * len(row)
                                try:
                                    _cd_v = float(row["CD (hs)"]) if row["CD (hs)"] != "S/D" else None
                                except Exception:
                                    _cd_v = None
                                try:
                                    _tda_v = float(row["Tiendas (hs)"]) if row["Tiendas (hs)"] != "S/D" else None
                                except Exception:
                                    _tda_v = None
                                try:
                                    _cant_t = int(row["Cant. Tiendas"])
                                except Exception:
                                    _cant_t = 1
                                _lim_tda = 2.0 if _cant_t >= 2 else 1.0
                                _sal_s = str(row["Salida CD"])
                                _sal_tarde = (":" in _sal_s) and (_sal_s >= "10:00")
                                _mot = str(row["Motivo Detectado"])
                                _is_excl = _mot.startswith("Excluido")

                                base_bg = "background-color: #f8fafc;" if _is_excl else ""
                                for idx_c, col_n in enumerate(row.index):
                                    if col_n == "CD (hs)" and _cd_v is not None and _cd_v > 1.5:
                                        styles[idx_c] = "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
                                    elif col_n == "Tiendas (hs)" and _tda_v is not None and _tda_v > _lim_tda:
                                        styles[idx_c] = "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
                                    elif col_n == "Salida CD" and _sal_tarde:
                                        styles[idx_c] = "background-color: #ffedd5; color: #9a3412; font-weight: 700;"
                                    elif base_bg:
                                        styles[idx_c] = base_bg
                                return styles

                            st.dataframe(
                                bit_view.style.apply(_style_bit_r1, axis=1),
                                use_container_width=True,
                                hide_index=True,
                                column_config={
                                    "Fecha": st.column_config.TextColumn("Fecha", width=78),
                                    "CD": st.column_config.TextColumn("CD", width=46),
                                    "Interno": st.column_config.TextColumn("Int.", width=56),
                                    "Dominio": st.column_config.TextColumn("Dom.", width=72),
                                    "Camión": st.column_config.TextColumn("Camión", width=78),
                                    "Viaje (Ref)": st.column_config.TextColumn("Ref", width=92),
                                    "Cant. Tiendas": st.column_config.NumberColumn("Tdas.", format="%d", width=48),
                                    "Tiendas": st.column_config.TextColumn("Tiendas", width=96),
                                    "Localidades": st.column_config.TextColumn("Localidades", width=130),
                                    "KMS": st.column_config.TextColumn("KMS", width=52),
                                    "Inicio CD": st.column_config.TextColumn("Ini.CD", width=58),
                                    "Salida CD": st.column_config.TextColumn("Sal.CD", width=58),
                                    "Fin Últ. Tienda": st.column_config.TextColumn("Fin Tda", width=62),
                                    "CD (hs)": st.column_config.TextColumn("CD(h)", width=54),
                                    "Viaje (hs)": st.column_config.TextColumn("Viaje(h)", width=58),
                                    "Tiendas (hs)": st.column_config.TextColumn("Tda(h)", width=56),
                                    "Total (hs)": st.column_config.TextColumn("Tot(h)", width=54),
                                    "Motivo Detectado": st.column_config.TextColumn("Motivo", width=260),
                                },
                            )

                            # Exportación directa disponible desde el ícono de descarga de la tabla
                        else:
                            st.info("No hay jornadas de Rotación 1 que coincidan con los filtros seleccionados.")
                    # 3B. Ranking de Internos con Mayor Rotación 1 en Cercanas
                    st.markdown("#### Ranking de Internos en Cercanas (Rotación 1 vs. Rotación 2)")
                    min_j_r1_rk = st.number_input(
                        "Mínimo de jornadas Cercanas del interno:",
                        min_value=1,
                        max_value=100,
                        value=3,
                        step=1,
                        key="s6_r1_min_j",
                    )
                    rk_r1_int = (
                        j_cerc_sub.groupby(["Operacion", "Interno_Clean"], as_index=False)
                        .agg(
                            Dominio=("Dominio", lambda s: " / ".join(sorted(s.dropna().astype(str).unique()))),
                            Tipo_Camion=("Tipo_Vehiculo", lambda s: s.value_counts().index[0]),
                            Transportista=("Transportista", lambda s: s.value_counts().index[0]),
                            Jornadas_Cerc=("Tipo_Rot", "count"),
                            Rot_1=("Tipo_Rot", lambda s: int((s == "Rotación 1").sum())),
                            Rot_2=("Tipo_Rot", lambda s: int((s == "Rotación 2+").sum())),
                            Con_Margen_1430=("Causa_Rot1", lambda s: int((s == "4. Sub-utilizado con margen (libre <=14:30 hs)").sum())),
                            Med_Salida_CD=("_hr_sal_cd", "median"),
                            Med_Fin_Tienda=("_hr_fin_j", "median"),
                            Med_Jornada_hs=("Duracion_Jornada_hs", "median"),
                            Med_KMS_Dia=("KMS_Dia", "median"),
                        )
                    )
                    rk_r1_int = rk_r1_int[rk_r1_int["Jornadas_Cerc"] >= int(min_j_r1_rk)].copy()
                    if not rk_r1_int.empty:
                        rk_r1_int["CD"] = rk_r1_int["Operacion"].astype(int).astype(str)
                        rk_r1_int["% Rot. 1"] = (rk_r1_int["Rot_1"] / rk_r1_int["Jornadas_Cerc"] * 100).round(1)
                        rk_r1_int["Hora Salida CD (P50)"] = rk_r1_int["Med_Salida_CD"].apply(
                            lambda h: f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}" if pd.notna(h) else "S/D"
                        )
                        rk_r1_int["Hora Libre (P50)"] = rk_r1_int["Med_Fin_Tienda"].apply(
                            lambda h: f"{int(h):02d}:{int(round((h % 1) * 60)) % 60:02d}" if pd.notna(h) else "S/D"
                        )
                        rk_r1_show = (
                            rk_r1_int[
                                [
                                    "CD",
                                    "Interno_Clean",
                                    "Dominio",
                                    "Tipo_Camion",
                                    "Transportista",
                                    "Jornadas_Cerc",
                                    "Rot_1",
                                    "Rot_2",
                                    "% Rot. 1",
                                    "Con_Margen_1430",
                                    "Hora Salida CD (P50)",
                                    "Hora Libre (P50)",
                                    "Med_Jornada_hs",
                                    "Med_KMS_Dia",
                                ]
                            ]
                            .sort_values(["Rot_1", "% Rot. 1"], ascending=[False, False])
                            .rename(
                                columns={
                                    "Interno_Clean": "Interno",
                                    "Tipo_Camion": "Tipo Camión",
                                    "Jornadas_Cerc": "Jorn. Cercana",
                                    "Rot_1": "Rotación 1",
                                    "Rot_2": "Rotación 2",
                                    "Con_Margen_1430": "Libres <=14:30",
                                    "Med_Jornada_hs": "Med. Jornada (hs)",
                                    "Med_KMS_Dia": "Med. KMS",
                                }
                            )
                        )
                        st.dataframe(
                            rk_r1_show,
                            use_container_width=True,
                            hide_index=True,
                            column_config={
                                "% Rot. 1": st.column_config.ProgressColumn("% Rot. 1", format="%.1f%%", min_value=0, max_value=100),
                                "Med. Jornada (hs)": st.column_config.NumberColumn("Med. Jornada (hs)", format="%.2f hs"),
                                "Med. KMS": st.column_config.NumberColumn("Med. KMS", format="%.1f km"),
                            },
                        )

            else:
                st.info("No hay jornadas Cercanas limpias para el filtro seleccionado.")

        st.divider()

        # =====================================================================
        # BLOQUE 7: JORNADAS EXCLUIDAS (FORMATO TRAZABILIDAD COMPLETA + COLUMNA MOTIVO)
        # =====================================================================
        with st.expander(f"🔍 Ver Jornadas Excluidas ({len(jornadas_excl_s6):,}) — Trazabilidad Completa con Motivo", expanded=False):
            st.caption(
                f"Limpieza automática aplicada: estadía en CD **`{_MIN_CD_J6}–{_MAX_CD_J6} min`**, "
                f"duración de viaje **`{_MIN_DUR_V6}–{_MAX_DUR_V6} hs`**, duración de jornada **`{_MIN_DUR_J6}–{_MAX_DUR_J6} hs`**. "
                "Cada jornada excluida se muestra fila por fila (**CD → Tiendas → Retorno**) con la columna **`Motivo`** indicando la causa exacta."
            )
            if not jornadas_excl_s6.empty:
                _jx_base = jornadas_excl_s6.copy()
                _jx_base["CD"] = _jx_base["Operacion"].astype(int).astype(str)
                _jx_base["Fecha"] = _jx_base["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")

                # Filtros para profundizar en el error
                _ex_c0, _ex_c1, _ex_c2, _ex_c3 = st.columns([0.75, 0.75, 1.35, 0.85])
                with _ex_c0:
                    _ex_cd_opts = ["Todos"] + sorted(_jx_base["CD"].unique().tolist())
                    _ex_cd_sel = st.selectbox("CD:", options=_ex_cd_opts, index=0, key="s6_ex_cd")
                with _ex_c1:
                    _ex_cat_opts = ["Todas"] + sorted(_jx_base["Categoria_Jornada"].dropna().astype(str).unique().tolist())
                    _ex_cat_sel = st.selectbox("Categoría:", options=_ex_cat_opts, index=0, key="s6_ex_cat")
                with _ex_c2:
                    _ex_mot_opts = ["Todos"] + sorted(_jx_base["Motivo_Exclusion_Jornada"].dropna().astype(str).unique().tolist())
                    _ex_mot_sel = st.selectbox("Motivo de exclusión:", options=_ex_mot_opts, index=0, key="s6_ex_mot")
                with _ex_c3:
                    _ex_int_opts = ["Todos"] + sorted(_jx_base["Interno"].fillna("S/D").astype(str).unique().tolist())
                    _ex_int_sel = st.selectbox("Interno:", options=_ex_int_opts, index=0, key="s6_ex_int")

                if _ex_cd_sel != "Todos":
                    _jx_base = _jx_base[_jx_base["CD"] == _ex_cd_sel]
                if _ex_cat_sel != "Todas":
                    _jx_base = _jx_base[_jx_base["Categoria_Jornada"].astype(str) == _ex_cat_sel]
                if _ex_mot_sel != "Todos":
                    _jx_base = _jx_base[_jx_base["Motivo_Exclusion_Jornada"].astype(str) == _ex_mot_sel]
                if _ex_int_sel != "Todos":
                    _jx_base = _jx_base[_jx_base["Interno"].fillna("S/D").astype(str) == _ex_int_sel]

                _mot_counts = _jx_base["Motivo_Exclusion_Jornada"].value_counts().reset_index()
                _mot_counts.columns = ["Motivo exacto de exclusión", "Jornadas"]
                _mot_counts["%"] = (_mot_counts["Jornadas"] / max(1, len(_jx_base)) * 100).round(1)
                st.dataframe(
                    _mot_counts,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"%": st.column_config.NumberColumn("%", format="%.1f%%")},
                )

                # Construir tabla estilo "Trazabilidad Completa de la Jornada por Interno" para TODAS las jornadas excluidas filtradas
                # Mapa por viaje individual (Ref_Clean) para no culpar a un viaje OK por el otro viaje de la misma jornada
                _trip_mot_by_ref = {}
                _trip_ok_by_ref = {}
                if not trips_eval_s6.empty:
                    for _rt in trips_eval_s6.itertuples(index=False):
                        _rk = str(getattr(_rt, "Ref_Clean", "")).strip()
                        if not _rk:
                            continue
                        _is_ok_t = bool(getattr(_rt, "Viaje_OK_Real", False))
                        _trip_ok_by_ref[_rk] = _is_ok_t
                        _trip_mot_by_ref[_rk] = str(getattr(_rt, "Motivo_Exclusion_Viaje", "") or "")

                _all_refs_ex = []
                _ref_to_mot = {}
                _ref_to_dj = {}
                for _r_j in _jx_base.itertuples(index=False):
                    _refs_j = [x.strip() for x in str(_r_j.Refs_Viajes_Dia).split("|") if x.strip()]
                    _j_mot = str(_r_j.Motivo_Exclusion_Jornada)
                    _is_dur_j = "Duración de jornada" in _j_mot
                    for _rf in _refs_j:
                        _all_refs_ex.append(_rf)
                        _ref_to_dj[_rf] = _r_j.Duracion_Jornada_hs
                        if len(_refs_j) > 1 and (not _is_dur_j) and _trip_ok_by_ref.get(_rf, False):
                            _ref_to_mot[_rf] = "Afectado por otro viaje de la jornada"
                        else:
                            _tm = _trip_mot_by_ref.get(_rf, "")
                            _ref_to_mot[_rf] = _tm if (_tm and _tm != "OK") else _j_mot
                _all_refs_ex = list(dict.fromkeys(_all_refs_ex))

                _det_ex = data["audit_raw_u"][data["audit_raw_u"]["Ref_Clean"].isin(_all_refs_ex)].copy()
                if not _det_ex.empty:
                    _sial_ex = data.get("sial_lut", pd.DataFrame())
                    if not _sial_ex.empty:
                        _det_ex = _det_ex.merge(
                            _sial_ex[["Ref_Clean", "SIAL_dt_ini", "SIAL_dt_fin", "SIAL_Estadia_min"]],
                            on="Ref_Clean",
                            how="left",
                        )
                    else:
                        _det_ex["SIAL_dt_ini"] = pd.NaT
                        _det_ex["SIAL_dt_fin"] = pd.NaT
                        _det_ex["SIAL_Estadia_min"] = np.nan

                    _is_cd_ex = (_det_ex["Tipo de Zona"] == "CD - Carga") & (_det_ex.get("cd_seq", pd.Series(0, index=_det_ex.index)) == 1)
                    _is_ret_ex = (_det_ex["Tipo de Zona"] == "CD - Carga") & (_det_ex.get("cd_seq", pd.Series(0, index=_det_ex.index)) > 1)
                    _is_tda_ex = ~(_is_cd_ex | _is_ret_ex)
                    _use_sial_ex = _is_cd_ex & _det_ex["SIAL_dt_ini"].notna() & _det_ex["SIAL_dt_fin"].notna()

                    _det_ex["_dt_ini_e"] = pd.to_datetime(np.where(_use_sial_ex, _det_ex["SIAL_dt_ini"], _det_ex["dt_ini_real"]), errors="coerce")
                    _det_ex["_dt_fin_e"] = pd.to_datetime(np.where(_use_sial_ex, _det_ex["SIAL_dt_fin"], _det_ex["dt_fin_real"]), errors="coerce")
                    _det_ex["_est_e"] = np.where(_use_sial_ex, _det_ex["SIAL_Estadia_min"], _det_ex["Tiempo de Estadia"])
                    _det_ex["_fte_e"] = np.where(_use_sial_ex, "SIAL", "UNIGIS")

                    _det_ex["_f_str"] = _det_ex["Fecha_Reparto"].dt.strftime("%d/%m/%y").fillna("")
                    _det_ex["_cd_str"] = _det_ex["Operacion"].astype("Int64").astype(str)
                    _det_ex["_int_str"] = _det_ex["Interno"].fillna("S/D").astype(str).str.strip()
                    _det_ex["_rot_e"] = _det_ex.groupby(["_f_str", "_cd_str", "_int_str"])["Id Viaje"].transform("nunique")

                    _tv_map_ex = dq_trips_filt.set_index("Id Viaje")["Tipo_Viaje"].to_dict() if not dq_trips_filt.empty else {}
                    _det_ex["Tipo de Viaje"] = _det_ex["Id Viaje"].map(_tv_map_ex).fillna("Sin dato")

                    _det_ex["_ord_e"] = np.where(_is_cd_ex, 0, np.where(_is_ret_ex, 2, 1))
                    _det_ex = _det_ex.sort_values(["_int_str", "_f_str", "Ref_Clean", "_ord_e", "_dt_ini_e"], na_position="last").reset_index(drop=True)
                    # RECALCULAR máscaras después del sort/reset_index para evitar desfasaje de filas
                    _is_cd_ex = (_det_ex["Tipo de Zona"] == "CD - Carga") & (_det_ex.get("cd_seq", pd.Series(0, index=_det_ex.index)) == 1)
                    _is_ret_ex = (_det_ex["Tipo de Zona"] == "CD - Carga") & (_det_ex.get("cd_seq", pd.Series(0, index=_det_ex.index)) > 1)
                    _is_tda_ex = ~(_is_cd_ex | _is_ret_ex)

                    _geo_ex = dq_stores_filt[["Tienda_Cod", "Localidad"]].dropna(subset=["Tienda_Cod"]).drop_duplicates("Tienda_Cod").set_index("Tienda_Cod")["Localidad"].to_dict() if not dq_stores_filt.empty else {}
                    _det_ex["Zona"] = np.where(
                        _is_cd_ex,
                        "CD " + _det_ex["_cd_str"],
                        np.where(_is_ret_ex, "Ret. " + _det_ex["_cd_str"], _det_ex["Tienda_Cod"].fillna("").astype(str)),
                    )
                    _det_ex["Localidad"] = np.where(
                        _det_ex["Tipo de Zona"] == "CD - Carga",
                        _det_ex["_cd_str"].map(_CD_LOC_MAP).fillna("None"),
                        _det_ex["Tienda_Cod"].map(_geo_ex).fillna("None"),
                    )

                    _det_ex["Lleg."] = _det_ex["_dt_ini_e"].dt.strftime("%d/%m %H:%M").fillna("None")
                    _det_ex["Sal."] = _det_ex["_dt_fin_e"].dt.strftime("%d/%m %H:%M").fillna("None")
                    if "dt_apertura_puerta" in _det_ex.columns:
                        _det_ex["I.Desc"] = np.where(_is_tda_ex, _det_ex["dt_apertura_puerta"].dt.strftime("%H:%M").fillna("None"), "-")
                    else:
                        _det_ex["I.Desc"] = np.where(_is_tda_ex, "None", "-")
                    if "dt_cierre_puerta" in _det_ex.columns:
                        _det_ex["F.Desc"] = np.where(_is_tda_ex, _det_ex["dt_cierre_puerta"].dt.strftime("%H:%M").fillna("None"), "-")
                    else:
                        _det_ex["F.Desc"] = np.where(_is_tda_ex, "None", "-")

                    _det_ex["Est.(m)"] = pd.to_numeric(_det_ex["_est_e"], errors="coerce").round(0).map(lambda v: f"{int(v)}" if pd.notna(v) else "None")
                    _det_ex["Viaje(m)"] = np.where(_is_cd_ex, "-", pd.to_numeric(_det_ex["Tiempo en Viaje"], errors="coerce").round(0).map(lambda v: f"{int(v)}" if pd.notna(v) else "None"))
                    _det_ex["Kms"] = np.where(_is_cd_ex, "-", pd.to_numeric(_det_ex["KMS Parada_num"], errors="coerce").round(1).map(lambda v: f"{v:.1f}" if pd.notna(v) else "None"))
                    _det_ex["Vel."] = np.where(_is_cd_ex, "-", pd.to_numeric(_det_ex["Velocidad Real Calculada_num"], errors="coerce").round(1).map(lambda v: f"{v:.1f}" if pd.notna(v) else "None"))

                    # D.V. (Duración del Viaje) y D.J. (Duración de Jornada)
                    _dv_span_ex = _det_ex.groupby("Ref_Clean").agg(_v_ini=("_dt_ini_e", "min"), _v_fin=("_dt_fin_e", "max"))
                    _dv_hs_ex = ((_dv_span_ex["_v_fin"] - _dv_span_ex["_v_ini"]).dt.total_seconds() / 3600.0).round(1)
                    _det_ex["D.V."] = _det_ex["Ref_Clean"].map(_dv_hs_ex).map(lambda v: f"{v:.1f}h" if pd.notna(v) else "None")
                    _det_ex["D.J."] = _det_ex["Ref_Clean"].map(_ref_to_dj).map(lambda v: f"{v:.1f}h" if pd.notna(v) else "None")
                    _det_ex["Motivo"] = _det_ex["Ref_Clean"].map(_ref_to_mot).fillna("-")

                    st.caption(
                        f"Mostrando **{len(_det_ex):,}** filas (**{len(_jx_base):,}** jornadas excluidas). "
                        "🟦 **Bandas celeste/blanco** agrupan las filas de cada viaje (`Ref.`) y las **celdas en rojo** marcan el dato puntual que disparó la exclusión."
                    )
                    _df_ex_show = _det_ex.head(2000)[[
                        "_f_str", "_int_str", "Dominio", "Ref_Clean", "_rot_e", "Tipo de Viaje",
                        "Zona", "Localidad", "Lleg.", "I.Desc", "F.Desc", "Sal.",
                        "Est.(m)", "Viaje(m)", "Kms", "Vel.", "D.V.", "D.J.", "_fte_e", "Motivo"
                    ]].rename(columns={
                        "_f_str": "Fecha",
                        "_int_str": "Int.",
                        "Dominio": "Dom.",
                        "Ref_Clean": "Ref.",
                        "_rot_e": "Rot.",
                        "_fte_e": "Fte.",
                    }).reset_index(drop=True)

                    _refs_unique_ex = _df_ex_show["Ref."].drop_duplicates().tolist()
                    _ref_color_idx = {r: (idx % 2) for idx, r in enumerate(_refs_unique_ex)}
                    _min_by_tv = {"1 tienda": 15.0, "2 tiendas": 10.0, "3 tiendas": 7.0}

                    def _style_excl_rows(row):
                        bg_trip = "#e8f4fd" if _ref_color_idx.get(row["Ref."], 0) == 1 else "#ffffff"
                        styles = [f"background-color: {bg_trip}; color: #0f172a;"] * len(row)
                        red_style = "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
                        zona_s = str(row["Zona"])
                        is_cd = zona_s.startswith("CD ")
                        is_ret = zona_s.startswith("Ret.")
                        mot_s = str(row["Motivo"])
                        est_s = str(row["Est.(m)"])
                        # Marcar en rojo Est.(m) fuera de rango o faltante en CD/Tienda
                        if not is_ret:
                            if est_s in ("None", "", "nan"):
                                if is_cd and "Sin dato CD" in mot_s:
                                    styles[row.index.get_loc("Lleg.")] = red_style
                                    styles[row.index.get_loc("Sal.")] = red_style
                                    styles[row.index.get_loc("Est.(m)")] = red_style
                                elif (not is_cd) and ("sin GPS" in mot_s):
                                    styles[row.index.get_loc("Lleg.")] = red_style
                                    styles[row.index.get_loc("Sal.")] = red_style
                                    styles[row.index.get_loc("Est.(m)")] = red_style
                            else:
                                try:
                                    est_v = float(est_s)
                                    if is_cd and (est_v < float(_MIN_CD_J6) or est_v > float(_MAX_CD_J6)):
                                        styles[row.index.get_loc("Est.(m)")] = red_style
                                    elif not is_cd:
                                        _tv_r = str(row["Tipo de Viaje"])
                                        _min_t = _min_by_tv.get(_tv_r, 5.0)
                                        if est_v < _min_t or est_v > 600.0:
                                            styles[row.index.get_loc("Est.(m)")] = red_style
                                except Exception:
                                    pass
                        # Marcar D.V. o D.J. si están fuera de rango
                        if "Duración viaje" in mot_s:
                            styles[row.index.get_loc("D.V.")] = red_style
                        if "Duración jornada" in mot_s:
                            styles[row.index.get_loc("D.J.")] = red_style
                        if "Solapamiento" in mot_s:
                            styles[row.index.get_loc("Motivo")] = red_style
                        if "Afectado por otro viaje" in mot_s:
                            styles[row.index.get_loc("Motivo")] = "background-color: #fef3c7; color: #92400e; font-weight: 600;"
                        return styles

                    st.dataframe(
                        _df_ex_show.style.apply(_style_excl_rows, axis=1),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No se encontraron registros de detalle para las jornadas excluidas filtradas.")
            else:
                st.info("No hay jornadas excluidas para los filtros activos.")

    _render_tab6_jornadas_rotacion_fragment()

# =============================================================================
# SOLAPA 7: AUDITORÍA DIARIA Y CONTROL ESTADÍSTICO DE DATOS (MULTI-DOMINIO)
# =============================================================================
@st.cache_data(show_spinner=False, max_entries=8)
def _build_daily_audit_df_cached(df_day_u: pd.DataFrame) -> pd.DataFrame:
    if df_day_u.empty:
        return pd.DataFrame()

    df_d = df_day_u.copy()
    df_d["_orig_idx"] = np.arange(len(df_d))

    # Contexto a nivel Id Viaje para cruzar reglas de congruencia
    st_mask = df_d["Tipo de Zona"].isin(["Tienda", "Sin zona"])
    st_vis_cnt = df_d[st_mask].groupby("Id Viaje")["visita_efectiva"].sum().to_dict()
    st_plan_cnt = df_d[st_mask].groupby("Id Viaje").size().to_dict()
    st_min_ini = df_d[st_mask].groupby("Id Viaje")["dt_ini_real"].min().to_dict()
    kms_par_sum_map = df_d[st_mask].groupby("Id Viaje")["KMS Parada_num"].sum().to_dict()

    cd1_mask = (df_d["Tipo de Zona"] == "CD - Carga") & (df_d["cd_seq"] == 1)
    cd1_ini_map = df_d[cd1_mask].set_index("Id Viaje")["dt_ini_real"].to_dict()
    cd1_ord_map = df_d[cd1_mask].set_index("Id Viaje")["Orden Visita Zona"].to_dict()

    # Orden cronologico dentro de cada viaje
    df_d = df_d.sort_values(["Id Viaje", "_orig_idx"]).reset_index(drop=True)
    df_d["_prev_fin"] = df_d.groupby("Id Viaje")["dt_fin_real"].shift(1)
    df_d["_prev_zona"] = df_d.groupby("Id Viaje")["Tipo de Zona"].shift(1)

    (
        estados,
        cant_inc_l,
        dominios_l,
        hallazgos_ppal_l,
        todos_hallazgos_l,
        detalles_l,
        sev_l,
        sin_puerta_l,
    ) = ([], [], [], [], [], [], [], [])

    for r in df_d.to_dict(orient="records"):
        vid = r.get("Id Viaje")
        tz = str(r.get("Tipo de Zona") or "")
        cd_seq = int(r.get("cd_seq") or 0)
        ref_val = bool(r.get("ref_valida", True))
        al_dup = bool(r.get("Alerta_Duplicado", False))
        vis_ok = bool(r.get("visita_efectiva", False))
        obs_no_vis = bool(r.get("obs_no_visitada", False))
        obs_sin_c = bool(r.get("obs_sin_coord", False))
        obs_gps = bool(r.get("obs_perdida_gps", False))
        obs_act = bool(r.get("obs_act_tarde", False))
        obs_err = bool(r.get("obs_err_fin", False))
        cat_v = str(r.get("Categoria") or "Cercana")
        t_cod = str(r.get("Tienda_Cod") or "")

        dt_ini = r.get("dt_ini_real", pd.NaT)
        dt_fin = r.get("dt_fin_real", pd.NaT)
        prev_fin = r.get("_prev_fin", pd.NaT)
        prev_zona = str(r.get("_prev_zona") or "")
        est_min = r.get("Tiempo de Estadia", np.nan)
        cant_vis = r.get("Cantidad Visitas", np.nan)
        tv_min = r.get("Tiempo en Viaje", np.nan)
        kms_p = r.get("KMS Parada_num", np.nan)
        kms_tot_v = r.get("KMS Total Viaje_num", np.nan)
        ord_z = r.get("Orden Visita Zona", np.nan)
        dist_act = r.get("Dist_Activacion_km", np.nan)
        dt_ap = r.get("dt_apertura_puerta", pd.NaT)
        dt_ci = r.get("dt_cierre_puerta", pd.NaT)
        min_puerta = r.get("Minutos Apertura y Cierre_num", np.nan)
        bultos_n = r.get("Total Bultos_num", np.nan)

        v_vis_trip = int(st_vis_cnt.get(vid, 0))
        v_plan_trip = int(st_plan_cnt.get(vid, 0))
        v_st_min_ini = st_min_ini.get(vid, pd.NaT)
        v_cd1_ini = cd1_ini_map.get(vid, pd.NaT)
        v_cd1_ord = cd1_ord_map.get(vid, np.nan)
        v_kms_par_sum = float(kms_par_sum_map.get(vid, 0.0) or 0.0)

        # Lista de tuplas: (severidad, dominio, incidencia_estandar, detalle)
        inc_items = []
        is_sin_puerta = False

        def _add_inc(sev_i: int, dom_i: str, tag_i: str, det_i: str):
            inc_items.append((sev_i, dom_i, tag_i, det_i))

        # --- DOMINIO 1: INTERFAZ Y REFERENCIAS ---
        if not ref_val:
            _add_inc(
                2,
                "Interfaz/Ref",
                "Ref Externa Inválida",
                f"Ref '{r.get('Ref Externa Viaje')}' no respeta formato Operación - Contador",
            )
        elif al_dup:
            _add_inc(
                1,
                "Interfaz/Ref",
                "Ref Externa Duplicada",
                "Misma Ref Externa asignada a más de 1 Id Viaje",
            )

        if tz in ("Tienda", "Sin zona") and (pd.isna(bultos_n) or float(bultos_n) <= 0):
            _add_inc(
                1,
                "Interfaz/Ref",
                "Tienda Sin Bultos (0)",
                f"Tienda {t_cod} planificada sin bultos informados en UNIGIS",
            )

        # --- FILA RETORNO CD (cd_seq > 1): informativo / no bloqueante del viaje ---
        if tz == "CD - Carga" and cd_seq > 1:
            t_ret = r.get("Tiempo Retorno", np.nan)
            k_ret = r.get("KMS Retorno_num", np.nan)
            if obs_err:
                _add_inc(
                    1,
                    "Interfaz/Ref",
                    "Error en Finalización",
                    "Viaje cerró con Error en finalización al retornar al CD (no excluye el viaje)",
                )
            elif pd.isna(t_ret) or pd.isna(k_ret):
                _add_inc(
                    1,
                    "Tiempos/Vel",
                    "Sin Dato Retorno ('...')",
                    "Fila retorno CD sin Tiempo/KMS Retorno (informativo, no excluye el viaje)",
                )
            elif t_ret > 0 and k_ret >= 0.5:
                vel_ret = k_ret / (t_ret / 60.0)
                max_r_lim = 720.0 if cat_v == "Lejana" else 360.0
                if t_ret > max_r_lim:
                    _add_inc(
                        1,
                        "Tiempos/Vel",
                        "Retorno Excesivo",
                        f"Tiempo retorno de {int(t_ret)} min ({t_ret/60:.1f} hs) supera tope {cat_v}",
                    )
                if vel_ret > 120.0 or vel_ret < 3.0:
                    _add_inc(
                        1,
                        "Tiempos/Vel",
                        "Velocidad Retorno Irreal",
                        f"Retorno de {k_ret:.1f} km en {int(t_ret)} min = {vel_ret:.1f} km/h",
                    )
        else:
            # --- DOMINIO 2: CD ORIGEN (1a fila CD - Carga) ---
            if tz == "CD - Carga" and cd_seq == 1:
                if v_vis_trip == 0 and pd.isna(dt_ini):
                    # Viaje Ciego: se contabiliza solo en GPS/Geocerca para NO duplicar con Sin Estadia CD Origen
                    _add_inc(
                        2,
                        "GPS/Geocerca",
                        "Viaje Ciego (0% GPS)",
                        "Sin señal GPS en CD ni en ninguna tienda del viaje",
                    )
                elif pd.notna(dt_ini) and pd.notna(v_st_min_ini) and (
                    (pd.notna(ord_z) and float(ord_z) > 1.0) or (dt_ini > v_st_min_ini)
                ):
                    ord_str = f"Orden Zona {int(ord_z)}" if pd.notna(ord_z) else "posterior"
                    _add_inc(
                        2,
                        "Secuencia",
                        "Orden Invertido (Tienda antes de CD)",
                        f"CD registrado con {ord_str} ({dt_ini.strftime('%H:%M')}) después de visitar tiendas ({v_st_min_ini.strftime('%H:%M')})",
                    )
                elif pd.isna(dt_ini) or pd.isna(est_min):
                    # El camion SI tuvo GPS en tiendas (v_vis_trip > 0), pero falto solo el registro en CD Origen
                    d_str = f" (activado a {dist_act:.1f} km del CD)" if pd.notna(dist_act) else ""
                    _add_inc(
                        2,
                        "Estadías",
                        "Sin Estadía CD Origen",
                        f"Marcó GPS en {v_vis_trip}/{v_plan_trip} tiendas pero faltó entrada/salida en CD Origen{d_str}",
                    )
                else:
                    if est_min < 10.0:
                        _add_inc(
                            1,
                            "Estadías",
                            "Estadía CD Muy Corta (<10m)",
                            f"Estadía en CD de solo {int(est_min)} min",
                        )
                    elif est_min > 180.0:
                        _add_inc(
                            2,
                            "Estadías",
                            "Estadía CD Excesiva (>3 hs)",
                            f"Estadía en CD de {int(est_min)} min ({est_min/60:.1f} hs — posible guarda en predio)",
                        )

                if pd.isna(kms_tot_v) or float(kms_tot_v) <= 0:
                    _add_inc(
                        1,
                        "Tiempos/Vel",
                        "Viaje Sin KMS Totales",
                        "KMS Total Viaje = 0 o nulo",
                    )
                elif v_kms_par_sum > float(kms_tot_v) + 5.0:
                    _add_inc(
                        1,
                        "Tiempos/Vel",
                        "Inconsistencia KMS Paradas > Total",
                        f"Suma KMS Paradas ({v_kms_par_sum:.1f} km) supera KMS Total ({float(kms_tot_v):.1f} km)",
                    )

            # --- PARADAS EN TIENDA ---
            if tz in ("Tienda", "Sin zona"):
                if obs_sin_c or tz == "Sin zona":
                    _add_inc(
                        2,
                        "GPS/Geocerca",
                        "Tienda Sin Coordenadas",
                        f"Tienda {t_cod} sin coordenadas geográficas en UNIGIS",
                    )
                elif obs_no_vis and v_vis_trip == 0:
                    _add_inc(
                        2,
                        "GPS/Geocerca",
                        "Viaje Ciego (0% GPS)",
                        f"Tienda {t_cod} sin visita porque todo el viaje (0/{v_plan_trip}) estuvo ciego",
                    )
                elif obs_no_vis and v_vis_trip > 0:
                    act_note = " (con Activación Tarde)" if obs_act else ""
                    _add_inc(
                        2,
                        "GPS/Geocerca",
                        "Falla Geozona Tienda",
                        f"Tienda {t_cod} 'No visitada' pero el camión marcó {v_vis_trip}/{v_plan_trip} tiendas{act_note}",
                    )
                elif vis_ok:
                    # --- DOMINIO 3: SECUENCIA Y HORARIOS ---
                    if pd.notna(dt_ini) and pd.notna(v_cd1_ini) and (
                        (pd.notna(v_cd1_ord) and float(v_cd1_ord) > 1.0) or (dt_ini < v_cd1_ini)
                    ):
                        _add_inc(
                            2,
                            "Secuencia",
                            "Orden Invertido (Tienda antes de CD)",
                            f"Tienda {t_cod} ({dt_ini.strftime('%H:%M')}) registrada antes que el CD ({v_cd1_ini.strftime('%H:%M')})",
                        )

                    if pd.notna(dt_ini) and pd.notna(dt_fin) and dt_fin < dt_ini:
                        _add_inc(
                            2,
                            "Secuencia",
                            "Salida Anterior a Entrada",
                            f"Salida ({dt_fin.strftime('%H:%M')}) anterior a llegada ({dt_ini.strftime('%H:%M')})",
                        )

                    if (
                        prev_zona in ("Tienda", "Sin zona")
                        and pd.notna(dt_ini)
                        and pd.notna(prev_fin)
                        and (dt_ini < prev_fin - pd.Timedelta(minutes=1))
                    ):
                        _add_inc(
                            2,
                            "Secuencia",
                            "Solapamiento Horario",
                            f"Llegada ({dt_ini.strftime('%H:%M')}) anterior a salida de tienda previa ({prev_fin.strftime('%H:%M')})",
                        )

                    # --- DOMINIO 4: ESTADÍAS Y RE-ENTRADAS ---
                    max_lim = 360.0 if cat_v == "Lejana" else 240.0
                    min_lim = 15.0 if v_plan_trip == 1 else (10.0 if v_plan_trip == 2 else 5.0)
                    if pd.isna(est_min) or est_min < min_lim:
                        val_e = f"{int(est_min)} min" if pd.notna(est_min) else "vacía"
                        _add_inc(
                            2,
                            "Estadías",
                            "Estadía Tienda Muy Corta / Vacía",
                            f"Estadía en Tienda {t_cod} de {val_e} (piso esperado {int(min_lim)}m para {v_plan_trip} tienda/s)",
                        )
                    elif est_min > max_lim:
                        _add_inc(
                            2,
                            "Estadías",
                            "Estadía Tienda Excesiva",
                            f"Estadía de {int(est_min)} min ({est_min/60:.1f} hs) supera tope {cat_v} ({int(max_lim)} min)",
                        )

                    if pd.notna(cant_vis) and float(cant_vis) > 1.0:
                        _add_inc(
                            1,
                            "GPS/Geocerca",
                            "Re-entrada a Geocerca (>1 visita)",
                            f"Registró {int(cant_vis)} entradas/salidas en Tienda {t_cod}",
                        )

                    # --- DOMINIO 5: TIEMPOS EN VIAJE, VELOCIDADES Y SENSOR PUERTA ---
                    if pd.notna(kms_p) and kms_p >= 1.0 and (pd.isna(tv_min) or tv_min <= 0):
                        _add_inc(
                            1,
                            "Tiempos/Vel",
                            "KMS > 0 Sin Tiempo en Viaje",
                            f"Recorrió {kms_p:.1f} km hacia Tienda {t_cod} con Tiempo en Viaje = 0",
                        )
                    elif pd.notna(tv_min) and tv_min > 5.0 and (pd.isna(kms_p) or kms_p == 0):
                        _add_inc(
                            1,
                            "Tiempos/Vel",
                            "Tiempo > 0 Sin KMS Parada",
                            f"Tiempo en Viaje de {int(tv_min)} min con KMS Parada = 0",
                        )
                    elif pd.notna(tv_min) and tv_min > 0 and pd.notna(kms_p) and kms_p >= 0.5:
                        vel_t = kms_p / (tv_min / 60.0)
                        if vel_t > 120.0:
                            _add_inc(
                                2,
                                "Tiempos/Vel",
                                "Velocidad Irreal (>120 km/h)",
                                f"Tramo de {kms_p:.1f} km en {int(tv_min)} min = {vel_t:.1f} km/h (salto GPS)",
                            )
                        elif vel_t < 3.0:
                            _add_inc(
                                1,
                                "Tiempos/Vel",
                                "Velocidad Muy Baja (<3 km/h)",
                                f"Tramo de {kms_p:.1f} km en {int(tv_min)} min = {vel_t:.1f} km/h (detención en ruta)",
                            )

                    # Sensor de puerta trasera: medir tanto FALTANTE como ANOMALIAS
                    if pd.isna(dt_ap) or pd.isna(dt_ci):
                        is_sin_puerta = True
                        _add_inc(
                            1,
                            "Sensor Puerta",
                            "Sin Dato Sensor Puerta",
                            f"Tienda {t_cod} visitada sin evento de apertura/cierre de puerta trasera",
                        )
                    else:
                        if dt_ci < dt_ap:
                            _add_inc(
                                1,
                                "Sensor Puerta",
                                "Puerta Cierre < Apertura",
                                "Timestamp de cierre de puerta anterior al de apertura",
                            )
                        elif pd.notna(min_puerta) and pd.notna(est_min) and min_puerta > est_min + 2.0:
                            _add_inc(
                                1,
                                "Sensor Puerta",
                                "Puerta Abierta > Estadía",
                                f"Puerta abierta {int(min_puerta)} min vs. Estadía en tienda de {int(est_min)} min",
                            )
                        elif pd.notna(dt_ini) and dt_ap < dt_ini - pd.Timedelta(minutes=2):
                            _add_inc(
                                1,
                                "Sensor Puerta",
                                "Apertura Puerta Antes de Llegar",
                                f"Puerta abierta ({dt_ap.strftime('%H:%M')}) antes de entrar a geocerca ({dt_ini.strftime('%H:%M')})",
                            )

            # Etiquetas globales UNIGIS
            existing_tags = {x[2] for x in inc_items}
            if obs_err and "Error en Finalización" not in existing_tags:
                _add_inc(
                    1,
                    "Interfaz/Ref",
                    "Error en Finalización",
                    "UNIGIS reportó Error en finalización al cerrar el viaje (no excluye el viaje)",
                )
            if obs_act and not any("Activación" in t or "Orden Invertido" in t or "Sin Estadía CD" in t for t in existing_tags):
                d_a = f" ({dist_act:.1f} km del CD)" if pd.notna(dist_act) else ""
                _add_inc(
                    1,
                    "Interfaz/Ref",
                    "Activación Tarde (>5 km)",
                    f"Viaje activado fuera del radio del CD{d_a}",
                )
            if obs_gps and not any("GPS" in t or "Viaje Ciego" in t for t in existing_tags):
                _add_inc(
                    1,
                    "GPS/Geocerca",
                    "Pérdida Parcial de GPS",
                    "Cortes intermitentes de reporte GPS durante el recorrido",
                )

        sin_puerta_l.append(is_sin_puerta)
        if not inc_items:
            estados.append("✅ OK")
            cant_inc_l.append(0)
            dominios_l.append("OK")
            hallazgos_ppal_l.append("Congruente (OK)")
            todos_hallazgos_l.append("Congruente (OK)")
            detalles_l.append("Datos consistentes en secuencia, tiempos, velocidades y GPS")
            sev_l.append(0)
        else:
            inc_items.sort(key=lambda x: -x[0])
            max_s = inc_items[0][0]
            estados.append("🚨 Incongruencia" if max_s == 2 else "⚠️ Advertencia")
            cant_inc_l.append(len(inc_items))
            dominios_l.append(" + ".join(dict.fromkeys([x[1] for x in inc_items])))
            hallazgos_ppal_l.append(inc_items[0][2])
            todos_hallazgos_l.append(" | ".join(dict.fromkeys([x[2] for x in inc_items])))
            detalles_l.append(" | ".join(dict.fromkeys([x[3] for x in inc_items])))
            sev_l.append(max_s)

    df_d["Estado_Auditoria"] = estados
    df_d["Cant_Incidencias"] = cant_inc_l
    df_d["Dominios_Afectados"] = dominios_l
    df_d["Hallazgo_Principal"] = hallazgos_ppal_l
    df_d["Todos_Los_Hallazgos"] = todos_hallazgos_l
    df_d["Detalle_Congruencia"] = detalles_l
    df_d["_sev"] = sev_l
    df_d["_sin_puerta"] = sin_puerta_l
    return df_d


with tab7:
    @_ui_fragment
    def _render_tab7_auditoria_diaria_fragment():
        st.subheader("Auditoría Diaria y Control Estadístico de Datos")
        st.caption(
            "Control de calidad de extremo a extremo (de lo **macro WMS -> TMS** al **detalle operativo por viaje y parada**). "
            "Los datos de **retorno al CD** y **sensor de puerta** se auditan en su indicador, pero **no invalidan** un viaje con CD Origen y tiendas OK."
        )

        audit_u_all = data.get("audit_raw_u", pd.DataFrame())
        if audit_u_all.empty:
            st.warning("No hay registros de UNIGIS disponibles para auditar.")
            return

        avail_dates = sorted(audit_u_all["Fecha_Reparto"].dropna().dt.date.unique().tolist())
        if not avail_dates:
            st.warning("No se encontraron fechas válidas en el reporte.")
            return

        default_audit_date = avail_dates[-2] if len(avail_dates) >= 2 else avail_dates[-1]
        if "s7_audit_date" not in st.session_state or st.session_state["s7_audit_date"] not in avail_dates:
            st.session_state["s7_audit_date"] = default_audit_date

        nav_c1, nav_c2, nav_c3, nav_c4 = st.columns([0.65, 1.15, 0.65, 1.55])
        cur_idx = avail_dates.index(st.session_state["s7_audit_date"])
        with nav_c1:
            st.write("")
            if st.button("◀ Día anterior", disabled=(cur_idx <= 0), use_container_width=True, key="s7_prev_day"):
                st.session_state["s7_audit_date"] = avail_dates[cur_idx - 1]
                st.rerun()
        with nav_c2:
            sel_date_s7 = st.date_input(
                "Fecha Reparto a Auditar:",
                value=st.session_state["s7_audit_date"],
                min_value=avail_dates[0],
                max_value=avail_dates[-1],
                key="s7_date_picker",
            )
            if sel_date_s7 != st.session_state["s7_audit_date"]:
                st.session_state["s7_audit_date"] = sel_date_s7
        with nav_c3:
            st.write("")
            if st.button("Día siguiente ▶", disabled=(cur_idx >= len(avail_dates) - 1), use_container_width=True, key="s7_next_day"):
                st.session_state["s7_audit_date"] = avail_dates[cur_idx + 1]
                st.rerun()
        with nav_c4:
            st.write("")
            dia_sem_lbl = dias_es.get(pd.Timestamp(st.session_state["s7_audit_date"]).dayofweek, "")
            st.info(f"📅 Auditando jornada: **{dia_sem_lbl} {pd.Timestamp(st.session_state['s7_audit_date']).strftime('%d/%m/%Y')}**")

        target_ts_s7 = pd.Timestamp(st.session_state["s7_audit_date"])
        df_day_raw = audit_u_all[audit_u_all["Fecha_Reparto"].dt.floor("D") == target_ts_s7].copy()

        if df_day_raw.empty:
            st.warning(f"No hay viajes registrados en UNIGIS para el {target_ts_s7.strftime('%d/%m/%Y')}.")
            return

        df_day_audited = _build_daily_audit_df_cached(df_day_raw)

        # Filtros operativos (CD, Categoría, Dominio de Control, Interno, Tienda, Severidad)
        f7_1, f7_2, f7_3, f7_4, f7_5, f7_6 = st.columns([0.75, 0.85, 1.0, 0.9, 0.9, 1.15])
        cds_s7_opts = ["Todos"] + sorted(df_day_audited["Operacion"].dropna().astype(int).astype(str).unique().tolist())
        dom_ctrl_opts = ["Todos", "GPS/Geocerca", "Estadías", "Secuencia", "Tiempos/Vel", "Sensor Puerta", "Interfaz/Ref"]
        internos_s7_opts = ["Todos"] + sorted(
            df_day_audited["Interno"].dropna().astype(str).unique().tolist(),
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        tiendas_s7_opts = ["Todas"] + sorted(
            [t for t in df_day_audited["Tienda_Cod"].dropna().astype(str).unique().tolist() if t and t != "nan"],
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        with f7_1:
            cd_s7_sel = st.selectbox("CD:", options=cds_s7_opts, index=0, key="s7_cd_sel")
        with f7_2:
            cat_s7_sel = st.selectbox("Categoría:", options=["Todas", "Cercana", "Lejana"], index=0, key="s7_cat_sel")
        with f7_3:
            dom_s7_sel = st.selectbox("Dominio Control:", options=dom_ctrl_opts, index=0, key="s7_dom_sel")
        with f7_4:
            int_s7_sel = st.selectbox("Interno:", options=internos_s7_opts, index=0, key="s7_int_sel")
        with f7_5:
            tda_s7_sel = st.selectbox("Tienda:", options=tiendas_s7_opts, index=0, key="s7_tda_sel")
        with f7_6:
            est_s7_sel = st.selectbox(
                "Severidad:",
                options=["Todos los registros", "Solo Incongruencias / Advertencias", "🚨 Solo Incongruencias Críticas", "✅ Solo Congruentes (OK)"],
                index=0,
                key="s7_est_sel",
            )

        df_s7_view = df_day_audited.copy()
        if cd_s7_sel != "Todos":
            df_s7_view = df_s7_view[df_s7_view["Operacion"].astype(int).astype(str) == str(cd_s7_sel)].copy()
        if cat_s7_sel != "Todas":
            df_s7_view = df_s7_view[df_s7_view["Categoria"].fillna("Sin dato").astype(str) == cat_s7_sel].copy()
        if dom_s7_sel != "Todos":
            vids_dom = set(df_s7_view[df_s7_view["Dominios_Afectados"].str.contains(dom_s7_sel, regex=False, na=False)]["Id Viaje"].unique())
            df_s7_view = df_s7_view[df_s7_view["Id Viaje"].isin(vids_dom)].copy()
        if int_s7_sel != "Todos":
            df_s7_view = df_s7_view[df_s7_view["Interno"].astype(str) == str(int_s7_sel)].copy()
        if tda_s7_sel != "Todas":
            vids_with_tda = set(df_s7_view[df_s7_view["Tienda_Cod"].astype(str) == str(tda_s7_sel)]["Id Viaje"].unique())
            df_s7_view = df_s7_view[df_s7_view["Id Viaje"].isin(vids_with_tda)].copy()

        wms_gap_day = master[
            (master["_merge"] == "left_only")
            & (master["Fecha_Base"].dt.floor("D") == target_ts_s7)
        ].copy()
        if cd_s7_sel != "Todos":
            wms_gap_day = wms_gap_day[wms_gap_day["Operacion"].astype(int).astype(str) == str(cd_s7_sel)].copy()

        # =========================================================================
        # KPIs EJECUTIVOS ORDENADOS DE LO MACRO AL DETALLE OPERATIVO
        # =========================================================================
        # 0. Cruce informativo con SIAL para identificar viajes con Estadía CD recuperada
        _sial_lut_s7 = data.get("sial_lut", pd.DataFrame(columns=["Ref_Clean", "SIAL_Estadia_min"]))
        if not _sial_lut_s7.empty and "Ref_Clean" in df_s7_view.columns:
            _sial_valid_refs_s7 = set(
                _sial_lut_s7[
                    _sial_lut_s7["SIAL_Estadia_min"].notna()
                    & (_sial_lut_s7["SIAL_Estadia_min"] >= 15.0)
                    & (_sial_lut_s7["SIAL_Estadia_min"] <= 480.0)
                ]["Ref_Clean"].dropna().astype(str).unique().tolist()
            )
        else:
            _sial_valid_refs_s7 = set()

        _sin_cd_mask_s7 = df_s7_view["Todos_Los_Hallazgos"].str.contains("Sin Estadía CD", na=False)
        _has_sial_s7 = df_s7_view["Ref_Clean"].fillna("").astype(str).isin(_sial_valid_refs_s7)
        df_s7_view = df_s7_view.copy()
        df_s7_view["Fuente_CD"] = np.where(
            _has_sial_s7,
            "SIAL",
            np.where(_sin_cd_mask_s7, "Sin dato", "UNIGIS"),
        )
        _sial_rec_trips_set = set(df_s7_view[_sin_cd_mask_s7 & _has_sial_s7]["Id Viaje"].unique())
        sial_rec_trips_cnt = int(len(_sial_rec_trips_set))
        sial_rec_int_cnt = int(df_s7_view[df_s7_view["Id Viaje"].isin(_sial_rec_trips_set)]["Interno"].nunique()) if sial_rec_trips_cnt > 0 else 0

        # 1. Macro: Contadores WMS Faltantes en TMS
        wms_faltantes_d = int(len(wms_gap_day))
        tda_wms_falt_d = int(wms_gap_day["Tiendas_WMS"].sum()) if not wms_gap_day.empty else 0

        # 2. Viajes TMS Limpios (Partición MECE que suma exactamente 100% de tot_trips_d)
        tot_trips_d = int(df_s7_view["Id Viaje"].nunique())
        crit_trips_set = set(df_s7_view[df_s7_view["_sev"] == 2]["Id Viaje"].unique())
        warn_only_trips_set = set(df_s7_view[df_s7_view["_sev"] == 1]["Id Viaje"].unique()) - crit_trips_set
        pure_ok_trips_cnt = max(0, tot_trips_d - len(crit_trips_set) - len(warn_only_trips_set))
        clean_trips_cnt = pure_ok_trips_cnt + len(warn_only_trips_set)
        pct_clean_trips_d = (clean_trips_cnt / tot_trips_d * 100) if tot_trips_d > 0 else 0.0

        # 3. Viajes Ciegos / Fallas Geozona
        trips_ciegos_d = int(df_s7_view[df_s7_view["Todos_Los_Hallazgos"].str.contains("Viaje Ciego", na=False)]["Id Viaje"].nunique())
        paradas_geo_d = int(df_s7_view["Todos_Los_Hallazgos"].str.contains("Falla Geozona|Sin Coordenadas", na=False).sum())

        # 4. Estadías y Secuencia (sin duplicar Viajes Ciegos)
        h_all_s = df_s7_view["Todos_Los_Hallazgos"]
        n_inv_ord = int(h_all_s.str.contains("Orden Invertido", na=False).sum())
        n_sin_cd = int(h_all_s.str.contains("Sin Estadía CD", na=False).sum())
        n_est_tda = int(h_all_s.str.contains("Estadía Tienda|Estadía CD Muy Corta|Estadía CD Excesiva", na=False).sum())
        n_sol_sal = int(h_all_s.str.contains("Solapamiento|Salida Anterior", na=False).sum())
        est_sec_d = int(df_s7_view["Dominios_Afectados"].str.contains("Estadías|Secuencia", na=False).sum())

        # 5. Velocidades, Retorno y Sensor Puerta (Cobertura + Anomalías exactas)
        st_vis_day = df_s7_view[df_s7_view["Tipo de Zona"].isin(["Tienda", "Sin zona"]) & df_s7_view["visita_efectiva"]]
        tot_vis_day_cnt = int(len(st_vis_day))
        sin_pta_cnt = int(st_vis_day["_sin_puerta"].sum()) if tot_vis_day_cnt > 0 else 0
        con_pta_cnt = max(0, tot_vis_day_cnt - sin_pta_cnt)
        pct_cob_pta_d = (con_pta_cnt / tot_vis_day_cnt * 100) if tot_vis_day_cnt > 0 else 0.0

        n_vel_anom = int(h_all_s.str.contains("Velocidad Irreal|Velocidad Muy Baja|KMS > 0|Tiempo > 0|Sin KMS|Inconsistencia KMS", na=False).sum())
        n_ret_anom = int(h_all_s.str.contains("Retorno", na=False).sum())
        n_pta_anom = int(h_all_s.str.contains("Puerta Cierre|Puerta Abierta|Apertura Puerta", na=False).sum())
        vel_ret_pta_anom_tot = n_vel_anom + n_ret_anom + n_pta_anom

        s7_k1, s7_k2, s7_k3, s7_k4, s7_k5 = st.columns([1.05, 1.25, 1.05, 1.20, 1.25])
        with s7_k1:
            st.markdown(
                _kpi_card_html(
                    "1. Contadores WMS Faltantes",
                    _fmt_int(wms_faltantes_d),
                    f"{_fmt_int(tda_wms_falt_d)} tiendas despachadas sin TMS",
                    "#dc2626" if wms_faltantes_d > 0 else "#16a34a",
                    "En AMREPA pero no ingresaron a UNIGIS",
                ),
                unsafe_allow_html=True,
            )
        with s7_k2:
            _sial_line_k2 = (
                f"<b>{_fmt_int(pure_ok_trips_cnt)}</b> 100% OK + <b>{_fmt_int(len(warn_only_trips_set))}</b> c/ adv. | <b>{_fmt_int(len(crit_trips_set))}</b> crítica"
                + (f"<br><span style='color:#16a34a; font-weight:700;'>+{_fmt_int(sial_rec_trips_cnt)} recuperados por SIAL</span>" if sial_rec_trips_cnt > 0 else "")
            )
            st.markdown(
                _kpi_card_html(
                    "2. Viajes TMS Limpios (Base OK)",
                    f"{_fmt_int(clean_trips_cnt)} / {_fmt_int(tot_trips_d)}",
                    f"{_fmt_pct(pct_clean_trips_d)} aptos para estadística",
                    "#16a34a" if pct_clean_trips_d >= 80 else "#d97706",
                    _sial_line_k2,
                ),
                unsafe_allow_html=True,
            )
        with s7_k3:
            st.markdown(
                _kpi_card_html(
                    "3. Viajes Ciegos / Geozona",
                    f"{_fmt_int(trips_ciegos_d)} v. / {_fmt_int(paradas_geo_d)} p.",
                    f"{_fmt_int(trips_ciegos_d)} viajes ciegos · {_fmt_int(paradas_geo_d)} paradas geozona",
                    "#dc2626" if (trips_ciegos_d + paradas_geo_d) > 0 else "#16a34a",
                    "Falla GPS satelital vs. polígono de tienda",
                ),
                unsafe_allow_html=True,
            )
        with s7_k4:
            st.markdown(
                _kpi_card_html(
                    "4. Estadías y Secuencia",
                    _fmt_int(est_sec_d),
                    f"Inv. CD/Tda: <b>{n_inv_ord}</b> · Sin Est. CD: <b>{n_sin_cd}</b>" + (f" (<span style='color:#16a34a;'>-{sial_rec_trips_cnt} SIAL</span>)" if sial_rec_trips_cnt > 0 else ""),
                    "#7c3aed" if est_sec_d > 0 else "#16a34a",
                    f"Est. Tda/CD rango: <b>{n_est_tda}</b> · Solape/Sec.: <b>{n_sol_sal}</b>",
                ),
                unsafe_allow_html=True,
            )
        with s7_k5:
            st.markdown(
                _kpi_card_html(
                    "5. Velocidades, Retorno y Puerta",
                    _fmt_int(vel_ret_pta_anom_tot),
                    f"Vel./KMS: <b>{n_vel_anom}</b> · Sin Retorno: <b>{n_ret_anom}</b> · Pta. Anóm.: <b>{n_pta_anom}</b>",
                    "#d97706" if vel_ret_pta_anom_tot > 0 else "#16a34a",
                    f"Sensor Puerta con dato: <b>{con_pta_cnt}/{tot_vis_day_cnt}</b> tiendas ({pct_cob_pta_d:.0f}%)",
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        # =========================================================================
        # 1. PARETO DE INCIDENCIAS ESTANDARIZADO (SIN ACCION / RESPONSABLE)
        # =========================================================================
        st.markdown("### 1. Pareto de Incidencias Detectadas")
        st.caption(
            "Ordenado estrictamente de mayor a menor cantidad de **Viajes Únicos** afectados. "
            "**Rojo = Incongruencia crítica** (excluye el viaje/parada de la base limpia) · **Ámbar = Advertencia operativa** (informativo, no excluye el viaje) · **Verde = Recuperado por SIAL** (estadía CD rescatada)."
        )

        SEVERITY_MASTER = {
            "Viaje Ciego (0% GPS)": "🚨 Incongruencia",
            "Orden Invertido (Tienda antes de CD)": "🚨 Incongruencia",
            "Sin Estadía CD Origen": "🚨 Incongruencia",
            "Falla Geozona Tienda": "🚨 Incongruencia",
            "Tienda Sin Coordenadas": "🚨 Incongruencia",
            "Estadía Tienda Muy Corta / Vacía": "🚨 Incongruencia",
            "Estadía Tienda Excesiva": "🚨 Incongruencia",
            "Estadía CD Excesiva (>3 hs)": "🚨 Incongruencia",
            "Solapamiento Horario": "🚨 Incongruencia",
            "Salida Anterior a Entrada": "🚨 Incongruencia",
            "Velocidad Irreal (>120 km/h)": "🚨 Incongruencia",
            "Ref Externa Inválida": "🚨 Incongruencia",
            "Sin Dato Retorno ('...')": "⚠️ Advertencia",
            "Sin Dato Sensor Puerta": "⚠️ Advertencia",
            "Activación Tarde (>5 km)": "⚠️ Advertencia",
            "Re-entrada a Geocerca (>1 visita)": "⚠️ Advertencia",
            "Pérdida Parcial de GPS": "⚠️ Advertencia",
            "Error en Finalización": "⚠️ Advertencia",
            "Estadía CD Muy Corta (<10m)": "⚠️ Advertencia",
            "KMS > 0 Sin Tiempo en Viaje": "⚠️ Advertencia",
            "Tiempo > 0 Sin KMS Parada": "⚠️ Advertencia",
            "Velocidad Muy Baja (<3 km/h)": "⚠️ Advertencia",
            "Viaje Sin KMS Totales": "⚠️ Advertencia",
            "Inconsistencia KMS Paradas > Total": "⚠️ Advertencia",
            "Puerta Cierre < Apertura": "⚠️ Advertencia",
            "Puerta Abierta > Estadía": "⚠️ Advertencia",
            "Apertura Puerta Antes de Llegar": "⚠️ Advertencia",
            "Tienda Sin Bultos (0)": "⚠️ Advertencia",
            "Ref Externa Duplicada": "⚠️ Advertencia",
            "Retorno Excesivo": "⚠️ Advertencia",
            "Velocidad Retorno Irreal": "⚠️ Advertencia",
        }

        inc_rows_exploded = []
        for row_e in df_s7_view[df_s7_view["_sev"] >= 1].to_dict(orient="records"):
            tags_e = [t.strip() for t in str(row_e.get("Todos_Los_Hallazgos", "")).split("|") if t.strip()]
            for tg in tags_e:
                sev_lbl = SEVERITY_MASTER.get(tg, row_e.get("Estado_Auditoria"))
                inc_rows_exploded.append(
                    {
                        "Severidad": sev_lbl,
                        "Incidencia": tg,
                        "Id_Viaje": row_e.get("Id Viaje"),
                        "Interno": row_e.get("Interno"),
                        "Tienda": row_e.get("Tienda_Cod"),
                    }
                )

        if inc_rows_exploded:
            df_exp_inc = pd.DataFrame(inc_rows_exploded)
            hal_summary = (
                df_exp_inc.groupby(["Severidad", "Incidencia"], as_index=False)
                .agg(
                    Viajes=("Id_Viaje", "nunique"),
                    Líneas=("Id_Viaje", "count"),
                    Internos=("Interno", "nunique"),
                    Tiendas=("Tienda", lambda s: int(s.dropna().nunique())),
                )
                .sort_values(["Viajes", "Líneas", "Incidencia"], ascending=[False, False, True])
                .reset_index(drop=True)
            )
            if sial_rec_trips_cnt > 0:
                _sial_row = pd.DataFrame([{
                    "Severidad": "✅ Recuperado",
                    "Incidencia": "Recuperado por SIAL (Estadía CD)",
                    "Viajes": sial_rec_trips_cnt,
                    "Líneas": sial_rec_trips_cnt,
                    "Internos": sial_rec_int_cnt,
                    "Tiendas": 0,
                }])
                hal_summary = pd.concat([hal_summary, _sial_row], ignore_index=True).sort_values(
                    ["Viajes", "Líneas", "Incidencia"], ascending=[False, False, True]
                ).reset_index(drop=True)
            hal_summary["% s/ Viajes Día"] = (
                (hal_summary["Viajes"] / tot_trips_d * 100).round(1) if tot_trips_d > 0 else 0.0
            )
            hal_chart_df = hal_summary.sort_values(["Viajes", "Líneas", "Incidencia"], ascending=[True, True, False]).reset_index(drop=True)

            s7_c1, s7_c2 = st.columns([1.15, 1.35])
            with s7_c1:
                fig_hal = go.Figure(
                    data=go.Bar(
                        x=hal_chart_df["Viajes"],
                        y=hal_chart_df["Incidencia"],
                        orientation="h",
                        marker_color=[
                            "#dc2626" if e.startswith("🚨") else ("#16a34a" if e.startswith("✅") else "#f59e0b")
                            for e in hal_chart_df["Severidad"]
                        ],
                        text=hal_chart_df["Viajes"],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Viajes afectados: <b>%{x:,}</b><extra></extra>",
                    )
                )
                max_h_v = float(hal_summary["Viajes"].max()) if not hal_summary.empty else 10.0
                fig_hal.update_layout(
                    title="Pareto de Viajes Afectados (Ordenado de Mayor a Menor)",
                    height=max(360, len(hal_summary) * 28 + 80),
                    margin=dict(l=10, r=45, t=38, b=15),
                    xaxis=dict(title="Viajes Únicos", range=[0, max_h_v * 1.22]),
                    yaxis=dict(title="", categoryorder="array", categoryarray=hal_chart_df["Incidencia"].tolist()),
                )
                st.plotly_chart(fig_hal, use_container_width=True)
            with s7_c2:
                st.dataframe(
                    hal_summary,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "% s/ Viajes Día": st.column_config.NumberColumn("% s/ Viajes Día", format="%.1f%%"),
                    },
                )
        else:
            hal_summary = pd.DataFrame()
            st.success("✅ No se detectaron incongruencias ni advertencias en el filtro seleccionado.")

        # 2. Resumen consolidado a Nivel Viaje (1 fila por Id Viaje)
        trip_rollup = (
            df_s7_view.groupby(
                ["Operacion", "Fecha_Reparto", "Hora Reparto", "Id Viaje", "Ref Externa Viaje", "Interno", "Dominio", "Tipo_Vehiculo", "Categoria"],
                as_index=False,
            )
            .agg(
                Max_Sev=("_sev", "max"),
                Total_Incidencias=("Cant_Incidencias", "sum"),
                Dominios=("Dominios_Afectados", lambda s: " + ".join(dict.fromkeys(d.strip() for x in s if x != "OK" for d in str(x).split("+"))) or "OK"),
                Hallazgos_Viaje=("Todos_Los_Hallazgos", lambda s: " | ".join(dict.fromkeys(h.strip() for x in s if x != "Congruente (OK)" for h in str(x).split("|"))) or "Congruente (OK)"),
                Tiendas_Plan=("Tipo de Zona", lambda s: int(s.isin(["Tienda", "Sin zona"]).sum())),
                Tiendas_OK=("visita_efectiva", lambda s: int((s & df_s7_view.loc[s.index, "Tipo de Zona"].isin(["Tienda", "Sin zona"])).sum())),
                KMS_Total=("KMS Total Viaje_num", "first"),
                Fuente_CD=("Fuente_CD", "first"),
            )
            .sort_values(["Max_Sev", "Total_Incidencias", "Operacion", "Id Viaje"], ascending=[False, False, True, True])
        )
        trip_rollup["Estado Viaje"] = np.select(
            [trip_rollup["Max_Sev"] == 2, trip_rollup["Max_Sev"] == 1],
            ["🚨 Incongruencia", "⚠️ Advertencia"],
            default="✅ OK",
        )
        trip_rollup["CD"] = trip_rollup["Operacion"].astype("Int64").astype(str)
        trip_rollup["Fecha"] = trip_rollup["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")

        if est_s7_sel == "Solo Incongruencias / Advertencias":
            trip_rollup = trip_rollup[trip_rollup["Max_Sev"] >= 1].copy()
        elif est_s7_sel == "🚨 Solo Incongruencias Críticas":
            trip_rollup = trip_rollup[trip_rollup["Max_Sev"] == 2].copy()
        elif est_s7_sel == "✅ Solo Congruentes (OK)":
            trip_rollup = trip_rollup[trip_rollup["Max_Sev"] == 0].copy()

        trip_rollup_show = trip_rollup[
            [
                "Estado Viaje",
                "Total_Incidencias",
                "Dominios",
                "Hallazgos_Viaje",
                "CD",
                "Fecha",
                "Hora Reparto",
                "Id Viaje",
                "Ref Externa Viaje",
                "Interno",
                "Dominio",
                "Tipo_Vehiculo",
                "Categoria",
                "Tiendas_OK",
                "Tiendas_Plan",
                "KMS_Total",
                "Fuente_CD",
            ]
        ].rename(
            columns={
                "Fuente_CD": "Fuente CD",
                "Total_Incidencias": "Cant. Incid.",
                "Hallazgos_Viaje": "Todos los Hallazgos del Viaje",
                "Tipo_Vehiculo": "Camión",
                "Categoria": "Categoría",
                "Tiendas_OK": "Tiendas OK",
                "Tiendas_Plan": "Tiendas Plan.",
                "KMS_Total": "KMS Total",
            }
        )

        # 3. Tabla detallada línea por línea
        df_s7_filtered = df_s7_view.copy()
        if est_s7_sel == "Solo Incongruencias / Advertencias":
            df_s7_filtered = df_s7_filtered[df_s7_filtered["_sev"] >= 1].copy()
        elif est_s7_sel == "🚨 Solo Incongruencias Críticas":
            df_s7_filtered = df_s7_filtered[df_s7_filtered["_sev"] == 2].copy()
        elif est_s7_sel == "✅ Solo Congruentes (OK)":
            df_s7_filtered = df_s7_filtered[df_s7_filtered["_sev"] == 0].copy()

        det_lines = df_s7_filtered.copy()
        det_lines["CD"] = det_lines["Operacion"].astype("Int64").astype(str)
        det_lines["Fecha"] = det_lines["Fecha_Reparto"].dt.strftime("%d/%m/%Y").fillna("")
        det_lines["Inicio Real"] = pd.to_datetime(det_lines["dt_ini_real"], errors="coerce").dt.strftime("%d/%m %H:%M").fillna("")
        det_lines["Salida Real"] = pd.to_datetime(det_lines["dt_fin_real"], errors="coerce").dt.strftime("%d/%m %H:%M").fillna("")
        det_lines["Ap. Puerta"] = pd.to_datetime(det_lines["dt_apertura_puerta"], errors="coerce").dt.strftime("%H:%M").fillna("")
        det_lines["Ci. Puerta"] = pd.to_datetime(det_lines["dt_cierre_puerta"], errors="coerce").dt.strftime("%H:%M").fillna("")
        det_lines["Tienda"] = det_lines["Tienda_Cod"].fillna("").astype(str)
        det_lines["Orden Zona"] = pd.to_numeric(det_lines["Orden Visita Zona"], errors="coerce").astype("Int64")
        det_lines["Orden Tienda"] = pd.to_numeric(det_lines["Orden Visita Tienda"], errors="coerce").astype("Int64")
        det_lines["Estadía (min)"] = det_lines["Tiempo de Estadia"].round(0)
        det_lines["Viaje (min)"] = det_lines["Tiempo en Viaje"].round(0)
        det_lines["KMS"] = det_lines["KMS Parada_num"].round(1)
        det_lines["Vel. (km/h)"] = det_lines["Velocidad Real Calculada_num"].round(1)
        det_lines["Puerta (min)"] = det_lines["Minutos Apertura y Cierre_num"].round(0) if "Minutos Apertura y Cierre_num" in det_lines.columns else np.nan
        det_lines["Bultos"] = det_lines["Total Bultos_num"].round(0) if "Total Bultos_num" in det_lines.columns else np.nan

        cols_det_s7 = [
            "Estado_Auditoria",
            "Cant_Incidencias",
            "Dominios_Afectados",
            "Hallazgo_Principal",
            "Todos_Los_Hallazgos",
            "Detalle_Congruencia",
            "CD",
            "Fecha",
            "Hora Reparto",
            "Id Viaje",
            "Ref Externa Viaje",
            "Interno",
            "Dominio",
            "Tipo_Vehiculo",
            "Categoria",
            "Tipo de Zona",
            "Tienda",
            "Orden Zona",
            "Orden Tienda",
            "Inicio Real",
            "Salida Real",
            "Estadía (min)",
            "Viaje (min)",
            "KMS",
            "Vel. (km/h)",
            "Ap. Puerta",
            "Ci. Puerta",
            "Puerta (min)",
            "Bultos",
            "Observacion",
        ]
        cols_det_s7 = [c for c in cols_det_s7 if c in det_lines.columns]
        det_lines_show = det_lines[cols_det_s7].rename(
            columns={
                "Estado_Auditoria": "Estado Auditoría",
                "Cant_Incidencias": "Cant. Incid.",
                "Dominios_Afectados": "Dominios",
                "Hallazgo_Principal": "Hallazgo Principal",
                "Todos_Los_Hallazgos": "Todas las Incidencias de la Línea",
                "Detalle_Congruencia": "Detalle de Congruencia",
                "Tipo_Vehiculo": "Camión",
                "Categoria": "Categoría",
                "Observacion": "Obs. UNIGIS",
            }
        )

        # Sub-tablas accionables
        internos_ciegos_df = (
            df_s7_view[df_s7_view["Todos_Los_Hallazgos"].str.contains("Viaje Ciego|Pérdida Parcial de GPS|Velocidad Irreal|Sin Dato Sensor Puerta", na=False)]
            .groupby(["Operacion", "Interno", "Dominio", "Tipo_Vehiculo", "Satelital", "Transportista", "Hallazgo_Principal"], as_index=False)
            .agg(
                Viajes=("Id Viaje", "nunique"),
                Paradas=("Id Viaje", "count"),
                Refs=("Ref Externa Viaje", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
            )
            .sort_values(["Viajes", "Paradas"], ascending=[False, False])
            .rename(
                columns={
                    "Operacion": "CD",
                    "Tipo_Vehiculo": "Camión",
                    "Hallazgo_Principal": "Diagnóstico GPS / Sensor",
                    "Refs": "Viajes (Ref Externa)",
                }
            )
        )

        tiendas_rev_df = (
            df_s7_view[df_s7_view["Dominios_Afectados"].str.contains("GPS/Geocerca|Secuencia|Estadías", na=False) & df_s7_view["Tipo de Zona"].isin(["Tienda", "Sin zona"])]
            .groupby(["Operacion", "Tienda_Cod", "Hallazgo_Principal"], as_index=False)
            .agg(
                Ocurrencias=("Id Viaje", "count"),
                Viajes=("Ref Externa Viaje", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
                Internos=("Interno", lambda s: ", ".join(sorted(s.dropna().astype(str).unique()))),
            )
            .sort_values(["Ocurrencias", "Tienda_Cod"], ascending=[False, True])
            .rename(
                columns={
                    "Operacion": "CD",
                    "Tienda_Cod": "Tienda",
                    "Hallazgo_Principal": "Hallazgo",
                }
            )
        )

        wms_gap_show = wms_gap_day.copy()
        if not wms_gap_show.empty:
            wms_gap_show["CD"] = wms_gap_show["Operacion"].astype(int).astype(str)
            wms_gap_show["Fecha"] = wms_gap_show["Fecha_Base"].dt.strftime("%d/%m/%Y").fillna("")
            wms_gap_show["Tiendas Despachadas WMS"] = wms_gap_show["Set_Tiendas_WMS"].apply(lambda x: ", ".join(x))
            wms_gap_show = wms_gap_show[
                ["CD", "Fecha", "Contador", "Ref_Clean", "Transportista", "Tiendas_WMS", "Tiendas Despachadas WMS"]
            ].rename(
                columns={
                    "Contador": "Contador Transporte",
                    "Ref_Clean": "Ref Externa (WMS)",
                    "Tiendas_WMS": "Cant. Tiendas",
                }
            )
        else:
            wms_gap_show = pd.DataFrame(
                columns=["CD", "Fecha", "Contador Transporte", "Ref Externa (WMS)", "Transportista", "Cant. Tiendas", "Tiendas Despachadas WMS"]
            )

        st.divider()
        st.markdown("### 2. Tablas de Trabajo y Descarga Excel Multi-Incidencia")

        sub7_0, sub7_1, sub7_2, sub7_3, sub7_4 = st.tabs(
            [
                f"🚨 Contadores WMS Faltantes ({len(wms_gap_show)})",
                f"🚛 Resumen por Viaje ({len(trip_rollup_show):,})",
                f"📋 Detalle Línea por Línea ({len(det_lines_show):,})",
                f"📡 Internos GPS / Sensor ({len(internos_ciegos_df)})",
                f"🗺️ Tiendas Geozona / Estadías ({len(tiendas_rev_df)})",
            ]
        )

        with sub7_0:
            st.caption("Contadores de transporte despachados en AMREPA (WMS) ese día que no ingresaron a UNIGIS (TMS).")
            st.dataframe(wms_gap_show, use_container_width=True, hide_index=True)

        with sub7_1:
            st.caption("1 fila por viaje (`Id Viaje`) consolidando **todas las incidencias** y dominios afectados.")
            st.dataframe(trip_rollup_show, use_container_width=True, hide_index=True)

        with sub7_2:
            st.caption("Detalle completo parada por parada con `Cant. Incid.`, `Dominios`, `Todas las Incidencias de la Línea` y `Detalle de Congruencia`.")
            st.dataframe(det_lines_show, use_container_width=True, hide_index=True)

        with sub7_3:
            st.caption("Unidades con viajes ciegos, cortes de GPS, saltos de velocidad o falta de sensor de puerta en el día.")
            st.dataframe(internos_ciegos_df, use_container_width=True, hide_index=True)

        with sub7_4:
            st.caption("Tiendas con falla de geocerca, sin coordenadas, re-entradas, solapamientos o estadías fuera de rango.")
            st.dataframe(tiendas_rev_df, use_container_width=True, hide_index=True)

        if st.button("⚙️ Preparar Auditoría Diaria Completa en Excel (.xlsx)", key="prep_xl_s7"):
            out_s7 = io.BytesIO()
            with pd.ExcelWriter(out_s7, engine="openpyxl") as writer:
                wms_gap_show.to_excel(writer, sheet_name="1_Contadores_WMS_Faltantes", index=False)
                if not hal_summary.empty:
                    hal_summary.to_excel(writer, sheet_name="2_Pareto_Incidencias", index=False)
                trip_rollup_show.to_excel(writer, sheet_name="3_Resumen_x_Viaje", index=False)
                det_lines_show.to_excel(writer, sheet_name="4_Detalle_Linea_x_Linea", index=False)
                internos_ciegos_df.to_excel(writer, sheet_name="5_Internos_GPS_Sensor", index=False)
                tiendas_rev_df.to_excel(writer, sheet_name="6_Tiendas_Geozona_Estadias", index=False)
                for ws in writer.sheets.values():
                    if ws.max_row >= 1 and ws.max_column >= 1:
                        ws.auto_filter.ref = ws.dimensions
            st.session_state["_xl_s7_bytes"] = out_s7.getvalue()
        if st.session_state.get("_xl_s7_bytes"):
            f_tag = target_ts_s7.strftime("%Y-%m-%d")
            st.download_button(
                label=f"📥 Descargar Auditoría Diaria ({target_ts_s7.strftime('%d/%m/%Y')}) en Excel (.xlsx)",
                data=st.session_state["_xl_s7_bytes"],
                file_name=f"Auditoria_Diaria_Control_Datos_{f_tag}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="dl_xl_s7",
            )

    _render_tab7_auditoria_diaria_fragment()