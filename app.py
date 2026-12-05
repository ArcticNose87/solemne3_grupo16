"""Dashboard interactivo - Solemne III (Introducción a la Ciencia de Datos).

Ejecutar localmente:  streamlit run app.py
Requiere los artefactos generados por el Cuaderno 2 en la carpeta modelo/.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# =====================================================================
# CONTEXTO DEL PROYECTO - GRUPO 16 (SEMILLA 16)
# =====================================================================
GRUPO = 16
INTEGRANTES = "Juan Pablo Salazar, Diego Ramirez, Johann Vera, Matias Bustamante"
FUENTE = (
    "UCI Machine Learning Repository - Default of Credit Card Clients "
    "(Yeh & Lien, 2009; https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)"
)
PREGUNTA = (
    "¿Es posible clasificar a los clientes de tarjeta de crédito según su probabilidad "
    "de impago en el mes siguiente a partir de su historial de pagos, facturación, "
    "pagos previos y variables demográficas?"
)
USUARIO = "Jefe de Riesgo Crediticio"
DECISION = (
    "Priorizar qué clientes requieren revisión preventiva, ajuste de límite de crédito "
    "o contacto de cobranza temprana antes del cierre del ciclo de facturación."
)
HALLAZGO = (
    "El atraso del mes más reciente (PAY_1) es la señal dominante del impago. "
    "En los 30.000 registros originales, la tasa de impago es de 12,8 % a 16,8 % sin atraso, "
    "33,9 % con 1 mes y 69,1 % con 2 meses (Cuaderno 1, celda 8). "
    "El modelo lo confirma: PAY_1 es la variable con mayor importancia por permutación "
    "(caída del F1 de aprox. 0,021) y cada una de las demás queda en aprox. 0,002 o menos "
    "(Cuaderno 2, celda 13). Las variables derivadas (max_atraso, meses_con_atraso, "
    "utilizacion_credito) y LIMIT_BAL no figuran entre las 12 primeras, posiblemente por "
    "redundancia con PAY_* (hipótesis, no verificada)."
)
IMPLICACION = (
    "Para el Jefe de Riesgo Crediticio, la revisión preventiva debería priorizar a quienes ya "
    "registran atraso en el último ciclo (PAY_1 >= 1), donde la tasa de impago observada supera "
    "el 33 %. El umbral de decisión regula cuántos clientes adicionales se contactan a cambio de "
    "detectar más impagos. Es una asociación predictiva con datos de 2005, no una causa: antes "
    "de aplicarla hace falta un piloto con datos recientes."
)
CRITERIO_METRICA = "recall (clase 1)"
CRITERIO_UMBRAL = 0.60
CRITERIO_TEXTO = (
    "recall de la clase impago >= 0,60 en el conjunto de prueba, porque no detectar un impago "
    "cuesta más que una gestión preventiva innecesaria."
)
LIMITACIONES = [
    "Antigüedad y contexto institucional: corresponde a datos de 2005 de una única entidad "
    "financiera en Taiwán, por lo que los patrones crediticios y económicos pueden no "
    "reflejar condiciones actuales o de otros mercados.",
    "Códigos no documentados en la fuente: variables como PAY_1..PAY_6 incluyen valores "
    "como -2 y 0, y EDUCATION/MARRIAGE presentan códigos fuera de las categorías principales "
    "(0, 5, 6), agrupados durante la preparación de datos.",
    "Correlación estadística y muestra del 80 %: los resultados se evalúan sobre la "
    "partición de prueba de una muestra estratificada (80 %, semilla 16) e indican "
    "asociación predictiva, no causalidad.",
]

# =====================================================================
# CONFIGURACIÓN Y CARGA DE ARTEFACTOS
# =====================================================================
BASE = Path(__file__).parent
MODELO_DIR = BASE / "modelo"

PAY = [f"PAY_{i}" for i in range(1, 7)]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
CAMPOS_RAW = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY + BILL + PAYAMT
MESES = ["septiembre", "agosto", "julio", "junio", "mayo", "abril"]
MAX_FILAS_LOTE = 5000


@st.cache_resource
def cargar_modelo():
    ruta_modelo = MODELO_DIR / "modelo.pkl"
    if not ruta_modelo.exists():
        raise FileNotFoundError(f"Archivo faltante: {ruta_modelo}")
    return joblib.load(ruta_modelo)


@st.cache_data
def cargar_datos():
    ruta_info = MODELO_DIR / "info_modelo.json"
    ruta_test = MODELO_DIR / "test_con_probabilidades.csv"
    ruta_imp = MODELO_DIR / "importancias.csv"

    for ruta in (ruta_info, ruta_test, ruta_imp):
        if not ruta.exists():
            raise FileNotFoundError(f"Archivo faltante: {ruta}")

    info = json.loads(ruta_info.read_text(encoding="utf-8"))
    test = pd.read_csv(ruta_test)
    imp_df = pd.read_csv(ruta_imp, index_col=0)
    if imp_df.empty:
        raise ValueError("El archivo importancias.csv está vacío.")

    col_imp = "importancia" if "importancia" in imp_df.columns else imp_df.columns[0]
    imp = pd.to_numeric(imp_df[col_imp], errors="coerce").dropna()

    req_test = {"y_real", "proba_impago", "AGE"}
    faltan_test = req_test - set(test.columns)
    if faltan_test:
        raise ValueError(
            f"A test_con_probabilidades.csv le faltan columnas requeridas: {sorted(faltan_test)}"
        )

    if "meses_con_atraso" not in test.columns:
        cols_pay_test = [c for c in PAY if c in test.columns]
        if cols_pay_test:
            test["meses_con_atraso"] = (test[cols_pay_test] > 0).sum(axis=1)
        else:
            test["meses_con_atraso"] = 0

    return info, test, imp


# =====================================================================
# VALIDACIÓN Y PREPARACIÓN DE ENTRADAS
# =====================================================================
def _formato_filas(indices):
    filas = [str(int(i) + 1) for i in indices[:5]]
    return ", ".join(filas) + ("..." if len(indices) > 5 else "")


def validar(df_entrada):
    """Valida esquema, tipos y rangos. Retorna (df_limpio, lista_errores)."""
    errores = []

    if df_entrada is None or not isinstance(df_entrada, pd.DataFrame):
        return None, ["No se recibió una tabla válida para evaluar."]

    if len(df_entrada) == 0:
        return None, ["El archivo o registro no contiene filas. Ingrese al menos una fila válida."]

    df = df_entrada.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "PAY_0" in df.columns and "PAY_1" not in df.columns:
        df = df.rename(columns={"PAY_0": "PAY_1"})

    faltan = [c for c in CAMPOS_RAW if c not in df.columns]
    if faltan:
        errores.append(
            "Faltan columnas obligatorias: "
            + ", ".join(faltan)
            + ". Descargue la plantilla CSV y mantenga exactamente esos nombres."
        )
        return None, errores

    df_num = df[CAMPOS_RAW].apply(pd.to_numeric, errors="coerce")

    # Detectar valores no numéricos, vacíos o infinitos
    for c in CAMPOS_RAW:
        serie = df_num[c]
        no_validos = serie.isna() | np.isinf(serie.to_numpy(dtype=float, na_value=np.nan))
        if no_validos.any():
            errores.append(
                f"La columna '{c}' tiene valores vacíos, no numéricos o infinitos en la(s) fila(s): "
                f"{_formato_filas(df_num.index[no_validos].tolist())}."
            )

    if errores:
        return None, errores

    # Reglas de dominio y tipo entero donde corresponde
    enteros = ["SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY
    for c in enteros:
        no_enteros = ~np.isclose(df_num[c], np.round(df_num[c]), atol=1e-9)
        if no_enteros.any():
            errores.append(
                f"La columna '{c}' debe contener números enteros (sin decimales) en la(s) fila(s): "
                f"{_formato_filas(df_num.index[no_enteros].tolist())}."
            )
        else:
            df_num[c] = np.round(df_num[c]).astype(int)

    reglas = {
        "LIMIT_BAL": (df_num["LIMIT_BAL"] > 0, "debe ser mayor que 0 (en NT$)"),
        "SEX": (df_num["SEX"].isin([1, 2]), "debe ser 1 (hombre) o 2 (mujer)"),
        "EDUCATION": (
            df_num["EDUCATION"].isin(range(0, 7)),
            "debe ser un entero entre 0 y 6",
        ),
        "MARRIAGE": (
            df_num["MARRIAGE"].isin(range(0, 4)),
            "debe ser un entero entre 0 y 3",
        ),
        "AGE": (
            df_num["AGE"].between(18, 100),
            "debe estar entre 18 y 100 años",
        ),
    }
    for c in PAY:
        reglas[c] = (
            df_num[c].isin(range(-2, 10)),
            "debe ser un entero entre -2 y 9",
        )
    for c in PAYAMT:
        reglas[c] = (
            df_num[c] >= 0,
            "debe ser mayor o igual que 0 (en NT$)",
        )

    for c, (ok, msg) in reglas.items():
        malas = df_num.index[~ok].tolist()
        if malas:
            errores.append(f"'{c}' {msg} (fila(s): {_formato_filas(malas)}).")

    return (df_num if not errores else None), errores


def preparar(df, columnas_modelo):
    """Replica las transformaciones del Cuaderno 1 y alinea con las columnas del modelo."""
    d = df[CAMPOS_RAW].copy().astype(float)
    d["EDUCATION"] = d["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    d["MARRIAGE"] = d["MARRIAGE"].replace({0: 3})

    limite_seguro = d["LIMIT_BAL"].where(d["LIMIT_BAL"] > 0, np.nan)
    d["utilizacion_credito"] = (d["BILL_AMT1"] / limite_seguro).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    d["meses_con_atraso"] = (d[PAY] > 0).sum(axis=1)
    d["max_atraso"] = d[PAY].max(axis=1)

    facturado = d[BILL].clip(lower=0).sum(axis=1)
    pagado = d[PAYAMT].clip(lower=0).sum(axis=1)
    razon = np.where(facturado > 0, pagado / facturado.where(facturado > 0, 1.0), 0.0)
    d["razon_pago"] = np.clip(razon, 0.0, 5.0)

    d["SEX"] = pd.Categorical(d["SEX"].astype(int), categories=[1, 2])
    d["EDUCATION"] = pd.Categorical(d["EDUCATION"].astype(int), categories=[1, 2, 3, 4])
    d["MARRIAGE"] = pd.Categorical(d["MARRIAGE"].astype(int), categories=[1, 2, 3])
    d = pd.get_dummies(
        d, columns=["SEX", "EDUCATION", "MARRIAGE"], drop_first=True, dtype=int
    )
    return d.reindex(columns=columnas_modelo, fill_value=0)


def predecir(df_valido, modelo, columnas, umbral):
    x_prep = preparar(df_valido, columnas)
    proba = modelo.predict_proba(x_prep)[:, 1]
    return proba, (proba >= umbral).astype(int)


def metricas_subconjunto(y, proba, umbral):
    pred = (proba >= umbral).astype(int)
    out = {
        "recall": recall_score(y, pred, zero_division=0),
        "precisión": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y, proba) if y.nunique() == 2 else np.nan,
    }
    return pred, out


# =====================================================================
# INTERFAZ DE STREAMLIT
# =====================================================================
st.set_page_config(page_title=f"Riesgo de impago - Grupo {GRUPO}", layout="wide")

try:
    modelo = cargar_modelo()
    info, test, imp = cargar_datos()
except Exception as e:
    st.error(
        "No se pudieron cargar los archivos del modelo desde 'modelo/'. "
        "Verifique que existan 'modelo.pkl', 'info_modelo.json', 'test_con_probabilidades.csv' "
        "e 'importancias.csv' generados por el Cuaderno 2."
    )
    st.exception(e)
    st.stop()

columnas = info.get("columnas", [])
if not columnas:
    st.error("El archivo 'info_modelo.json' no contiene la lista 'columnas' esperada.")
    st.stop()

nombre_modelo = info.get("modelo", "Modelo de clasificación")
n_train = info.get("n_entrenamiento")
n_test = info.get("n_prueba", len(test))
umbral_ref = float(np.clip(info.get("umbral", 0.5), 0.05, 0.95))
ref = info.get("metricas_prueba", {})

st.title("Predicción de impago de clientes de tarjeta de crédito")
st.caption(f"Grupo {GRUPO} (semilla {GRUPO}) - {INTEGRANTES} - Fuente: {FUENTE}")

with st.expander("Contexto, usuario y decisión", expanded=True):
    st.markdown(f"**Pregunta analítica:** {PREGUNTA}")
    st.markdown(f"**Usuario de los resultados:** {USUARIO}")
    st.markdown(f"**Decisión específica que informa:** {DECISION}")
    if isinstance(n_train, (int, float)):
        st.markdown(
            f"**Modelo elegido:** {nombre_modelo} (clasificación binaria: 1 = impago, 0 = no impago). "
            f"Entrenado con {int(n_train):,} registros y evaluado en un conjunto de prueba "
            f"reservado de {int(n_test):,} registros (muestra estratificada del 80 %, semilla {GRUPO})."
        )
    else:
        st.markdown(f"**Modelo elegido:** {nombre_modelo} (clasificación binaria).")

# ---------------------------------------------------------------- Controles
st.sidebar.header("Controles de exploración")
u0 = float(np.clip(round(umbral_ref * 20) / 20, 0.05, 0.95))
umbral = st.sidebar.slider(
    "Umbral de decisión (probabilidad mínima de impago)",
    min_value=0.05,
    max_value=0.95,
    value=u0,
    step=0.05,
    help="Un umbral menor sube el recall (detecta más impagos) pero aumenta las falsas alarmas.",
)

edad_min, edad_max = int(test["AGE"].min()), int(test["AGE"].max())
rango_edad = st.sidebar.slider(
    "Rango de edad (años)",
    min_value=edad_min,
    max_value=edad_max,
    value=(edad_min, edad_max),
    help="Filtra el conjunto de prueba según edad del cliente en años.",
)

max_atraso_disp = int(max(6, test["meses_con_atraso"].max()))
min_atraso = st.sidebar.slider(
    "Mínimo de meses con atraso (PAY_i > 0)",
    min_value=0,
    max_value=max_atraso_disp,
    value=0,
    help="Filtra clientes con al menos este número de meses con atraso registrado.",
)
st.sidebar.caption(f"Umbral activo: **{umbral:.2f}** (aplica a pestaña 1 y pestaña 2).")

tab1, tab2 = st.tabs(["Resultados del modelo", "Predecir un registro nuevo"])

# ---------------------------------------------------------------- Pestaña 1
with tab1:
    sub = test[
        test["AGE"].between(rango_edad[0], rango_edad[1])
        & (test["meses_con_atraso"] >= min_atraso)
    ]

    st.subheader("Desempeño sobre el conjunto de prueba")
    if ref:
        st.caption(
            f"Referencia del cuaderno (prueba completa, umbral {umbral_ref:.2f}): "
            f"recall {ref.get('recall (clase 1)', np.nan):.3f} - "
            f"precisión {ref.get('precisión (clase 1)', np.nan):.3f} - "
            f"F1 {ref.get('F1 (clase 1)', np.nan):.3f} - "
            f"AUC-ROC {ref.get('AUC-ROC', np.nan):.3f}. "
            "Los indicadores y gráficos se actualizan al modificar los filtros o el umbral."
        )

    if len(sub) == 0:
        st.warning(
            "Ningún cliente del conjunto de prueba cumple el filtro actual. "
            "Amplíe el rango de edad o reduzca el mínimo de meses con atraso."
        )
    else:
        y = sub["y_real"].astype(int)
        proba = sub["proba_impago"].astype(float)
        pred, m = metricas_subconjunto(y, proba, umbral)

        c = st.columns(5)
        c[0].metric("Clientes en el filtro", f"{len(sub):,}")
        c[1].metric("Recall (clase 1)", f"{m['recall']:.3f}")
        c[2].metric("Precisión (clase 1)", f"{m['precisión']:.3f}")
        c[3].metric("F1 (clase 1)", f"{m['F1']:.3f}")
        c[4].metric("AUC-ROC", "n/d" if np.isnan(m["AUC-ROC"]) else f"{m['AUC-ROC']:.3f}")

        if y.nunique() < 2:
            st.info(
                "El subconjunto filtrado contiene una sola clase real; el AUC-ROC no aplica en este filtro."
            )

        g1, g2 = st.columns(2)
        with g1:
            cm = confusion_matrix(y, pred, labels=[0, 1])
            fig = px.imshow(
                cm,
                text_auto=True,
                x=["Predicho: No impago (0)", "Predicho: Impago (1)"],
                y=["Real: No impago (0)", "Real: Impago (1)"],
                labels=dict(
                    x="Clase predicha",
                    y="Clase real",
                    color="Cantidad de clientes",
                ),
                color_continuous_scale="Blues",
                title=f"Matriz de confusión (umbral = {umbral:.2f}, n = {len(sub):,} clientes)",
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Diagonal = aciertos. Abajo a la izquierda: impagos no detectados (falsos negativos). "
                "Arriba a la derecha: falsas alarmas (falsos positivos)."
            )

        with g2:
            ts = np.round(np.arange(0.05, 0.951, 0.05), 2)
            filas = [
                {
                    "umbral": t,
                    "Recall": recall_score(y, (proba >= t).astype(int), zero_division=0),
                    "Precisión": precision_score(y, (proba >= t).astype(int), zero_division=0),
                }
                for t in ts
            ]
            curva = pd.DataFrame(filas).melt(
                id_vars="umbral", var_name="métrica", value_name="valor"
            )
            fig2 = px.line(
                curva,
                x="umbral",
                y="valor",
                color="métrica",
                markers=True,
                title="Recall y precisión según umbral de probabilidad",
                labels={
                    "umbral": "Umbral de decisión (probabilidad)",
                    "valor": "Valor de métrica (0.0 a 1.0)",
                    "métrica": "Métrica",
                },
            )
            fig2.add_vline(
                x=umbral,
                line_dash="dash",
                annotation_text=f"Umbral: {umbral:.2f}",
                annotation_position="top right",
            )
            st.plotly_chart(fig2, width="stretch")
            st.caption(
                "Subir el umbral reduce falsas alarmas (mayor precisión) pero disminuye la "
                "detección de impagos (menor recall)."
            )

        if "PAY_1" in sub.columns:
            tasa = sub.groupby("PAY_1")["y_real"].agg(["mean", "size"]).reset_index()
            tasa["tasa_impago"] = 100 * tasa["mean"]
            tasa["PAY_1"] = tasa["PAY_1"].astype(int)
            fig_pay = px.bar(
                tasa,
                x="PAY_1",
                y="tasa_impago",
                text=tasa["size"].map(lambda n: f"n={n}"),
                title=f"Tasa de impago observada según PAY_1 (n = {len(sub):,} clientes del filtro)",
                labels={
                    "PAY_1": "PAY_1 (-2, -1, 0 = sin atraso; 1 a 9 = meses de atraso)",
                    "tasa_impago": "Clientes que caen en impago (%)",
                },
            )
            fig_pay.update_xaxes(type="category")
            st.plotly_chart(fig_pay, width="stretch")
            st.caption(
                "Evidencia del hallazgo: la tasa de impago sube con los meses de atraso. Las barras "
                "con n pequeño son poco confiables. Se calcula con el conjunto de prueba filtrado; "
                "el Cuaderno 1 (celda 8) usa los 30.000 registros, por eso las cifras difieren."
            )

    st.subheader("Criterio de éxito y comparación con la línea base")
    base = info.get("linea_base_prueba", {})
    v_crit = ref.get(CRITERIO_METRICA) if ref else None
    if v_crit is not None:
        margen = v_crit - CRITERIO_UMBRAL
        estado = "SE CUMPLE" if margen >= 0 else "NO SE CUMPLE"
        st.markdown(
            f"**Criterio fijado antes de experimentar (Cuaderno 1, sección 1.5):** {CRITERIO_TEXTO} "
            f"Valor obtenido en la prueba completa (umbral {umbral_ref:.2f}): **{v_crit:.3f}** "
            f"-> **{estado}** (margen {margen:+.3f})."
        )
        if 0 <= margen < 0.02:
            st.caption(
                "El margen es estrecho: una variación pequeña de la muestra podría revertir el resultado."
            )
    if ref and base:
        etiquetas = ["recall (clase 1)", "precisión (clase 1)", "F1 (clase 1)", "AUC-ROC", "AUC-PR"]
        comp = pd.DataFrame(
            {
                f"Modelo elegido (umbral {umbral_ref:.2f})": [ref.get(k, np.nan) for k in etiquetas],
                "Línea base: árbol prof. 3 (umbral 0.50)": [base.get(k, np.nan) for k in etiquetas],
            },
            index=etiquetas,
        )
        st.dataframe(comp.round(3), width="stretch")
        r_m, r_b = ref.get("recall (clase 1)"), base.get("recall (clase 1)")
        p_m, p_b = ref.get("precisión (clase 1)"), base.get("precisión (clase 1)")
        if None not in (r_m, r_b, p_m, p_b) and r_b > r_m:
            st.caption(
                f"La línea base detecta más impagos (recall {r_b:.3f} frente a {r_m:.3f}), pero con "
                f"precisión {p_b:.3f} frente a {p_m:.3f}. El modelo se eligió por F1 y AUC en "
                "validación cruzada, no por recall."
            )

    st.subheader("Variables más influyentes en el modelo")
    top = imp.head(10).iloc[::-1]
    fig3 = px.bar(
        x=top.values,
        y=top.index,
        orientation="h",
        labels={
            "x": "Caída media del F1 al permutar la variable",
            "y": "Variable",
        },
        title="Top 10 variables por importancia por permutación (conjunto de prueba)",
    )
    st.plotly_chart(fig3, width="stretch")
    st.caption(
        "Indica cuánto cae el F1 promedio al mezclar aleatoriamente cada variable en "
        "prueba. Refleja importancia predictiva, no causalidad."
    )

    st.subheader("Hallazgo principal y su implicación")
    if len(imp) and imp.index[0] != "PAY_1":
        st.warning(
            f"El hallazgo escrito en app.py habla de PAY_1, pero importancias.csv indica que la "
            f"variable principal es {imp.index[0]}. Actualice HALLAZGO e IMPLICACION."
        )
    st.info(HALLAZGO)
    st.markdown(f"**Implicación para la decisión:** {IMPLICACION}")

    st.subheader("Limitaciones")
    st.warning("\n".join(f"- {t}" for t in LIMITACIONES))

# ---------------------------------------------------------------- Pestaña 2
with tab2:
    st.subheader("Evaluar un registro nuevo o un lote CSV")
    st.caption(
        f"Modelo: {nombre_modelo} - Umbral activo: **{umbral:.2f}**."
    )

    plantilla = pd.DataFrame(
        [
            {
                "LIMIT_BAL": 100000,
                "SEX": 2,
                "EDUCATION": 2,
                "MARRIAGE": 1,
                "AGE": 35,
                **{p: 0 for p in PAY},
                **{b: 50000 for b in BILL},
                **{a: 2000 for a in PAYAMT},
            }
        ]
    )

    modo = st.radio(
        "Método de ingreso",
        ["Formulario", "Subir archivo CSV"],
        horizontal=True,
    )
    df_nuevo = None

    if modo == "Formulario":
        with st.form("registro"):
            a, b, c3, d4, e5 = st.columns(5)
            limit = a.number_input(
                "Límite de crédito (NT$)", min_value=1, value=100000, step=10000
            )
            sex = b.selectbox(
                "Sexo",
                [1, 2],
                index=1,
                format_func=lambda v: {1: "1 = hombre", 2: "2 = mujer"}[v],
            )
            edu = c3.selectbox(
                "Educación",
                [1, 2, 3, 4],
                index=1,
                format_func=lambda v: {
                    1: "1 = posgrado",
                    2: "2 = universidad",
                    3: "3 = secundaria",
                    4: "4 = otros",
                }[v],
            )
            mar = d4.selectbox(
                "Estado civil",
                [1, 2, 3],
                format_func=lambda v: {1: "1 = casado", 2: "2 = soltero", 3: "3 = otros"}[v],
            )
            age = e5.number_input(
                "Edad (años)", min_value=18, max_value=100, value=35, step=1
            )

            st.markdown(
                "**Historial de estado de pago** (-1 = pago puntual, 1 a 9 = meses de atraso; "
                "-2 y 0 presentes en la fuente). Del mes más reciente al más antiguo:"
            )
            cols_p = st.columns(6)
            pays = [
                cols_p[i].number_input(
                    f"PAY_{i+1} ({MESES[i]})",
                    min_value=-2,
                    max_value=9,
                    value=0,
                    step=1,
                )
                for i in range(6)
            ]

            with st.expander("Montos facturados (BILL_AMT1 a BILL_AMT6, en NT$)"):
                cols_b = st.columns(6)
                bills = [
                    cols_b[i].number_input(f"BILL_AMT{i+1}", value=50000, step=1000)
                    for i in range(6)
                ]

            with st.expander("Montos pagados (PAY_AMT1 a PAY_AMT6, en NT$)"):
                cols_a = st.columns(6)
                amts = [
                    cols_a[i].number_input(
                        f"PAY_AMT{i+1}", min_value=0, value=2000, step=500
                    )
                    for i in range(6)
                ]

            enviado = st.form_submit_button("Evaluar cliente")

        if enviado:
            fila = {
                "LIMIT_BAL": limit,
                "SEX": sex,
                "EDUCATION": edu,
                "MARRIAGE": mar,
                "AGE": age,
            }
            fila.update(dict(zip(PAY, pays)))
            fila.update(dict(zip(BILL, bills)))
            fila.update(dict(zip(PAYAMT, amts)))
            df_nuevo = pd.DataFrame([fila])
    else:
        st.download_button(
            "Descargar plantilla CSV",
            plantilla.to_csv(index=False).encode("utf-8"),
            file_name="plantilla_registros.csv",
            mime="text/csv",
        )
        archivo = st.file_uploader(
            "Suba un archivo CSV separado por comas (una fila por cliente)",
            type="csv",
        )
        if archivo is not None:
            try:
                df_nuevo = pd.read_csv(archivo)
            except Exception as err:
                st.error(
                    "No se pudo leer el archivo CSV. Verifique que esté separado por comas, "
                    "codificado en UTF-8 y que los encabezados coincidan con la plantilla."
                )
                st.caption(f"Detalle técnico: {err}")

    if df_nuevo is not None:
        df_valido, errores = validar(df_nuevo)
        if errores:
            st.error(
                "No se puede generar la predicción porque hay datos inválidos o incompletos. "
                "Corrija lo siguiente y vuelva a intentar:"
            )
            for e in errores:
                st.markdown(f"- {e}")
        elif len(df_valido) > MAX_FILAS_LOTE:
            st.error(
                f"El lote contiene {len(df_valido):,} filas y supera el máximo permitido de "
                f"{MAX_FILAS_LOTE:,} registros por consulta. Divida el CSV en archivos menores."
            )
        else:
            try:
                proba, clase = predecir(df_valido, modelo, columnas, umbral)
            except Exception as err:
                st.error(
                    "Ocurrió un error al preparar los datos o calcular la predicción con el modelo."
                )
                st.caption(f"Detalle técnico: {err}")
            else:
                if len(df_valido) == 1:
                    p = float(proba[0])
                    c1, c2 = st.columns(2)
                    c1.metric("Probabilidad estimada de impago", f"{100 * p:.1f} %")
                    c2.metric("Umbral de decisión activo", f"{100 * umbral:.0f} %")
                    if clase[0] == 1:
                        st.error(
                            "Clase predicha: **IMPAGO** (probabilidad estimada igual o superior al umbral)."
                        )
                    else:
                        st.success(
                            "Clase predicha: **NO IMPAGO** (probabilidad estimada inferior al umbral)."
                        )
                    st.caption(
                        "Estimación estadística basada en datos históricos de 2005; "
                        "no reemplaza el criterio profesional del área de riesgo."
                    )
                else:
                    res = df_valido.copy()
                    res["probabilidad_impago_%"] = np.round(100 * proba, 1)
                    res["clase_predicha"] = np.where(clase == 1, "IMPAGO", "NO IMPAGO")
                    st.success(
                        f"{len(res):,} registros evaluados: "
                        f"{int(clase.sum()):,} clasificados como IMPAGO (umbral {umbral:.2f})."
                    )
                    st.dataframe(
                        res[["probabilidad_impago_%", "clase_predicha"] + CAMPOS_RAW].head(200),
                        width="stretch",
                    )
                    st.download_button(
                        "Descargar resultados en CSV",
                        res.to_csv(index=False).encode("utf-8"),
                        file_name="resultados_prediccion.csv",
                        mime="text/csv",
                    )
