import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FinanRed | Regresión múltiple", page_icon="📊", layout="wide")

MODELO_PATH = "modelo_finanred_regresion.pkl"
VARIABLES = [
    "ingreso_mensual_cop",
    "retrasos_pago_12m",
    "utilizacion_credito_pct",
    "antiguedad_crediticia_meses"
]
ETIQUETAS = {
    "ingreso_mensual_cop": "Ingreso mensual (COP)",
    "retrasos_pago_12m": "Retrasos de pago en los últimos 12 meses",
    "utilizacion_credito_pct": "Utilización del crédito (%)",
    "antiguedad_crediticia_meses": "Antigüedad crediticia (meses)"
}

@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELO_PATH)

st.title("FinanRed | Estimación del porcentaje de endeudamiento")
st.write(
    "Aplicación didáctica que utiliza un modelo de regresión lineal múltiple "
    "entrenado previamente con datos sintéticos."
)
st.info(
    "La estimación no es una decisión ni una calificación de riesgo crediticio. "
    "No debe utilizarse para decisiones financieras reales."
)

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"No fue posible cargar {MODELO_PATH}. Verifique que el archivo esté junto a app.py.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Predicción individual", "Carga masiva", "Acerca del modelo"])

with tab1:
    st.subheader("Ingrese las características del cliente")
    c1, c2 = st.columns(2)
    with c1:
        ingreso = st.number_input("Ingreso mensual (COP)", min_value=0, value=3500000, step=100000)
        retrasos = st.number_input("Retrasos de pago en los últimos 12 meses", min_value=0, max_value=30, value=2, step=1)
    with c2:
        utilizacion = st.number_input("Utilización del crédito (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0)
        antiguedad = st.number_input("Antigüedad crediticia (meses)", min_value=0, value=48, step=1)

    if st.button("Estimar endeudamiento", type="primary"):
        entrada = pd.DataFrame([{
            "ingreso_mensual_cop": ingreso,
            "retrasos_pago_12m": retrasos,
            "utilizacion_credito_pct": utilizacion,
            "antiguedad_crediticia_meses": antiguedad
        }], columns=VARIABLES)
        estimacion = float(modelo.predict(entrada)[0])
        st.metric("Porcentaje de endeudamiento estimado", f"{estimacion:.2f}%")
        st.caption("Es una estimación del modelo; no representa una medición observada.")

with tab2:
    st.subheader("Estimar varios clientes")
    st.write("Cargue un archivo Excel o CSV que incluya estas cuatro columnas:")
    st.code(", ".join(VARIABLES))
    archivo = st.file_uploader("Seleccione un archivo", type=["xlsx", "csv"])
    if archivo is not None:
        try:
            if archivo.name.lower().endswith(".csv"):
                datos = pd.read_csv(archivo)
            else:
                datos = pd.read_excel(archivo)
            faltantes = [col for col in VARIABLES if col not in datos.columns]
            if faltantes:
                st.error("Faltan columnas requeridas: " + ", ".join(faltantes))
            else:
                X_nuevo = datos[VARIABLES].copy()
                for col in VARIABLES:
                    X_nuevo[col] = pd.to_numeric(X_nuevo[col], errors="coerce")
                if X_nuevo.isna().any().any():
                    st.error("Hay valores vacíos o no numéricos en las variables predictoras. Corrija el archivo.")
                else:
                    predicciones = modelo.predict(X_nuevo)
                    salida = datos.copy()
                    salida["porcentaje_endeudamiento_estimado"] = predicciones
                    st.success(f"Se calcularon {len(salida)} estimaciones.")
                    st.dataframe(salida.head(20), use_container_width=True)
                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                        salida.to_excel(writer, index=False, sheet_name="estimaciones")
                    st.download_button(
                        "Descargar resultados en Excel",
                        data=buffer.getvalue(),
                        file_name="FinanRed_estimaciones.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
        except Exception as e:
            st.error(f"No fue posible procesar el archivo: {e}")

with tab3:
    st.subheader("¿Qué hace este modelo?")
    st.write(
        "Estima porcentaje_endeudamiento a partir de ingreso mensual, retrasos de pago, "
        "utilización del crédito y antigüedad crediticia."
    )
    st.write("Algoritmo: regresión lineal múltiple (`LinearRegression`) con estandarización de predictores.")
    st.write(
        "La base de entrenamiento es sintética y fue preparada con fines pedagógicos. "
        "Los coeficientes expresan asociaciones del modelo, no efectos causales."
    )
