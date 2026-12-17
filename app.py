
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from io import BytesIO

st.set_page_config(page_title="Conecta+ | Predicción de Churn", page_icon="📡", layout="wide")

MODEL_PATH = Path(__file__).parent / "modelo_churn_conecta_plus.pkl"
MODEL_FEATURES = ['ciudad', 'segmento_cliente', 'tipo_vivienda', 'antiguedad_meses', 'plan_internet', 'velocidad_contratada_mbps', 'tipo_contrato', 'canal_adquisicion', 'cambios_plan_ultimos_12m', 'servicios_adicionales', 'cargo_mensual_cop', 'pagos_tardios_ultimos_6m', 'deuda_pendiente_cop', 'variacion_factura_pct', 'medio_pago', 'pago_automatico', 'consumo_promedio_gb_mes', 'variacion_consumo_3m_pct', 'dias_sin_conexion_ultimos_30d', 'dispositivos_conectados_promedio', 'horas_uso_diario_promedio', 'llamadas_soporte_ultimos_90d', 'reclamos_ultimos_90d', 'interrupciones_servicio_ultimos_90d', 'tiempo_resolucion_promedio_horas', 'reincidencia_fallas_ultimos_90d', 'satisfaccion_servicio_1a5', 'satisfaccion_soporte_1a5', 'descuento_pct', 'oferta_competidor_reportada', 'interacciones_comerciales_90d', 'meses_desde_ultimo_contacto']
CATEGORICAL = ['ciudad', 'segmento_cliente', 'tipo_vivienda', 'plan_internet', 'tipo_contrato', 'canal_adquisicion', 'medio_pago', 'pago_automatico', 'oferta_competidor_reportada']
NUMERIC = ['antiguedad_meses', 'velocidad_contratada_mbps', 'cambios_plan_ultimos_12m', 'servicios_adicionales', 'cargo_mensual_cop', 'pagos_tardios_ultimos_6m', 'deuda_pendiente_cop', 'variacion_factura_pct', 'consumo_promedio_gb_mes', 'variacion_consumo_3m_pct', 'dias_sin_conexion_ultimos_30d', 'dispositivos_conectados_promedio', 'horas_uso_diario_promedio', 'llamadas_soporte_ultimos_90d', 'reclamos_ultimos_90d', 'interrupciones_servicio_ultimos_90d', 'tiempo_resolucion_promedio_horas', 'reincidencia_fallas_ultimos_90d', 'satisfaccion_servicio_1a5', 'satisfaccion_soporte_1a5', 'descuento_pct', 'interacciones_comerciales_90d', 'meses_desde_ultimo_contacto']

st.title("📡 Conecta+ Colombia")
st.subheader("Sistema de estimación de abandono de clientes")
st.write("Registre un cliente o cargue un archivo Excel para estimar su probabilidad de churn a 90 días.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()
if model is None:
    st.error("No se encontró modelo_churn_conecta_plus.pkl. Coloque el archivo del modelo en la misma carpeta que app.py.")
    st.stop()

def risk_label(p):
    if p < 0.30:
        return "Bajo"
    elif p < 0.60:
        return "Medio"
    return "Alto"

def predict_frame(frame):
    missing = [c for c in MODEL_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError("Faltan estas columnas: " + ", ".join(missing))
    X_new = frame[MODEL_FEATURES].copy()
    probabilities = model.predict_proba(X_new)[:, 1]
    result = frame.copy()
    result["probabilidad_churn"] = probabilities
    result["prediccion_churn"] = (probabilities >= 0.50).astype(int)
    result["nivel_riesgo"] = [risk_label(p) for p in probabilities]
    result["resultado"] = np.where(result["prediccion_churn"] == 1, "Riesgo de abandono", "Sin señal de abandono según el umbral")
    return result

tab_manual, tab_excel, tab_info = st.tabs(["🧍 Registro manual", "📁 Cargar Excel", "ℹ️ Información"])

with tab_manual:
    st.markdown("### Datos del nuevo cliente")
    st.caption("Complete todos los campos. Los nombres y categorías deben corresponder a los utilizados durante el entrenamiento.")
    with st.form("manual_form"):
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(MODEL_FEATURES):
            with cols[i % 3]:
                if feature in CATEGORICAL:
                    # Use categories observed in the training dataset where possible.
                    # Fallback to text entry if no category list is embedded.
                    options = {'ciudad': ['Barranquilla', 'Bogotá', 'Bucaramanga', 'Cali', 'Cúcuta', 'Floridablanca', 'Girón', 'Medellín', 'Piedecuesta', 'Tunja'], 'segmento_cliente': ['Estudiante', 'Pequeño negocio', 'Residencial'], 'tipo_vivienda': ['Apartamento', 'Casa', 'Local comercial'], 'plan_internet': ['Básico 100 Mbps', 'Familiar 500 Mbps', 'Hogar 300 Mbps', 'Premium 800 Mbps'], 'tipo_contrato': ['12 meses', '24 meses', 'Mes a mes'], 'canal_adquisicion': ['Digital', 'Referido', 'Telefónico', 'Tienda'], 'medio_pago': ['Débito automático', 'Efectivo/corresponsal', 'PSE', 'Tarjeta'], 'pago_automatico': ['No', 'Sí'], 'oferta_competidor_reportada': ['No', 'Sí']}.get(feature, [])
                    if options:
                        values[feature] = st.selectbox(feature.replace("_", " ").capitalize(), options)
                    else:
                        values[feature] = st.text_input(feature.replace("_", " ").capitalize())
                else:
                    values[feature] = st.number_input(
                        feature.replace("_", " ").capitalize(),
                        value=float({'antiguedad_meses': 19.0, 'velocidad_contratada_mbps': 300.0, 'cambios_plan_ultimos_12m': 0.0, 'servicios_adicionales': 1.0, 'cargo_mensual_cop': 105050.0, 'pagos_tardios_ultimos_6m': 1.0, 'deuda_pendiente_cop': 0.0, 'variacion_factura_pct': 3.2, 'consumo_promedio_gb_mes': 341.8, 'variacion_consumo_3m_pct': -1.6, 'dias_sin_conexion_ultimos_30d': 1.0, 'dispositivos_conectados_promedio': 6.0, 'horas_uso_diario_promedio': 8.0, 'llamadas_soporte_ultimos_90d': 1.0, 'reclamos_ultimos_90d': 0.0, 'interrupciones_servicio_ultimos_90d': 1.0, 'tiempo_resolucion_promedio_horas': 8.0, 'reincidencia_fallas_ultimos_90d': 0.0, 'satisfaccion_servicio_1a5': 4.0, 'satisfaccion_soporte_1a5': 4.0, 'descuento_pct': 5.0, 'interacciones_comerciales_90d': 1.0, 'meses_desde_ultimo_contacto': 5.0}.get(feature, 0)),
                        step=1.0,
                        format="%.2f"
                    )
        submitted = st.form_submit_button("Predecir riesgo de churn", type="primary", use_container_width=True)

    if submitted:
        manual_df = pd.DataFrame([values], columns=MODEL_FEATURES)
        try:
            result = predict_frame(manual_df)
            p = float(result.loc[0, "probabilidad_churn"])
            st.markdown("### Resultado")
            c1, c2, c3 = st.columns(3)
            c1.metric("Probabilidad estimada de churn", f"{p:.1%}")
            c2.metric("Nivel de riesgo", risk_label(p))
            c3.metric("Clasificación (umbral 0,50)", "Abandono" if p >= .50 else "Permanece")
            if p >= .60:
                st.error("Riesgo alto: revisar el caso y valorar acciones de retención.")
            elif p >= .30:
                st.warning("Riesgo medio: conviene hacer seguimiento.")
            else:
                st.success("Riesgo bajo según el modelo.")
            st.caption("La probabilidad es una estimación estadística, no una certeza.")
        except Exception as e:
            st.exception(e)

with tab_excel:
    st.markdown("### Analizar varios clientes")
    st.write("Cargue un archivo `.xlsx` o `.xls` con una fila por cliente y las 32 variables predictoras. Se permiten columnas adicionales como cliente_id; se conservarán en el resultado.")
    st.download_button(
        "Descargar plantilla de columnas",
        data=pd.DataFrame(columns=MODEL_FEATURES).to_csv(index=False).encode("utf-8-sig"),
        file_name="plantilla_clientes_nuevos.csv",
        mime="text/csv"
    )
    uploaded = st.file_uploader("Seleccione el archivo Excel", type=["xlsx", "xls"])
    if uploaded is not None:
        try:
            new_df = pd.read_excel(uploaded)
            st.write("Vista previa del archivo:")
            st.dataframe(new_df.head(10), use_container_width=True)
            missing = [c for c in MODEL_FEATURES if c not in new_df.columns]
            if missing:
                st.error("El archivo no contiene todas las variables requeridas: " + ", ".join(missing))
            else:
                if st.button("Analizar clientes del archivo", type="primary"):
                    result = predict_frame(new_df)
                    st.success(f"Análisis completado: {len(result)} clientes.")
                    st.dataframe(result, use_container_width=True)
                    summary = result["nivel_riesgo"].value_counts().reindex(["Alto", "Medio", "Bajo"], fill_value=0)
                    a, b, c = st.columns(3)
                    a.metric("Riesgo alto", int(summary["Alto"]))
                    b.metric("Riesgo medio", int(summary["Medio"]))
                    c.metric("Riesgo bajo", int(summary["Bajo"]))
                    output_buffer = BytesIO()
                    result.to_excel(output_buffer, index=False, engine="openpyxl")
                    output_buffer.seek(0)
                    st.download_button(
                        "Descargar resultados en Excel",
                        data=output_buffer.getvalue(),
                        file_name="resultado_prediccion_churn.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
        except Exception as e:
            st.exception(e)

with tab_info:
    st.markdown("""
    **Sobre el modelo**
    - Algoritmo: regresión logística.
    - Variable objetivo: `churn_90d` (1 = abandono en los siguientes 90 días; 0 = permanece).
    - Umbral inicial: 0,50.
    - Niveles de riesgo orientativos: bajo < 30 %, medio de 30 % a menos de 60 %, alto ≥ 60 %.

    **Advertencia:** este prototipo utiliza datos sintéticos. Sus resultados son demostrativos y no deben utilizarse para tomar decisiones comerciales reales sin validación con datos reales, evaluación temporal y revisión de sesgos.
    """)
