# Conecta+ Colombia — Clasificación de Churn

## Archivos
- `ConectaPlus_Churn_Clasificacion_Logistica.ipynb`: cuaderno para Google Colab.
- `app.py`: aplicación Streamlit.
- `requirements.txt`: dependencias de la aplicación.
- `ConectaPlus_Churn_2000.xlsx`: base sintética de 2.000 registros.
- `modelo_churn_conecta_plus.pkl`: se genera al ejecutar y exportar el modelo desde Colab.

## Flujo de trabajo
1. Abrir el notebook en Google Colab.
2. Subir `ConectaPlus_Churn_2000.xlsx` cuando el notebook lo solicite.
3. Ejecutar las celdas en orden.
4. Descargar `modelo_churn_conecta_plus.pkl`.
5. Colocar `app.py`, `requirements.txt` y el `.pkl` en un repositorio de GitHub.
6. Desplegar el repositorio desde Streamlit Community Cloud.

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Entrada de datos en Streamlit
- Registro manual: completar las variables predictoras.
- Carga masiva: subir un Excel con una fila por cliente y las columnas predictoras con los nombres exactos.

El Excel no debe incluir la variable objetivo `churn_90d`, porque precisamente se busca estimarla.

## Consideraciones
- `cliente_id` y `fecha_observacion` no son predictores.
- El pipeline guarda el preprocesamiento y el modelo juntos.
- Umbral inicial de clasificación: 0.50.
- Los datos son sintéticos; la aplicación es demostrativa.
- El archivo `.pkl` debe proceder de una fuente confiable, ya que cargar archivos pickle/joblib no confiables puede ejecutar código malicioso.

