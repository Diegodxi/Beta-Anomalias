# Predicción de Anomalías Meteorológicas

Dashboard interactivo en Python + Streamlit para trabajar con datos históricos SENAMHI.

## Cómo ejecutar

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Apartados del sistema

1. **Inicio:** resumen general, estaciones utilizadas y vista rápida por estación.
2. **Limpieza y exploración:** control de datos faltantes, dataset limpio, filtros y gráficos.
3. **Mapa de anomalías:** mapa del Perú con eventos de temperatura máxima atípica o precipitación intensa.
4. **Modelo predictivo:** permite elegir qué evento predecir, ingresar valores y visualizar el riesgo en mapa.

## Datos

Los archivos TXT tienen el formato:

```txt
año mes día precipitación tmax tmin
```

El sistema reemplaza `-99.9` como dato faltante y prepara variables para el modelo predictivo.
