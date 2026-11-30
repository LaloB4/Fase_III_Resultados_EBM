# -*- coding: utf-8 -*-

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from entrenar import RUTA_MODELO, UMBRAL

# Inicializar la API
app = FastAPI(title="Mantenimiento Predictivo")

# Cargar el modelo entrenado
modelo = joblib.load(RUTA_MODELO)

# Definir los datos de entrada
class DatosEntrada(BaseModel):
    tipo: str
    temperatura_aire: float
    temperatura_proceso: float
    velocidad_rotacional: float
    torque: float
    desgaste_herramienta: float

# Verificar disponibilidad del servicio
@app.get("/health")
def health():
    return {"status": "ok"}

# Realizar una predicción de falla
@app.post("/predecir")
def predecir(datos: DatosEntrada):

    # Construir el DataFrame con las variables originales
    entrada = pd.DataFrame([{
        "Type": datos.tipo,
        "Air temperature [K]": datos.temperatura_aire,
        "Process temperature [K]": datos.temperatura_proceso,
        "Rotational speed [rpm]": datos.velocidad_rotacional,
        "Torque [Nm]": datos.torque,
        "Tool wear [min]": datos.desgaste_herramienta
    }])

    # Calcular la probabilidad de falla
    probabilidad = float(modelo.predict_proba(entrada)[0][1])

    # Aplicar el umbral definido durante la evaluación
    prediccion = int(probabilidad >= UMBRAL)

    return {
        "prediccion": prediccion,
        "probabilidad_falla": probabilidad
    }