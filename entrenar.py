# -*- coding: utf-8 -*-

# Importar librerías requeridas
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Reutilizar las funciones de carga y validación
from datos import cargar_datos, validar_datos, VARIABLES, OBJETIVO

import os

# Configuración del entrenamiento
RUTA_MODELO = "models/modelo_entrenado.pkl"
RANDOM_STATE = 42
TEST_SIZE = 0.20
UMBRAL = 0.10

# Preparar los datos de entrenamiento y prueba
def preparar_datos():
    datos = cargar_datos()
    validar_datos(datos)

    # Separar variables predictoras y objetivo
    X = datos[VARIABLES]
    y = datos[OBJETIVO]

    # Realizar una división estratificada
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

# Configurar el preprocesamiento y el modelo
def crear_modelo():

    # Identificar variables categóricas y numéricas
    categoricas = ["Type"]
    numericas = [col for col in VARIABLES if col != "Type"]

    # Transformar las variables categóricas
    preprocesamiento = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
            ("num", "passthrough", numericas)
        ]
    )

    # Integrar el preprocesamiento y Random Forest
    modelo = Pipeline(
        steps=[
            ("preprocesamiento", preprocesamiento),
            ("clasificador", RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]
    )

    return modelo

# Verificar la preparación de los datos
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preparar_datos()

    print("Entrenamiento:", X_train.shape)
    print("Prueba:", X_test.shape)

    # Crear el pipeline de preprocesamiento y clasificación
    modelo = crear_modelo()

    # Entrenar el modelo
    modelo.fit(X_train, y_train)

    # Crear el directorio de modelos si no existe
    os.makedirs("models", exist_ok=True)

    # Guardar el modelo entrenado
    joblib.dump(modelo, RUTA_MODELO)

    # Confirmar el entrenamiento y almacenamiento
    print("Modelo entrenado correctamente")
    print("Modelo guardado en:", RUTA_MODELO)