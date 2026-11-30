
# -*- coding: utf-8 -*-

# Importar librerías requeridas
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Reutilizar la preparación de datos y configuración
from entrenar import preparar_datos, RUTA_MODELO, UMBRAL

# Criterios mínimos de aceptación del modelo
CRITERIOS = {
    "accuracy": 0.90,
    "precision": 0.25,
    "recall": 0.85,
    "f1": 0.40,
    "roc_auc": 0.90
}

# Cargar el modelo y generar predicciones
def evaluar_modelo():

    # Recuperar el conjunto de prueba
    _, X_test, _, y_test = preparar_datos()

    # Cargar el modelo previamente entrenado
    modelo = joblib.load(RUTA_MODELO)

    # Obtener probabilidades de falla
    probabilidades = modelo.predict_proba(X_test)[:, 1]

    # Aplicar el umbral de decisión
    predicciones = (probabilidades >= UMBRAL).astype(int)

    return y_test, predicciones, probabilidades

# Calcular las métricas de desempeño del modelo
def calcular_metricas(y_test, predicciones, probabilidades):

    return {
        "accuracy": accuracy_score(y_test, predicciones),
        "precision": precision_score(y_test, predicciones, zero_division=0),
        "recall": recall_score(y_test, predicciones, zero_division=0),
        "f1": f1_score(y_test, predicciones, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilidades)
    }

# Validar el cumplimiento de los criterios de aceptación
def validar_metricas(metricas):

    errores = []

    # Comparar las métricas con los valores mínimos
    for nombre, minimo in CRITERIOS.items():
        valor = metricas[nombre]

        if valor < minimo:
            errores.append(
                f"{nombre}: {valor:.4f}, mínimo: {minimo}"
            )

    # Detener la ejecución si existen criterios incumplidos
    if errores:
        raise ValueError(
            "Modelo rechazado:\n" + "\n".join(errores)
        )

    # Confirmar el cumplimiento de los criterios
    print("Modelo aprobado: cumple los criterios de aceptación")

# Ejecutar la evaluación y validación del modelo
if __name__ == "__main__":

    # Generar predicciones
    y_test, predicciones, probabilidades = evaluar_modelo()

    # Mostrar información general de la evaluación
    print("Registros evaluados:", len(y_test))
    print("Fallas reales:", y_test.sum())
    print("Fallas predichas:", predicciones.sum())

    # Calcular y mostrar las métricas
    metricas = calcular_metricas(
        y_test, predicciones, probabilidades
    )

    print("\nMétricas del modelo:")

    for nombre, valor in metricas.items():
        print(f"{nombre}: {valor:.4f}")

    # Mostrar la matriz de confusión
    print("\nMatriz de confusión:")
    print(confusion_matrix(y_test, predicciones, labels=[0, 1]))

    # Validar el desempeño antes de continuar el pipeline
    validar_metricas(metricas)