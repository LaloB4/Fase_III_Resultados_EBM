# -*- coding: utf-8 -*-

import mlflow
import mlflow.sklearn
import joblib

from entrenar import RUTA_MODELO, UMBRAL, RANDOM_STATE
from evaluar import evaluar_modelo, calcular_metricas, validar_metricas

from sklearn.metrics import confusion_matrix

from mlflow import MlflowClient

# Configuración de MLflow
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENTO = "Mantenimiento_Predictivo"
NOMBRE_MODELO = "RandomForest_AI4I"

# Establecer conexión y experimento
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENTO)

# Registrar la evaluación del modelo en MLflow
def registrar_modelo():

    with mlflow.start_run(run_name="Evaluacion_RandomForest"):

        # Cargar el modelo entrenado
        modelo = joblib.load(RUTA_MODELO)

        # Obtener predicciones y métricas
        y_test, predicciones, probabilidades = evaluar_modelo()

        metricas = calcular_metricas(
            y_test, predicciones, probabilidades
        )

        # Registrar parámetros del modelo
        mlflow.log_params({
            "modelo": "RandomForest",
            "n_estimators": modelo.named_steps["clasificador"].n_estimators,
            "class_weight": modelo.named_steps["clasificador"].class_weight,
            "random_state": RANDOM_STATE,
            "umbral": UMBRAL
        })

        # Registrar métricas de desempeño
        mlflow.log_metrics(metricas)

        # Registrar el modelo entrenado como artefacto
        mlflow.log_artifact(RUTA_MODELO)

        # Generar y registrar la matriz de confusión
        matriz = confusion_matrix(
            y_test, predicciones, labels=[0, 1]
        )

        mlflow.log_dict(
            {"matriz_confusion": matriz.tolist()},
            "matriz_confusion.json"
        )

        print("Artefactos registrados en MLflow")

        print("Parámetros y métricas registrados en MLflow")


        # Validar los criterios de aceptación
        try:
            validar_metricas(metricas)

            # Registrar la aprobación del modelo
            mlflow.set_tag("quality_gate", "APROBADO")

            # Registrar y versionar el modelo aprobado
            modelo_registrado = mlflow.sklearn.log_model(
                sk_model=modelo,
                name="modelo",
                registered_model_name=NOMBRE_MODELO,
                skops_trusted_types=["sklearn.tree._tree.Tree"]
            )

            # Obtener la versión registrada
            version = modelo_registrado.registered_model_version

            # Asignar el alias al modelo candidato
            cliente = MlflowClient()

            cliente.set_registered_model_alias(
                name=NOMBRE_MODELO,
                alias="candidate",
                version=version
            )

            print(f"Modelo registrado correctamente. Versión: {version}")
            print("Alias asignado: candidate")

        except ValueError:

            # Registrar el rechazo del modelo
            mlflow.set_tag("quality_gate", "RECHAZADO")

            # Detener la ejecución del pipeline
            raise

# Ejecutar el registro
if __name__ == "__main__":
    registrar_modelo()