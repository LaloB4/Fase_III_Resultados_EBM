# -*- coding: utf-8 -*-

import pytest

from evaluar import validar_metricas, evaluar_modelo

# Verificar la aprobación de métricas válidas
def test_metricas_validas():

    metricas = {
        "accuracy": 0.9170,
        "precision": 0.2793,
        "recall": 0.9118,
        "f1": 0.4276,
        "roc_auc": 0.9696
    }

    validar_metricas(metricas)

# Verificar el rechazo de métricas insuficientes
def test_metricas_insuficientes():

    metricas = {
        "accuracy": 0.9170,
        "precision": 0.2793,
        "recall": 0.80,
        "f1": 0.4276,
        "roc_auc": 0.9696
    }

    # Comprobar que el modelo sea rechazado
    with pytest.raises(ValueError, match="recall"):
        validar_metricas(metricas)

# Verificar la generación de predicciones
def test_predicciones():

    y_test, predicciones, probabilidades = evaluar_modelo()

    # Verificar la cantidad de resultados
    assert len(predicciones) == len(y_test)
    assert len(probabilidades) == len(y_test)

    # Verificar que las predicciones sean binarias
    assert set(predicciones).issubset({0, 1})

    # Verificar el rango de las probabilidades
    assert ((probabilidades >= 0) & (probabilidades <= 1)).all()