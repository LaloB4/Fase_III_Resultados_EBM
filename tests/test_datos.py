# -*- coding: utf-8 -*-

import pytest

from datos import cargar_datos, validar_datos

# Verificar que los datos originales sean válidos
def test_datos_validos():

    datos = cargar_datos()

    validar_datos(datos)

# Verificar el rechazo de datos con valores nulos
def test_datos_nulos():

    datos = cargar_datos().copy()

    # Simular un valor nulo
    datos.loc[0, "Torque [Nm]"] = float("nan")

    # Comprobar que se genere una excepción
    with pytest.raises(ValueError):
        validar_datos(datos)

# Verificar el rechazo de datos con columnas faltantes
def test_columnas_faltantes():

    datos = cargar_datos().copy()

    # Simular la ausencia de una variable requerida
    datos = datos.drop(columns=["Torque [Nm]"])

    # Comprobar que se genere una excepción
    with pytest.raises(ValueError):
        validar_datos(datos)