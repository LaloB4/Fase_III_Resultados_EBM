# -*- coding: utf-8 -*-

# Importar librerías requeridas
import pandas as pd

# Ruta local del dataset AI4I 2020
RUTA_DATOS = "data/ai4i2020.csv"

# Variables predictoras requeridas por el modelo
VARIABLES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Variable objetivo
OBJETIVO = "Machine failure"

# Cargar el dataset desde el archivo CSV
def cargar_datos():
    return pd.read_csv(RUTA_DATOS)

# Validar la calidad y estructura del dataset
def validar_datos(datos):

    # Verificar la existencia de las columnas requeridas
    requeridas = VARIABLES + [OBJETIVO]
    faltantes = [col for col in requeridas if col not in datos.columns]

    if faltantes:
        raise ValueError(f"Columnas faltantes: {faltantes}")

    # Verificar la ausencia de valores nulos
    if datos[requeridas].isnull().any().any():
        raise ValueError("El dataset contiene valores nulos")

    # Validar el tipo de las variables numéricas
    for columna in VARIABLES:
        if columna != "Type":
            if not pd.api.types.is_numeric_dtype(datos[columna]):
                raise ValueError(f"Tipo de dato incorrecto: {columna}")

    # Validar las categorías del tipo de producto
    if not datos["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Valores incorrectos en Type")

    # Validar los valores de la variable objetivo
    if not datos[OBJETIVO].isin([0, 1]).all():
        raise ValueError("Valores incorrectos en Machine failure")

    # Verificar la presencia de ambas clases
    if datos[OBJETIVO].nunique() != 2:
        raise ValueError("El dataset debe contener ambas clases")

    print("Validación de datos exitosa")

# Ejecutar la carga y validación de datos
if __name__ == "__main__":
    datos = cargar_datos()
    validar_datos(datos)

    print("Dimensiones:", datos.shape)
    print("Distribución de clases:")
    print(datos[OBJETIVO].value_counts())