# Mantenimiento predictivo de maquinaria — MLOps y GitOps

## Descripción del proyecto

Las fallas inesperadas de maquinaria industrial pueden provocar interrupciones operativas, costos de mantenimiento y pérdida de productividad. El mantenimiento predictivo permite identificar condiciones asociadas con posibles fallas a partir de variables de operación, facilitando una intervención preventiva.

Este proyecto implementa un modelo de clasificación binaria basado en Random Forest para detectar posibles fallas de maquinaria, integrado en un pipeline automatizado de entrenamiento, validación, registro y despliegue.

## Objetivo

Desarrollar un pipeline automatizado de inteligencia artificial que integre prácticas de MLOps y GitOps, incorporando integración continua, pruebas automatizadas de código y datos, versionado de modelos y artefactos, y un proceso funcional de despliegue continuo en un entorno simulado.

## Dataset

Se utiliza el [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), disponible en el repositorio UCI Machine Learning Repository. Es un conjunto de datos sintético que representa condiciones de operación de maquinaria industrial.

El archivo `data/ai4i2020.csv` contiene 10,000 registros y 14 columnas originales, sin valores nulos. Se seleccionaron seis variables predictoras y una variable objetivo.

| Variable | Descripción |
|---|---|
| Type | Tipo de producto: L, M o H. |
| Air temperature [K] | Temperatura del aire en kelvin. |
| Process temperature [K] | Temperatura del proceso en kelvin. |
| Rotational speed [rpm] | Velocidad de rotación. |
| Torque [Nm] | Torque de la maquinaria. |
| Tool wear [min] | Desgaste de la herramienta en minutos. |
| Machine failure | Variable objetivo: 0 sin falla, 1 con falla. |

Se excluyeron los identificadores y las columnas que indican tipos específicos de falla para evitar fuga de información.

| Clase | Registros | Proporción |
|---|---:|---:|
| Sin falla (0) | 9,661 | 96.61% |
| Con falla (1) | 339 | 3.39% |

El desbalance de clases motiva la priorización del recall para reducir las fallas no detectadas.

## Modelo

- Algoritmo: Random Forest Classifier.
- Número de árboles: 100.
- Balanceo: `class_weight='balanced'`.
- División estratificada: 80% entrenamiento y 20% prueba.
- Semilla: 42.
- Preprocesamiento: OneHotEncoder para la variable categórica.
- Umbral de clasificación: 0.10.

## Estructura del proyecto

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   └── ai4i2020.csv
├── models/
│   └── modelo_entrenado.pkl
├── tests/
│   ├── test_datos.py
│   └── test_modelo.py
├── datos.py
├── entrenar.py
├── evaluar.py
├── registrar.py
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

El directorio `models/` y el archivo del modelo se generan durante el entrenamiento. Los archivos locales de MLflow y el modelo entrenado se excluyen de Git.

## Requisitos

- Python 3.13.
- Docker y Docker Compose.
- Dependencias especificadas en `requirements.txt`.

## Ejecución local

### 1. Clonar el repositorio e instalar dependencias

```bash
git clone https://github.com/LaloB4/Fase_III_Resultados_EBM.git
cd Fase_III_Resultados_EBM
python3 -m pip install -r requirements.txt
```

### 2. Validar datos, entrenar y evaluar el modelo

```bash
python3 datos.py
python3 entrenar.py
python3 -m pytest tests/ -v
python3 evaluar.py
```

### 3. Registrar el modelo en MLflow

Iniciar el servidor:

```bash
python3 -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

En otra terminal, desde la raíz del proyecto:

```bash
python3 registrar.py
```

La interfaz de MLflow está disponible en http://localhost:5000. Se registran parámetros, métricas y artefactos; los modelos aprobados se incorporan al Model Registry con el alias `candidate`.

### 4. Desplegar el servicio

Después de entrenar y aprobar el modelo, ejecutar:

```bash
docker compose up -d --build
docker compose ps
curl http://localhost:8000/health
```

La documentación interactiva de la API está disponible en http://localhost:8000/docs.

| Método | Endpoint | Propósito |
|---|---|---|
| GET | `/health` | Verificar disponibilidad. |
| POST | `/predecir` | Obtener la predicción y probabilidad de falla. |

Ejemplo de solicitud:

```bash
curl -X POST http://localhost:8000/predecir \
  -H 'Content-Type: application/json' \
  -d '{"tipo":"M","temperatura_aire":298.1,"temperatura_proceso":308.6,"velocidad_rotacional":1551,"torque":42.8,"desgaste_herramienta":0}'
```

Respuesta obtenida:

```json
{"prediccion":0,"probabilidad_falla":0.0}
```

Para detener el servicio:

```bash
docker compose down
```

## Pipeline automatizado CI/CD

El workflow `.github/workflows/ci.yml` se activa mediante pushes y Pull Requests dirigidos a `main`.

```mermaid
flowchart TD
    A[GitHub] --> B[Validación de datos]
    B --> C[Entrenamiento]
    C --> D[Pruebas automatizadas]
    D --> E{Tipo de evento}
    E -->|Pull Request| F[Evaluación y Quality Gate]
    E -->|Push a main| G[MLflow: métricas y Quality Gate]
    G -->|Aprobado| H[Registro del modelo]
    H --> I[Despliegue con Docker Compose]
    I --> J[Validación de la API]
    J --> K[Respaldo de artefactos]
    G -->|Rechazado| K
```

Los Pull Requests ejecutan las validaciones sin realizar el despliegue oficial. Los pushes a `main` registran y despliegan el modelo únicamente si supera las validaciones correspondientes. El respaldo de artefactos se intenta incluso si la ejecución falla.

- **MLOps:** entrenamiento reproducible, pruebas, Quality Gate y registro mediante MLflow.
- **GitOps:** configuración declarativa versionada en Git mediante `docker-compose.yml` y aplicación automatizada del estado deseado.
- **Versionado:** MLflow Model Registry y artefactos de GitHub Actions identificados por ejecución y reintento.

## Resultados

Se evaluó el modelo sobre 2,000 registros de prueba con un umbral de 0.10.

| Métrica | Resultado | Mínimo (Quality Gate) |
|---|---:|---:|
| Accuracy | 0.9170 | 0.90 |
| Precision | 0.2793 | 0.25 |
| Recall | 0.9118 | 0.85 |
| F1-score | 0.4276 | 0.40 |
| ROC-AUC | 0.9696 | 0.90 |

Matriz de confusión:

| Clase real | Predicción sin falla | Predicción con falla |
|---|---:|---:|
| Sin falla | 1772 | 160 |
| Con falla | 6 | 62 |

El modelo identificó 62 de las 68 fallas reales. La priorización del recall reduce los falsos negativos, aunque genera un mayor número de falsas alertas.

### Validación del pipeline

- Seis pruebas automatizadas ejecutadas correctamente.
- Quality Gate aprobado.
- Registro y versionado local de modelos en MLflow.
- Ejecución exitosa del pipeline integrado en GitHub Actions.
- Despliegue mediante Docker Compose y validación funcional de la API con HTTP 200.

## Limitaciones

El despliegue automatizado se realiza en un runner temporal de GitHub Actions. MLflow no conserva un registro centralizado persistente entre ejecuciones; los artefactos se identifican por ejecución y se conservan durante 30 días. La aplicación declarativa con Docker Compose simula prácticas de GitOps, sin un reconciliador permanente. Los resultados corresponden a datos sintéticos y los criterios de aceptación son experimentales, no una validación industrial.

## Conclusiones

El proyecto demuestra la integración de un modelo de mantenimiento predictivo en un pipeline automatizado de CI/CD, incorporando prácticas de MLOps y GitOps. La solución permite validar, registrar y desplegar el modelo de forma reproducible en un entorno simulado.
