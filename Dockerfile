# Imagen base de Python
FROM python:3.13-slim

# Directorio de trabajo
WORKDIR /app

# Instalar dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar los archivos necesarios
COPY app.py datos.py entrenar.py ./

# Incorporar el modelo previamente entrenado
COPY models/modelo_entrenado.pkl models/modelo_entrenado.pkl

# Exponer el puerto de la API
EXPOSE 8000

# Iniciar el servicio
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]