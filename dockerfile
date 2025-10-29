FROM python:3.11-slim

# 1. Crear directorio
WORKDIR /app

# 2. Copiar archivos
COPY . /app

# 3. Instalar dependencias
RUN pip install --no-cache-dir fastapi uvicorn joblib scikit-learn pandas

# 4. Exponer puerto
EXPOSE 8000

# 5. Comando de ejecución
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
