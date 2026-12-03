# Usar la imagen oficial de PyTorch con soporte CUDA para aceleración por GPU
# (ya incluye torch y torchvision compatibles entre sí)
# IMPORTANTE: las GPU RTX serie 50 (Blackwell, sm_120) requieren PyTorch >= 2.7 con CUDA 12.8
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

# Evitar prompts interactivos de apt y que Python bufferice la salida (para ver los print en tiempo real)
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Establecer el directorio de trabajo
WORKDIR /app

# Instalar librerías del sistema requeridas por OpenCV (por si se necesita más adelante)
# Nota: "libgl1-mesa-glx" ya no existe en versiones nuevas de Ubuntu; se reemplaza por "libgl1"
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copiar el script y dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Comando por defecto al levantar el contenedor
CMD ["python", "train_mobilenet.py"]
