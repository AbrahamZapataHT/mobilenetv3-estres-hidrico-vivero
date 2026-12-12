import os
import time
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 1. Configuración general
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ruta_modelo = os.path.join("models", "mejor_modelo_small_AdamW.pth")
ruta_test = "./dataset/test"

# Rutas de salida (relativas a la raíz del repositorio)
DIR_REPORTES = os.path.join("results", "reportes")
DIR_FIGURAS = os.path.join("results", "figuras")
os.makedirs(DIR_REPORTES, exist_ok=True)
os.makedirs(DIR_FIGURAS, exist_ok=True)
RUTA_REPORTE = os.path.join(DIR_REPORTES, "reporte_test_final.txt")
RUTA_MATRIZ = os.path.join(DIR_FIGURAS, "matriz_confusion_test_15x15.png")

# Transformaciones limpias (sin Data Augmentation para evaluación real)
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(root=ruta_test, transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
clases = test_dataset.classes

# 2. Reconstruir arquitectura y cargar pesos ganadores
modelo = models.mobilenet_v3_small(weights=None)
in_features = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(in_features, len(clases))
modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
modelo = modelo.to(device)
modelo.eval()

# 3. Evaluación sobre dataset/test y medición de latencia
y_real = []
y_pred = []
tiempos_inferencia = []

# Calentamiento de GPU (warm-up) para medir latencia real
dummy_input = torch.randn(1, 3, 224, 224).to(device)
with torch.no_grad():
    for _ in range(10):
        _ = modelo(dummy_input)

with torch.no_grad():
    for imagen, etiqueta in test_loader:
        imagen = imagen.to(device)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        inicio = time.perf_counter()
        
        salida = modelo(imagen)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        fin = time.perf_counter()
        
        tiempos_inferencia.append((fin - inicio) * 1000) # en milisegundos
        _, pred = torch.max(salida, 1)
        
        y_real.append(etiqueta.item())
        y_pred.append(pred.item())

# 4. Reporte de métricas y eficiencia computacional
peso_mb = os.path.getsize(ruta_modelo) / (1024 * 1024)
latencia_media = np.mean(tiempos_inferencia)
fps = 1000.0 / latencia_media
acc_global = np.mean(np.array(y_real) == np.array(y_pred)) * 100

print("=================================================================")
print(f"EVALUACIÓN FINAL EN CONJUNTO TEST ({len(test_dataset)} imágenes)")
print("=================================================================")
print(f"Modelo evaluado       : {ruta_modelo}")
print(f"Peso en disco         : {peso_mb:.2f} MB (Ideal para Raspberry Pi)")
print(f"Accuracy en Test      : {acc_global:.2f}%")
print(f"Latencia por imagen   : {latencia_media:.2f} ms ({fps:.1f} FPS en {device.type.upper()})")
print("=================================================================\n")

reporte = classification_report(y_real, y_pred, target_names=clases, digits=4)
print("REPORTE DE CLASIFICACIÓN POR CLASE:")
print(reporte)

with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
    f.write(f"Modelo: {ruta_modelo} | Peso: {peso_mb:.2f} MB | Accuracy Test: {acc_global:.2f}%\n")
    f.write(f"Latencia media: {latencia_media:.2f} ms ({fps:.1f} FPS)\n\n")
    f.write(reporte)

# 5. Generar Matriz de Confusión 15x15
cm = confusion_matrix(y_real, y_pred)
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)

ax.set(
    xticks=np.arange(len(clases)),
    yticks=np.arange(len(clases)),
    xticklabels=clases,
    yticklabels=clases,
    title=f'Matriz de Confusión - Test Final (Acc: {acc_global:.2f}%)',
    ylabel='Etiqueta Real (Vivero)',
    xlabel='Predicción del Modelo (MobileNetV3-Small)'
)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Escribir los números dentro de cada celda
umbral = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > umbral else "black",
                fontsize=9)

plt.tight_layout()
plt.savefig(RUTA_MATRIZ, dpi=300)
print(f"Archivos guardados: '{RUTA_REPORTE}' y '{RUTA_MATRIZ}'")