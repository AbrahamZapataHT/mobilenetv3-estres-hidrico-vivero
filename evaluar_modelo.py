import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Configuración
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Evaluando en: {device}")

# Mismas transformaciones de validación que usaste en el entrenamiento
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Cargar el dataset de validación (o test)
ruta_val = './dataset/val'
val_dataset = datasets.ImageFolder(root=ruta_val, transform=val_transforms)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
clases = val_dataset.classes

# 2. Cargar el Modelo Entrenado
modelo = models.mobilenet_v3_small(weights=None)
num_caracteristicas = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(num_caracteristicas, len(clases))

modelo.load_state_dict(torch.load("modelo.pth", map_location=device))
modelo = modelo.to(device)
modelo.eval()

# 3. Recolectar Predicciones vs Realidad
etiquetas_reales = []
predicciones_ia = []

print("Procesando imágenes para generar métricas...")
with torch.no_grad():
    for imagenes, etiquetas in val_loader:
        imagenes = imagenes.to(device)
        salidas = modelo(imagenes)
        _, predicciones = torch.max(salidas, 1)
        
        # Guardar resultados en CPU para procesarlos con Scikit-Learn
        etiquetas_reales.extend(etiquetas.cpu().numpy())
        predicciones_ia.extend(predicciones.cpu().numpy())

# 4. Generar el Reporte de Clasificación (Texto)
print("\n--- REPORTE DE CLASIFICACIÓN ---")
reporte = classification_report(etiquetas_reales, predicciones_ia, target_names=clases)
print(reporte)
with open("reporte_metricas.txt", "w") as f:
    f.write(reporte)

# 5. Dibujar y guardar la Matriz de Confusión (Gráfico)
cm = confusion_matrix(etiquetas_reales, predicciones_ia)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clases, yticklabels=clases)
plt.title('Matriz de Confusión - MobileNetV3')
plt.ylabel('Diagnóstico Real (Lo que realmente es)')
plt.xlabel('Predicción de la IA (Lo que dijo el modelo)')
plt.tight_layout()

# Guardar la imagen en tu carpeta
plt.savefig('matriz_confusion.png', dpi=300)
print("\n¡Gráfico guardado como 'matriz_confusion.png'!")