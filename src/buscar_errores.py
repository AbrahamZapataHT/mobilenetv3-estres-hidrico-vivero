import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Buscando errores en test usando: {device}")

# Transformaciones de evaluación
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 1. Apuntar al conjunto independiente de prueba (150 imágenes)
ruta_test = './dataset/test'
test_dataset = datasets.ImageFolder(root=ruta_test, transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
clases = test_dataset.classes

# 2. Cargar el modelo ganador de 15 clases
modelo = models.mobilenet_v3_small(weights=None)
num_caracteristicas = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(num_caracteristicas, len(clases))
ruta_modelo = os.path.join("models", "mejor_modelo_small_AdamW.pth")
modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
modelo = modelo.to(device)
modelo.eval()

# Orden de severidad hídrica para medir distancia del error
niveles_estres = {'OM': 0, 'LD': 1, 'MD': 2, 'SD': 3, 'ED': 4}

lineas = [
    "==========================================================================",
    f"REPORTE DE ERRORES EN CONJUNTO TEST ({len(test_dataset)} imágenes)",
    "=========================================================================="
]

total_errores = 0
errores_etapa = 0
errores_adyacentes = 0

with torch.no_grad():
    for i, (imagen, etiqueta) in enumerate(test_loader):
        imagen = imagen.to(device)
        salida = modelo(imagen)
        probs = F.softmax(salida, dim=1)[0]
        confianza, prediccion = torch.max(probs, 0)

        clase_real = clases[etiqueta.item()]
        clase_predicha = clases[prediccion.item()]

        if clase_real != clase_predicha:
            total_errores += 1
            ruta_completa = test_dataset.samples[i][0]
            nombre_archivo = os.path.basename(ruta_completa)

            etapa_real, nivel_real = clase_real.split('-')
            etapa_pred, nivel_pred = clase_predicha.split('-')
            distancia = abs(niveles_estres[nivel_real] - niveles_estres[nivel_pred])

            if etapa_real != etapa_pred:
                errores_etapa += 1
                tipo = "[CRÍTICO - ETAPA]"
            elif distancia == 1:
                errores_adyacentes += 1
                tipo = "[Adyacente ±1]   "
            else:
                tipo = f"[Salto estrés ±{distancia}]"

            lineas.append(
                f"{tipo} {nombre_archivo:<16} | Real: {clase_real:<6} | "
                f"Predijo: {clase_predicha:<6} ({confianza.item()*100:5.1f}%)"
            )

lineas.extend([
    "--------------------------------------------------------------------------",
    f"Total errores            : {total_errores} / {len(test_dataset)}",
    f"Errores de etapa (FM/HF/RJ): {errores_etapa}",
    f"Errores estrés adyacente : {errores_adyacentes}",
    "=========================================================================="
])

reporte = "\n".join(lineas)
print("\n" + reporte + "\n")

DIR_REPORTES = os.path.join("results", "reportes")
os.makedirs(DIR_REPORTES, exist_ok=True)
ruta_reporte = os.path.join(DIR_REPORTES, "reporte_errores_test.txt")

with open(ruta_reporte, "w", encoding="utf-8") as f:
    f.write(reporte + "\n")
print(f"Guardado en '{ruta_reporte}'")