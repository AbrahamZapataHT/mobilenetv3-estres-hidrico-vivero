import os
import json
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import classification_report

# 1. Configuración y detección automática de subcarpeta
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ruta_dataset = "./dataset_especies"

subcarpetas = [d for d in os.listdir(ruta_dataset) if os.path.isdir(os.path.join(ruta_dataset, d))]
if len(subcarpetas) == 1:
    ruta_dataset = os.path.join(ruta_dataset, subcarpetas[0])
    print(f"Subcarpeta detectada automáticamente: {ruta_dataset}")

batch_size = 16
epocas_warmup = 5
epocas_finetune = 25

# Transformaciones (estandarizadas a 224x224 + ImageNet)
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset_train_full = datasets.ImageFolder(root=ruta_dataset, transform=train_transforms)
dataset_val_full = datasets.ImageFolder(root=ruta_dataset, transform=val_transforms)

clases = dataset_train_full.classes
etiquetas = [s[1] for s in dataset_train_full.samples]

with open("clases_especies.json", "w", encoding="utf-8") as f:
    json.dump(clases, f, indent=2, ensure_ascii=False)

# División estratificada 80% Train / 20% Val
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(sss.split(np.zeros(len(etiquetas)), etiquetas))

train_loader = DataLoader(Subset(dataset_train_full, train_idx), batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(Subset(dataset_val_full, val_idx), batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Dataset cargado: {len(clases)} especies | Train: {len(train_idx)} | Val: {len(val_idx)}")

# 2. Modelo MobileNetV3-Small
modelo = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
in_features = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(in_features, len(clases))
modelo = modelo.to(device)

criterio = nn.CrossEntropyLoss()

# 3. Fase 1: Warm-up (solo capa final)
for param in modelo.features.parameters():
    param.requires_grad = False

optimizador = optim.AdamW(modelo.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

print("\n--- FASE 1: WARM-UP ---")
for epoca in range(epocas_warmup):
    modelo.train()
    for imgs, lbls in train_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizador.zero_grad()
        loss = criterio(modelo(imgs), lbls)
        loss.backward()
        optimizador.step()
    print(f"Warm-up Época {epoca+1}/{epocas_warmup} completada")

# 4. Fase 2: Fine-Tuning completo
for param in modelo.parameters():
    param.requires_grad = True

optimizador = optim.AdamW(modelo.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizador, mode='min', factor=0.5, patience=3)

mejor_val_loss = float('inf')
mejor_val_acc = 0.0
mejores_pesos = copy.deepcopy(modelo.state_dict())
sin_mejora = 0

print("\n--- FASE 2: FINE-TUNING ---")
for epoca in range(epocas_finetune):
    modelo.train()
    for imgs, lbls in train_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizador.zero_grad()
        loss = criterio(modelo(imgs), lbls)
        loss.backward()
        optimizador.step()

    modelo.eval()
    val_loss, correctos = 0.0, 0
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            salidas = modelo(imgs)
            loss = criterio(salidas, lbls)
            val_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(salidas, 1)
            correctos += torch.sum(preds == lbls.data).item()

    val_loss /= len(val_idx)
    val_acc = (correctos / len(val_idx)) * 100
    scheduler.step(val_loss)

    print(f"Época {epoca+1:02d}/{epocas_finetune} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    if val_loss < mejor_val_loss:
        mejor_val_loss = val_loss
        mejor_val_acc = val_acc
        mejores_pesos = copy.deepcopy(modelo.state_dict())
        sin_mejora = 0
    else:
        sin_mejora += 1
        if sin_mejora >= 7:
            print("Early stopping activado.")
            break

torch.save(mejores_pesos, "modelo_identificador_especies.pth")
print(f"\nModelo guardado: 'modelo_identificador_especies.pth' (Mejor Val Acc: {mejor_val_acc:.2f}%)")

# 5. Reporte final de validación
modelo.load_state_dict(mejores_pesos)
modelo.eval()
y_real, y_pred = [], []
with torch.no_grad():
    for imgs, lbls in val_loader:
        salidas = modelo(imgs.to(device))
        _, preds = torch.max(salidas, 1)
        y_real.extend(lbls.numpy())
        y_pred.extend(preds.cpu().numpy())

reporte = classification_report(y_real, y_pred, target_names=clases, digits=4, zero_division=0)
print("\nREPORTE DE VALIDACIÓN POR ESPECIE:")
print(reporte)

with open("reporte_identificador_especies.txt", "w", encoding="utf-8") as f:
    f.write(f"Mejor Val Acc: {mejor_val_acc:.2f}%\n\n")
    f.write(reporte)