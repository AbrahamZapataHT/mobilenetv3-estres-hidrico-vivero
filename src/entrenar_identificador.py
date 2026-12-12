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
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score
import matplotlib.pyplot as plt

# 1. Configuración y detección automática de subcarpeta
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

ruta_dataset = "./dataset_especies"
subcarpetas = [d for d in os.listdir(ruta_dataset) if os.path.isdir(os.path.join(ruta_dataset, d))]
if len(subcarpetas) == 1:
    ruta_dataset = os.path.join(ruta_dataset, subcarpetas[0])
    print(f"Subcarpeta detectada automáticamente: {ruta_dataset}")

# Rutas de salida (relativas a la raíz del repositorio)
DIR_MODELOS = "models"
DIR_REPORTES = os.path.join("results", "reportes")
DIR_FIGURAS = os.path.join("results", "figuras")
for carpeta in (DIR_MODELOS, DIR_REPORTES, DIR_FIGURAS):
    os.makedirs(carpeta, exist_ok=True)

RUTA_MODELO = os.path.join(DIR_MODELOS, "modelo_identificador_especies.pth")
RUTA_CLASES = os.path.join(DIR_MODELOS, "clases_especies.json")
RUTA_REPORTE = os.path.join(DIR_REPORTES, "reporte_identificador_especies.txt")
RUTA_CURVAS = os.path.join(DIR_FIGURAS, "curvas_identificador_especies.png")
RUTA_F1 = os.path.join(DIR_FIGURAS, "f1_por_especie.png")

batch_size = 32  # Con ~15.000 imágenes, batch 32 acelera mucho el entrenamiento en RTX 5070 Ti
epocas_warmup = 5
epocas_finetune = 25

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
etiquetas = np.array([s[1] for s in dataset_train_full.samples])

with open(RUTA_CLASES, "w", encoding="utf-8") as f:
    json.dump(clases, f, indent=2, ensure_ascii=False)

# División estratificada 80% Train / 20% Val
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(sss.split(np.zeros(len(etiquetas)), etiquetas))

# Cálculo de pesos de clase balanceados SOLO sobre train_idx (evita fuga de datos)
pesos_np = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(etiquetas[train_idx]),
    y=etiquetas[train_idx]
)
pesos_tensor = torch.tensor(pesos_np, dtype=torch.float32).to(device)

train_loader = DataLoader(Subset(dataset_train_full, train_idx), batch_size=batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(Subset(dataset_val_full, val_idx), batch_size=batch_size, shuffle=False, num_workers=2)

print(f"Dataset cargado: {len(clases)} especies | Total: {len(etiquetas)} | Train: {len(train_idx)} | Val: {len(val_idx)}")
print(f"Rango de pesos por desbalance: min={pesos_np.min():.2f}x | max={pesos_np.max():.2f}x")

# 2. Modelo MobileNetV3-Small
modelo = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
in_features = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(in_features, len(clases))
modelo = modelo.to(device)

# Función de pérdida ponderada para compensar el desbalance de clases
criterio = nn.CrossEntropyLoss(weight=pesos_tensor)

historial = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

def ejecutar_epoca(optimizador=None):
    entrenando = optimizador is not None
    modelo.train() if entrenando else modelo.eval()
    loader = train_loader if entrenando else val_loader
    total = len(train_idx) if entrenando else len(val_idx)

    loss_acum, correctos = 0.0, 0
    contexto = torch.enable_grad() if entrenando else torch.no_grad()

    with contexto:
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            if entrenando:
                optimizador.zero_grad()

            salidas = modelo(imgs)
            loss = criterio(salidas, lbls)

            if entrenando:
                loss.backward()
                optimizador.step()

            loss_acum += loss.item() * imgs.size(0)
            _, preds = torch.max(salidas, 1)
            correctos += torch.sum(preds == lbls.data).item()

    return loss_acum / total, (correctos / total) * 100

# 3. Fase 1: Warm-up (solo capa clasificadora)
for param in modelo.features.parameters():
    param.requires_grad = False

optimizador_wu = optim.AdamW(modelo.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

print("\n--- FASE 1: WARM-UP ---")
for epoca in range(epocas_warmup):
    t_loss, t_acc = ejecutar_epoca(optimizador_wu)
    v_loss, v_acc = ejecutar_epoca(None)

    historial['train_loss'].append(t_loss)
    historial['val_loss'].append(v_loss)
    historial['train_acc'].append(t_acc)
    historial['val_acc'].append(v_acc)

    print(f"Warm-up {epoca+1:02d}/{epocas_warmup} | "
          f"Train Loss: {t_loss:.4f} Acc: {t_acc:.2f}% | "
          f"Val Loss: {v_loss:.4f} Acc: {v_acc:.2f}%")

# 4. Fase 2: Fine-Tuning completo
for param in modelo.parameters():
    param.requires_grad = True

optimizador_ft = optim.AdamW(modelo.parameters(), lr=2e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizador_ft, mode='min', factor=0.5, patience=3)

mejor_val_loss = float('inf')
mejor_val_acc = 0.0
mejores_pesos = copy.deepcopy(modelo.state_dict())
sin_mejora = 0

print("\n--- FASE 2: FINE-TUNING COMPLETO ---")
for epoca in range(epocas_finetune):
    t_loss, t_acc = ejecutar_epoca(optimizador_ft)
    v_loss, v_acc = ejecutar_epoca(None)
    scheduler.step(v_loss)

    historial['train_loss'].append(t_loss)
    historial['val_loss'].append(v_loss)
    historial['train_acc'].append(t_acc)
    historial['val_acc'].append(v_acc)

    epoca_global = epocas_warmup + epoca + 1
    print(f"Época {epoca_global:02d}/{epocas_warmup + epocas_finetune} | "
          f"Train Loss: {t_loss:.4f} Acc: {t_acc:.2f}% | "
          f"Val Loss: {v_loss:.4f} Acc: {v_acc:.2f}%")

    if v_loss < mejor_val_loss:
        mejor_val_loss = v_loss
        mejor_val_acc = v_acc
        mejores_pesos = copy.deepcopy(modelo.state_dict())
        sin_mejora = 0
    else:
        sin_mejora += 1
        if sin_mejora >= 7:
            print(f"\n[!] Early stopping activado en época global {epoca_global}.")
            break

torch.save(mejores_pesos, RUTA_MODELO)
print(f"\nModelo guardado: '{RUTA_MODELO}' (Mejor Val Acc: {mejor_val_acc:.2f}%)")

# 5. Gráfico 1: Curvas de Entrenamiento Reales (Warm-up + Fine-Tuning)
epocas_x = range(1, len(historial['train_loss']) + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(epocas_x, historial['train_loss'], label='Train Loss', linewidth=2)
axes[0].plot(epocas_x, historial['val_loss'], label='Val Loss', linewidth=2)
axes[0].axvline(x=epocas_warmup, color='gray', linestyle='--', alpha=0.8, label='Inicio Fine-Tuning')
axes[0].set_title(f'Curva de Pérdida ({len(clases)} Especies - Ponderada)', fontweight='bold')
axes[0].set_xlabel('Época')
axes[0].set_ylabel('Weighted Cross-Entropy Loss')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(epocas_x, historial['train_acc'], label='Train Accuracy', linewidth=2)
axes[1].plot(epocas_x, historial['val_acc'], label='Val Accuracy', linewidth=2)
axes[1].axvline(x=epocas_warmup, color='gray', linestyle='--', alpha=0.8, label='Inicio Fine-Tuning')
axes[1].set_title(f'Curva de Precisión ({len(clases)} Especies)', fontweight='bold')
axes[1].set_xlabel('Época')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_ylim(0, 105)
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig(RUTA_CURVAS, dpi=300)
plt.close()

# 6. Evaluación final y Gráfico 2: F1-Score por especie (reemplazo legible de matriz 48x48)
modelo.load_state_dict(mejores_pesos)
modelo.eval()
y_real, y_pred = [], []
with torch.no_grad():
    for imgs, lbls in val_loader:
        salidas = modelo(imgs.to(device))
        _, preds = torch.max(salidas, 1)
        y_real.extend(lbls.numpy())
        y_pred.extend(preds.cpu().numpy())

macro_f1 = f1_score(y_real, y_pred, average='macro', zero_division=0)
bal_acc = balanced_accuracy_score(y_real, y_pred) * 100
f1_por_clase = f1_score(y_real, y_pred, average=None, zero_division=0)

reporte = classification_report(y_real, y_pred, target_names=clases, digits=4, zero_division=0)
resumen_header = (
    f"Total Especies: {len(clases)}\n"
    f"Val Accuracy Global: {mejor_val_acc:.2f}%\n"
    f"Balanced Accuracy (compensando desbalance): {bal_acc:.2f}%\n"
    f"Macro F1-Score: {macro_f1:.4f}\n"
    f"{'='*60}\n\n"
)

print("\n" + resumen_header)
with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
    f.write(resumen_header + reporte)

# Ordenar especies por F1-Score de menor a mayor para visualizar fácil
indices_ord = np.argsort(f1_por_clase)
nombres_cortos = [clases[i].split(" (")[0] for i in indices_ord]
valores_ord = f1_por_clase[indices_ord]
colores = ['#e67e22' if 'wheat' in clases[i].lower() else '#2e86c1' for i in indices_ord]

plt.figure(figsize=(10, max(8, len(clases) * 0.24)))
plt.barh(nombres_cortos, valores_ord, color=colores)
plt.axvline(x=macro_f1, color='#c0392b', linestyle='--', linewidth=1.5, label=f'Macro F1 Promedio ({macro_f1:.3f})')
plt.title('F1-Score por Especie en Validación (Naranja = Wheat / Trigo)', fontweight='bold')
plt.xlabel('F1-Score')
plt.xlim(0, 1.05)
plt.grid(axis='x', alpha=0.3)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(RUTA_F1, dpi=300)
plt.close()

print("Archivos generados correctamente:")
for ruta in (RUTA_MODELO, RUTA_CLASES, RUTA_REPORTE, RUTA_CURVAS, RUTA_F1):
    print(f" - {ruta}")