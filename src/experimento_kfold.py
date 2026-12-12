import os
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

# 1. Configuración general y semilla para reproducibilidad
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Ejecutando experimento K-Fold en: {device}\n")

# Carpeta de salida de modelos (relativa a la raíz del repositorio)
DIR_MODELOS = "models"
os.makedirs(DIR_MODELOS, exist_ok=True)

# Transformaciones
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Dos instancias del mismo directorio para aplicar transformaciones distintas en train y val
ruta_train = './dataset/train'
dataset_base_train = datasets.ImageFolder(root=ruta_train, transform=train_transforms)
dataset_base_val = datasets.ImageFolder(root=ruta_train, transform=val_transforms)

clases = dataset_base_train.classes
etiquetas_totales = np.array(dataset_base_train.targets)
print(f"Clases detectadas ({len(clases)}): {clases}")
print(f"Total imágenes para K-Fold: {len(etiquetas_totales)}\n")

def construir_modelo(arquitectura, num_clases):
    if arquitectura == "small":
        modelo = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    elif arquitectura == "large":
        modelo = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    else:
        raise ValueError("Arquitectura no soportada")

    # Fase 1: Congelar backbone de ImageNet
    for param in modelo.parameters():
        param.requires_grad = False

    in_features = modelo.classifier[3].in_features
    modelo.classifier[3] = nn.Linear(in_features, num_clases)
    return modelo.to(device)

def entrenar_un_pliegue(arquitectura, tipo_optimizador, train_idx, val_idx, epocas_warmup=5, epocas_finetune=35):
    train_subset = Subset(dataset_base_train, train_idx)
    val_subset = Subset(dataset_base_val, val_idx)

    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=16, shuffle=False)

    modelo = construir_modelo(arquitectura, len(clases))
    criterio = nn.CrossEntropyLoss()

    # --- FASE 1: WARM-UP (5 épocas solo cabezal) ---
    if tipo_optimizador == "AdamW":
        optimizador = optim.AdamW(modelo.classifier[3].parameters(), lr=1e-3, weight_decay=1e-2)
    else:
        optimizador = optim.SGD(modelo.classifier[3].parameters(), lr=1e-2, momentum=0.9, weight_decay=1e-4)

    for _ in range(epocas_warmup):
        modelo.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizador.zero_grad()
            loss = criterio(modelo(imgs), lbls)
            loss.backward()
            optimizador.step()

    # --- FASE 2: FINE-TUNING + SCHEDULER DINÁMICO ---
    for param in modelo.parameters():
        param.requires_grad = True

    if tipo_optimizador == "AdamW":
        optimizador = optim.AdamW(modelo.parameters(), lr=2e-4, weight_decay=1e-2)
    else:
        optimizador = optim.SGD(modelo.parameters(), lr=2e-3, momentum=0.9, weight_decay=1e-4)

    # Reduce el Learning Rate a la mitad si val_loss no mejora en 3 épocas
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizador, mode='min', factor=0.5, patience=3)

    mejor_val_loss = float('inf')
    mejor_val_acc = 0.0
    mejores_pesos = copy.deepcopy(modelo.state_dict())
    paciencia_es = 8
    sin_mejora = 0

    for _ in range(epocas_finetune):
        modelo.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizador.zero_grad()
            loss = criterio(modelo(imgs), lbls)
            loss.backward()
            optimizador.step()

        # Evaluación del pliegue
        modelo.eval()
        val_loss, correctos = 0.0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                salidas = modelo(imgs)
                loss = criterio(salidas, lbls)
                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(salidas, 1)
                correctos += torch.sum(preds == lbls.data)

        val_loss /= len(val_subset)
        val_acc = (correctos.double() / len(val_subset)).item()

        # Ajuste dinámico del learning rate
        scheduler.step(val_loss)

        if val_loss < mejor_val_loss:
            mejor_val_loss = val_loss
            mejor_val_acc = val_acc
            mejores_pesos = copy.deepcopy(modelo.state_dict())
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia_es:
                break

    return mejor_val_acc, mejor_val_loss, mejores_pesos

# 2. Ejecución de la Matriz Experimental (Arquitecturas x Optimizadores)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
experimentos = [
    ("small", "AdamW"),
    ("small", "SGD"),
    ("large", "AdamW"),
    ("large", "SGD")
]

resultados_globales = []
mejor_acc_global = 0.0

for arq, opt in experimentos:
    print(f"============================================================")
    print(f"EXPERIMENTO: MobileNetV3-{arq.upper()} | Optimizador: {opt}")
    print(f"============================================================")
    accs_pliegues = []
    losses_pliegues = []
    inicio = time.time()

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(etiquetas_totales)), etiquetas_totales), 1):
        acc, loss, pesos = entrenar_un_pliegue(arq, opt, train_idx, val_idx)
        accs_pliegues.append(acc)
        losses_pliegues.append(loss)
        print(f"  Fold {fold}/5 -> Val Acc: {acc*100:.2f}% | Val Loss: {loss:.4f}")

        if acc > mejor_acc_global:
            mejor_acc_global = acc
            torch.save(pesos, os.path.join(DIR_MODELOS, f"mejor_modelo_{arq}_{opt}.pth"))

    tiempo_total = time.time() - inicio
    media_acc = np.mean(accs_pliegues) * 100
    std_acc = np.std(accs_pliegues) * 100
    media_loss = np.mean(losses_pliegues)

    resultados_globales.append((arq, opt, media_acc, std_acc, media_loss, tiempo_total))
    print(f"\n>>> RESUMEN {arq.upper()} + {opt}: Acc = {media_acc:.2f}% (±{std_acc:.2f}%) | Loss = {media_loss:.4f} | Tiempo: {tiempo_total:.1f}s\n")

print("\n==================== TABLA COMPARATIVA FINAL ====================")
print(f"{'Modelo':<10} | {'Optimizador':<10} | {'Acc Promedio':<18} | {'Val Loss':<10} | {'Tiempo':<8}")
print("-" * 68)
for arq, opt, m_acc, s_acc, m_loss, t in resultados_globales:
    print(f"{arq.upper():<10} | {opt:<10} | {m_acc:6.2f}% (±{s_acc:4.2f}%) | {m_loss:<10.4f} | {t:6.1f}s")