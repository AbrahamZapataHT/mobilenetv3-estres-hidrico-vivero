import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1. Configuración general
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Iniciando entrenamiento PRO en: {device}")

# Data Augmentation para evitar sobreajuste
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

# Cargar Datasets
ruta_base = './dataset'
train_dataset = datasets.ImageFolder(root=f'{ruta_base}/train', transform=train_transforms)
val_dataset = datasets.ImageFolder(root=f'{ruta_base}/val', transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
clases = train_dataset.classes

# 2. Configurar Modelo
modelo = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
for param in modelo.parameters():
    param.requires_grad = False
num_caracteristicas = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(num_caracteristicas, len(clases))
modelo = modelo.to(device)

criterio = nn.CrossEntropyLoss()
optimizador = optim.Adam(modelo.classifier[3].parameters(), lr=0.001)

# 3. Configuración del Entrenamiento y Early Stopping
epocas_maximas = 50
paciencia = 7  # Si no mejora en 7 épocas, se detiene
mejor_val_loss = float('inf')
epocas_sin_mejora = 0

# Historial para los gráficos
historial = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

print("\n--- Iniciando Entrenamiento (Máx 50 épocas con Early Stopping) ---")
for epoca in range(epocas_maximas):
    # --- FASE DE ENTRENAMIENTO ---
    modelo.train()
    perdida_train, correctos_train = 0.0, 0
    for imagenes, etiquetas in train_loader:
        imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)
        optimizador.zero_grad()
        salidas = modelo(imagenes)
        perdida = criterio(salidas, etiquetas)
        perdida.backward()
        optimizador.step()
        
        perdida_train += perdida.item() * imagenes.size(0)
        _, predicciones = torch.max(salidas, 1)
        correctos_train += torch.sum(predicciones == etiquetas.data)
        
    acc_train = (correctos_train.double() / len(train_dataset)).item()
    loss_train = perdida_train / len(train_dataset)
    
    # --- FASE DE VALIDACIÓN ---
    modelo.eval()
    perdida_val, correctos_val = 0.0, 0
    with torch.no_grad():
        for imagenes, etiquetas in val_loader:
            imagenes, etiquetas = imagenes.to(device), etiquetas.to(device)
            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)
            
            perdida_val += perdida.item() * imagenes.size(0)
            _, predicciones = torch.max(salidas, 1)
            correctos_val += torch.sum(predicciones == etiquetas.data)
            
    acc_val = (correctos_val.double() / len(val_dataset)).item()
    loss_val = perdida_val / len(val_dataset)
    
    # Guardar métricas para el gráfico
    historial['train_loss'].append(loss_train)
    historial['val_loss'].append(loss_val)
    historial['train_acc'].append(acc_train)
    historial['val_acc'].append(acc_val)
    
    print(f"Época {epoca+1:02d}/{epocas_maximas} | "
          f"Train Loss: {loss_train:.4f} Acc: {acc_train:.4f} | "
          f"Val Loss: {loss_val:.4f} Acc: {acc_val:.4f}")
    
    # --- EARLY STOPPING Y GUARDADO ---
    if loss_val < mejor_val_loss:
        mejor_val_loss = loss_val
        epocas_sin_mejora = 0
        torch.save(modelo.state_dict(), "modelo.pth")
        print("   -> Mejor modelo guardado.")
    else:
        epocas_sin_mejora += 1
        if epocas_sin_mejora >= paciencia:
            print(f"\n[!] Detención Temprana activada en la época {epoca+1}.")
            print("El modelo dejó de aprender conceptos nuevos.")
            break

# 4. Generar Gráfico de Aprendizaje
plt.figure(figsize=(12, 5))
# Gráfico de Pérdida (Error)
plt.subplot(1, 2, 1)
plt.plot(historial['train_loss'], label='Train Loss')
plt.plot(historial['val_loss'], label='Val Loss')
plt.title('Curva de Pérdida (Error)')
plt.legend()
# Gráfico de Precisión (Accuracy)
plt.subplot(1, 2, 2)
plt.plot(historial['train_acc'], label='Train Accuracy')
plt.plot(historial['val_acc'], label='Val Accuracy')
plt.title('Curva de Precisión')
plt.legend()
plt.tight_layout()
plt.savefig('curvas_entrenamiento.png', dpi=300)
print("\n¡Entrenamiento finalizado! Gráficos guardados en 'curvas_entrenamiento.png'")