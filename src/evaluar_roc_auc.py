import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

# 1. Configuración y carga del dataset de prueba
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ruta_modelo = os.path.join("models", "mejor_modelo_small_AdamW.pth")
ruta_test = "./dataset/test"

# Rutas de salida (relativas a la raíz del repositorio)
DIR_REPORTES = os.path.join("results", "reportes")
DIR_FIGURAS = os.path.join("results", "figuras")
os.makedirs(DIR_REPORTES, exist_ok=True)
os.makedirs(DIR_FIGURAS, exist_ok=True)
RUTA_REPORTE = os.path.join(DIR_REPORTES, "reporte_roc_auc.txt")
RUTA_ROC = os.path.join(DIR_FIGURAS, "curvas_roc_test.png")

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(root=ruta_test, transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
clases = test_dataset.classes
n_clases = len(clases)

# 2. Cargar modelo ganador
modelo = models.mobilenet_v3_small(weights=None)
in_features = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(in_features, n_clases)
modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
modelo = modelo.to(device)
modelo.eval()

# 3. Obtener probabilidades (Softmax) sobre dataset/test
y_real = []
y_probs = []

with torch.no_grad():
    for imgs, lbls in test_loader:
        imgs = imgs.to(device)
        salidas = modelo(imgs)
        probs = F.softmax(salidas, dim=1)
        
        y_real.extend(lbls.numpy())
        y_probs.extend(probs.cpu().numpy())

y_real = np.array(y_real)
y_probs = np.array(y_probs)
y_real_bin = label_binarize(y_real, classes=list(range(n_clases)))

# 4. Calcular métricas ROC-AUC globales (One-vs-Rest)
auc_macro = roc_auc_score(y_real, y_probs, multi_class='ovr', average='macro')
auc_micro = roc_auc_score(y_real_bin, y_probs, average='micro')
auc_ovo = roc_auc_score(y_real, y_probs, multi_class='ovo', average='macro')

fpr, tpr, roc_auc = {}, {}, {}
for i in range(n_clases):
    fpr[i], tpr[i], _ = roc_curve(y_real_bin[:, i], y_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# 5. Imprimir y guardar reporte numérico
lineas = [
    "=======================================================",
    f"EVALUACIÓN ROC-AUC EN CONJUNTO TEST ({len(test_dataset)} imágenes)",
    "=======================================================",
    f"ROC-AUC Macro (OvR) : {auc_macro:.4f}",
    f"ROC-AUC Micro (OvR) : {auc_micro:.4f}",
    f"ROC-AUC Macro (OvO) : {auc_ovo:.4f}",
    "-------------------------------------------------------",
    "ROC-AUC Individual por Clase (One-vs-Rest):"
]

for i, nombre in enumerate(clases):
    lineas.append(f"  {nombre:<8} : {roc_auc[i]:.4f}")
lineas.append("=======================================================")

reporte_texto = "\n".join(lineas)
print("\n" + reporte_texto + "\n")

with open(RUTA_REPORTE, "w", encoding="utf-8") as f:
    f.write(reporte_texto + "\n")

# 6. Graficar Curvas ROC separadas por etapa fenológica (FM, HF, RJ)
etapas = ['FM', 'HF', 'RJ']
colores = {'OM': '#2ca02c', 'LD': '#1f77b4', 'MD': '#ff7f0e', 'SD': '#d62728', 'ED': '#9467bd'}

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
fig.suptitle(
    f'Curvas ROC (One-vs-Rest) - MobileNetV3-Small | Macro AUC: {auc_macro:.4f} | Micro AUC: {auc_micro:.4f}',
    fontsize=13, fontweight='bold'
)

for idx_ax, etapa in enumerate(etapas):
    ax = axes[idx_ax]
    for i, nombre in enumerate(clases):
        if nombre.startswith(etapa + '-'):
            nivel = nombre.split('-')[1]
            ax.plot(
                fpr[i], tpr[i],
                color=colores.get(nivel, None),
                lw=2,
                label=f'{nombre} (AUC = {roc_auc[i]:.3f})'
            )
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6, label='Azar (AUC = 0.500)')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel('Tasa de Falsos Positivos (FPR)')
    if idx_ax == 0:
        ax.set_ylabel('Tasa de Verdaderos Positivos (TPR)')
    ax.set_title(f'Etapa Fenológica: {etapa}')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(RUTA_ROC, dpi=300)
print(f"Archivos guardados: '{RUTA_REPORTE}' y '{RUTA_ROC}'")