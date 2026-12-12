import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import matplotlib.pyplot as plt

# 1. Configuración y carga del modelo ganador
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

clases = [
    'FM-ED', 'FM-LD', 'FM-MD', 'FM-OM', 'FM-SD',
    'HF-ED', 'HF-LD', 'HF-MD', 'HF-OM', 'HF-SD',
    'RJ-ED', 'RJ-LD', 'RJ-MD', 'RJ-OM', 'RJ-SD'
]

modelo = models.mobilenet_v3_small(weights=None)
num_caracteristicas = modelo.classifier[3].in_features
modelo.classifier[3] = nn.Linear(num_caracteristicas, len(clases))
ruta_modelo = os.path.join("models", "mejor_modelo_small_AdamW.pth")
modelo.load_state_dict(torch.load(ruta_modelo, map_location=device))
modelo = modelo.to(device)
modelo.eval()

# 2. Configurar Grad-CAM en la última capa convolucional
cam = GradCAM(model=modelo, target_layers=[modelo.features[-1]])

transformacion = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def analizar_imagen(ruta):
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontró la imagen: {ruta}")

    imagen_pil = Image.open(ruta).convert('RGB')
    imagen_rgb = cv2.resize(np.array(imagen_pil), (224, 224))
    imagen_float = np.float32(imagen_rgb) / 255.0

    tensor_entrada = transformacion(imagen_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(modelo(tensor_entrada), dim=1)[0]
        idx_pred = torch.argmax(probs).item()
        clase_pred = clases[idx_pred]
        confianza = probs[idx_pred].item() * 100

    mapa_grises = cam(input_tensor=tensor_entrada, targets=None)[0]
    superposicion = show_cam_on_image(imagen_float, mapa_grises, use_rgb=True)

    return imagen_rgb, superposicion, clase_pred, confianza

# 3. Seleccionar una imagen buena (acierto) y una mala (error en test)
casos = [
    {
        "titulo": "CASO ACIERTO (Etapa temprana RJ)",
        "ruta": "./dataset/test/RJ-ED/RJ-ED_1.jpg",
        "real": "RJ-ED",
        "color": "#1b7837"
    },
    {
        "titulo": "CASO ERROR (Solapamiento espectral en FM)",
        "ruta": "./dataset/test/FM-ED/FM-ED_9.jpg",
        "real": "FM-ED",
        "color": "#b2182b"
    }
]

# 4. Generar figura comparativa 2x2 de alta resolución
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
fig.suptitle(
    "Interpretabilidad Grad-CAM (MobileNetV3-Small) - Conjunto Test",
    fontsize=13, fontweight="bold"
)

for fila, caso in enumerate(casos):
    orig, gradcam_img, pred, conf = analizar_imagen(caso["ruta"])
    nombre_archivo = os.path.basename(caso["ruta"])

    # Columna izquierda: Imagen original
    axes[fila, 0].imshow(orig)
    axes[fila, 0].set_title(
        f"{caso['titulo']}\nArchivo: {nombre_archivo} | Real: {caso['real']}",
        fontsize=10, fontweight="bold", color=caso["color"]
    )
    axes[fila, 0].axis("off")

    # Columna derecha: Mapa de calor Grad-CAM
    axes[fila, 1].imshow(gradcam_img)
    axes[fila, 1].set_title(
        f"Mapa de Activación Grad-CAM\nPredicción: {pred} ({conf:.1f}%)",
        fontsize=10, fontweight="bold", color=caso["color"]
    )
    axes[fila, 1].axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.94])
DIR_FIGURAS = os.path.join("results", "figuras")
os.makedirs(DIR_FIGURAS, exist_ok=True)
ruta_figura = os.path.join(DIR_FIGURAS, "comparativa_gradcam_test.png")
plt.savefig(ruta_figura, dpi=300)
print(f"¡Listo! Figura comparativa guardada como '{ruta_figura}'")