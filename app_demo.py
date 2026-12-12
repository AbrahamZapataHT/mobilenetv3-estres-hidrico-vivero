import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import gradio as gr

# 1. Configuración y carga de modelos
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

with open("models/clases_especies.json", "r", encoding="utf-8") as f:
    clases_especies = json.load(f)
    if isinstance(clases_especies, dict):
        clases_especies = [clases_especies[str(i)] for i in range(len(clases_especies))]

clases_estres = [
    'FM-ED', 'FM-LD', 'FM-MD', 'FM-OM', 'FM-SD',
    'HF-ED', 'HF-LD', 'HF-MD', 'HF-OM', 'HF-SD',
    'RJ-ED', 'RJ-LD', 'RJ-MD', 'RJ-OM', 'RJ-SD'
]

mapa_estres = {
    "OM": "Humedad Óptima (Sin estrés)",
    "LD": "Estrés Hídrico Leve",
    "MD": "Estrés Hídrico Moderado",
    "SD": "Estrés Hídrico Severo",
    "ED": "Estrés Hídrico Extremo"
}

def cargar_mobilenet(ruta_pth, num_clases):
    modelo = models.mobilenet_v3_small(weights=None)
    modelo.classifier[3] = nn.Linear(modelo.classifier[3].in_features, num_clases)
    modelo.load_state_dict(torch.load(ruta_pth, map_location=device))
    modelo.to(device)
    modelo.eval()
    return modelo

print(f"Cargando modelos en {device}...")
modelo_especies = cargar_mobilenet("models/modelo_identificador_especies.pth", len(clases_especies))
modelo_estres = cargar_mobilenet("models/mejor_modelo_small_AdamW.pth", len(clases_estres))
print("Modelos cargados correctamente.")

# 2. Función de inferencia en cascada
@torch.no_grad()
def analizar_planta(imagen, umbral_confianza):
    if imagen is None:
        return "Sube una imagen para comenzar el análisis.", {}, {}

    img_rgb = imagen.convert("RGB")
    tensor = transform(img_rgb).unsqueeze(0).to(device)

    # --- ETAPA 1: Clasificador de 48 especies ---
    probs_esp = F.softmax(modelo_especies(tensor), dim=1)[0]
    top3_prob, top3_idx = torch.topk(probs_esp, 3)

    dict_especies = {
        clases_especies[idx.item()]: float(prob.item())
        for prob, idx in zip(top3_prob, top3_idx)
    }

    especie_top = clases_especies[top3_idx[0].item()]
    conf_top = top3_prob[0].item()

    es_trigo = "wheat" in especie_top.lower() or "trigo" in especie_top.lower()

    if not es_trigo:
        resumen = (
            f"### Planta Ornamental / Otra Especie Detectada\n"
            f"- **Especie:** {especie_top} (`{conf_top*100:.2f}%`)\n"
            f"- **Etapa 2 (Especialista):** No activada (solo aplica a `Wheat`)."
        )
        return resumen, dict_especies, {}

    if conf_top < umbral_confianza:
        resumen = (
            f"### Posible Trigo con Baja Confianza\n"
            f"- **Especie:** {especie_top} (`{conf_top*100:.2f}%`, bajo el umbral de `{umbral_confianza*100:.0f}%`)\n"
            f"- **Etapa 2 (Especialista):** Detenida por seguridad. Prueba con otra foto más clara."
        )
        return resumen, dict_especies, {}

    # --- ETAPA 2: Modelo Especialista en Estrés Hídrico (Trigo) ---
    probs_est = F.softmax(modelo_estres(tensor), dim=1)[0]
    top3_est_prob, top3_est_idx = torch.topk(probs_est, 3)

    dict_estres = {
        clases_estres[idx.item()]: float(prob.item())
        for prob, idx in zip(top3_est_prob, top3_est_idx)
    }

    clase_top = clases_estres[top3_est_idx[0].item()]
    conf_est_top = top3_est_prob[0].item()
    etapa, nivel = clase_top.split("-")
    descripcion_nivel = mapa_estres.get(nivel, nivel)

    resumen = (
        f"### Trigo Detectado — Diagnóstico Completo\n"
        f"- **Etapa 1 (Especie):** `{especie_top}` (`{conf_top*100:.2f}%`)\n"
        f"- **Etapa 2 (Especialista):** `{clase_top}` (`{conf_est_top*100:.2f}%`)\n"
        f"- **Etapa Fenológica:** `{etapa}`\n"
        f"- **Estado Hídrico:** **{descripcion_nivel}**"
    )
    return resumen, dict_especies, dict_estres

# 3. Interfaz web con Gradio
with gr.Blocks(title="Demo Pipeline MobileNetV3 - Vivero") as demo:
    gr.Markdown("# Pipeline en Cascada: Identificación de Especies y Estrés Hídrico")
    gr.Markdown(
        "Sube la foto de una planta. **Etapa 1** identifica entre 48 especies; "
        "si detecta **Wheat (Trigo)**, activa automáticamente la **Etapa 2** para evaluar estrés hídrico."
    )

    with gr.Row():
        with gr.Column(scale=1):
            entrada_img = gr.Image(type="pil", label="Sube o arrastra una imagen")
            slider_umbral = gr.Slider(
                minimum=0.30, maximum=0.95, value=0.70, step=0.05,
                label="Umbral mínimo de confianza para activar Etapa 2"
            )
            btn_analizar = gr.Button("Analizar Imagen", variant="primary")

        with gr.Column(scale=1):
            salida_resumen = gr.Markdown("Sube una imagen y presiona **Analizar Imagen**.")
            salida_especies = gr.Label(num_top_classes=3, label="Etapa 1: Top 3 Especies")
            salida_estres = gr.Label(num_top_classes=3, label="Etapa 2: Estrés Hídrico (Solo Trigo)")

    btn_analizar.click(
        fn=analizar_planta,
        inputs=[entrada_img, slider_umbral],
        outputs=[salida_resumen, salida_especies, salida_estres]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)