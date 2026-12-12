import os
import hashlib
from PIL import Image

def obtener_sha256(ruta):
    hasher = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for bloque in iter(lambda: f.read(4096), b""):
            hasher.update(bloque)
    return hasher.hexdigest()

def obtener_ahash(ruta, tamano=8):
    # Calcula una huella perceptual resistente a cambios de resolución o compresión
    with Image.open(ruta) as img:
        img = img.convert("L").resize((tamano, tamano), Image.Resampling.LANCZOS)
        pixeles = list(img.getdata())
        promedio = sum(pixeles) / len(pixeles)
        bits = "".join(['1' if p > promedio else '0' for p in pixeles])
        return hex(int(bits, 2))[2:].zfill(16)

def escanear_dataset(carpeta_raiz):
    hashes_exactos = {}
    hashes_visuales = {}
    duplicados_exactos = []
    duplicados_visuales = []
    total_imagenes = 0

    extensiones_validas = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    for raiz, _, archivos in os.walk(carpeta_raiz):
        for archivo in archivos:
            if archivo.lower().endswith(extensiones_validas):
                total_imagenes += 1
                ruta_completa = os.path.join(raiz, archivo)
                ruta_relativa = os.path.relpath(ruta_completa, carpeta_raiz)

                # 1. Revisión exacta (byte por byte)
                h_exacto = obtener_sha256(ruta_completa)
                if h_exacto in hashes_exactos:
                    duplicados_exactos.append((hashes_exactos[h_exacto], ruta_relativa))
                else:
                    hashes_exactos[h_exacto] = ruta_relativa

                # 2. Revisión visual (perceptual)
                try:
                    h_visual = obtener_ahash(ruta_completa)
                    if h_visual in hashes_visuales:
                        # Evitar reportar dos veces si ya cayó como exacto
                        if (hashes_visuales[h_visual], ruta_relativa) not in duplicados_exactos:
                            duplicados_visuales.append((hashes_visuales[h_visual], ruta_relativa))
                    else:
                        hashes_visuales[h_visual] = ruta_relativa
                except Exception as e:
                    print(f"[Error leyendo imagen] {ruta_relativa}: {e}")

    print(f"=== REPORTE DE AUDITORÍA DEL DATASET ({carpeta_raiz}) ===")
    print(f"Total de imágenes analizadas: {total_imagenes}\n")

    print(f"1. DUPLICADOS EXACTOS ENCONTRADOS: {len(duplicados_exactos)}")
    for orig, dup in duplicados_exactos:
        print(f"   [EXACTO] {orig}  <--->  {dup}")

    print(f"\n2. DUPLICADOS VISUALES / CASI IDÉNTICOS: {len(duplicados_visuales)}")
    for orig, dup in duplicados_visuales:
        print(f"   [VISUAL] {orig}  <--->  {dup}")

    if not duplicados_exactos and not duplicados_visuales:
        print("\n¡Dataset limpio! No se encontraron imágenes repetidas.")

if __name__ == "__main__":
    # Cambia './dataset' si tu carpeta tiene otro nombre
    escanear_dataset('./dataset')