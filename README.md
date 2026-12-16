# Unmask — Separador de Overlays Semitransparentes en Video

Herramienta en Python para separar los dos elementos de un video cuando una imagen, logo o marca de agua **estática y semitransparente** fue superpuesta sobre un **video en movimiento** mediante composición alpha estándar:

$$C(x, y, t) = \alpha(x, y) \cdot F(x, y) + (1 - \alpha(x, y)) \cdot B(x, y, t)$$

A partir únicamente del video final, el programa estima $\alpha(x, y)$ y el color $F(x, y)$, e invierte la mezcla para producir:

1. **`clean_background.mp4`**: el video de fondo limpio (conservando resolución, FPS y audio original).
2. **`overlay.png`**: la capa superpuesta extraída con canal de transparencia (RGBA).
3. **`overlay_cropped.png`**: la capa superpuesta recortada a su caja delimitadora.
4. **`alpha_mask.png`**: visualización en escala de grises de la opacidad estimada.
5. **`comparison.mp4`** *(opcional con `--preview`)*: video lado a lado comparando original, fondo limpio y capa extraída.

## Requisitos

- Python 3.10+
- `ffmpeg` y `ffprobe` instalados en el sistema (`brew install ffmpeg`)
- Dependencias Python (`numpy`, `pillow`)

Si ya usas el entorno virtual creado en el proyecto:

```bash
.venv/bin/python unmask.py --help
```

O para instalar dependencias en otro entorno:

```bash
pip install -r requirements.txt
```

## Interfaz de escritorio forense (`unmask_gui.py`)

Puedes abrir la estación forense nativa (PySide6 / Qt6) con visor cuádruple, cortina split-screen, termografía alpha, dibujo interactivo de ROI, verificación SHA-256 y exportación de reporte de cadena de custodia:

```bash
.venv/bin/python unmask_gui.py
```

O cargando un video directamente al abrir:

```bash
.venv/bin/python unmask_gui.py test_videos/03_compresion_baja.mp4
```

## Uso básico por consola (`unmask.py`)

### Detección automática
```bash
.venv/bin/python unmask.py mi_video.mp4
```

### Indicando región aproximada (`--roi X,Y,ANCHO,ALTO`)
Si sabes aproximadamente dónde está la marca o imagen superpuesta, pasar `--roi` mejora la precisión de la estimación del fondo y acelera el proceso:

```bash
.venv/bin/python unmask.py mi_video.mp4 --roi 50,40,320,140 --preview -o salida
```

### Usando una máscara binaria (`--mask`) o opacidad conocida (`--fixed-alpha`)
```bash
.venv/bin/python unmask.py mi_video.mp4 --mask mascara.png --fixed-alpha 0.35
```

## Opciones principales

- `-o, --output-dir`: carpeta de salida (por defecto `output_<nombre_video>`).
- `--roi X,Y,ANCHO,ALTO`: caja delimitadora aproximada del overlay.
- `--mask RUTA`: imagen binaria donde blanco indica la región del overlay.
- `--samples N`: cantidad de fotogramas muestreados para estimar la capa (por defecto `120`).
- `--max-alpha A`: tope de opacidad permitido (por defecto `0.94`) para no amplificar demasiado el ruido de compresión.
- `--alpha-threshold T`: opacidad mínima para modificar un píxel (por defecto `0.025`).
- `--fixed-alpha A`: fuerza una opacidad uniforme conocida (ej. `0.40`).
- `--full-screen`: activa el solucionador para overlays que cubren el 100 % de la pantalla (también se activa automáticamente si el `--roi` o máscara cubre $\ge 95\,\%$ del cuadro).
- `--crf N`: calidad H.264 de salida (`16` por defecto; menor = más calidad).
- `--format {mp4,mkv,mov}`: formato contenedor de salida (por defecto `mp4`).
- `--preview`: genera `comparison.mp4`.

## Limitaciones esperadas

- El overlay debe ser **estático y semitransparente** ($\alpha < 1$); si es 100 % opaco, los píxeles de abajo no existen en el archivo.
- El fondo detrás del overlay necesita **movimiento** a lo largo del video para poder distinguir la estadística del fondo frente a la capa fija.
- En opacidades muy altas (por ejemplo $\alpha > 0.85$) con compresión fuerte (H.264/H.265), la inversión matemática amplifica los artefactos de compresión en esa zona.

