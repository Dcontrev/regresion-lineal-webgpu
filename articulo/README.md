# Artículo científico — Paso 3 (Springer LNCS)

Artículo en español. La versión en inglés, humanizada, se conserva en
`articulo-en.typ`; `articulo.typ.bak` es el respaldo anterior a la
humanización.

## Archivos

- `articulo.typ` — fuente Typst del artículo en español (estilo
  LNCS-like: dos columnas, serif, títulos numerados).
- `articulo-en.typ` — versión en inglés del artículo (humanizada).
- `articulo.pdf` — artículo compilado en español (13 páginas,
  verificado con `pdfinfo`).
- `figs/` — figuras usadas por el artículo (copias de
  `benchmark/plots/` más `tiempo_vs_N_david.png`, generada a partir
  de los datos reales de David en `results_webgpu_david.csv`).

## Cómo recompilar

```bash
# Instalar Typst 0.14 o posterior, por ejemplo:
#   https://github.com/typst/typst/releases
typst compile articulo.typ articulo.pdf
```

No se requieren paquetes externos de Typst; las figuras se incluyen
desde `figs/`.

## Contenido (verificado)

- 13 páginas (requisito del proyecto: 12–15).
- Resumen estructurado: 240 palabras (requisito: 150–250; cada
  expresión matemática cuenta como un token).
- 6 palabras clave en español (requisito: 4–6).
- Estructura LNCS: Título, Autores, Resumen, Palabras clave,
  1 Introducción, 2 Trabajo relacionado,
  3 Arquitectura de la Regresión Lineal Vectorizada en WebGPU,
  4 Configuración experimental y evaluación, 5 Discusión,
  6 Conclusiones y trabajo futuro, Apéndice A (reproducibilidad),
  Referencias.
- 18 referencias en formato Vancouver/LNCS, todas reales y
  verificables (especificaciones W3C de WebGPU/WGSL, TensorFlow,
  TensorFlow.js, PyTorch, NumPy, etc.). No se inventó ninguna cita
  ni DOI. Los títulos de las referencias se mantienen en su idioma
  original.
- Tablas 1–7 y Figuras 1–4 con los números reales de los pasos 1 y 2
  y de las mediciones de David (5 casos, Intel Gen-9). Aceleraciones
  calculadas: S frente a TensorFlow CPU = 0.27, 0.36, 0.47, 0.26, 0.48.
- Ningún número, fórmula, tabla, figura ni referencia cambió en la
  traducción, salvo una corrección: en la Tabla 5, la fila de
  $N = 10^6$ traía un «50» de más (las épocas) colado como celda; se
  quitó esa celda y la fila quedó con sus 7 valores correctos
  (26.53 ms/época en WebGPU, etc.).

## Placeholders que debe completar David antes de entregar

- **[Nombre del autor]** en el título (y `[correo del autor]`).
- **[Afiliación, Institución]** bajo el nombre.
- **Enlace al repositorio público de GitHub** en el Apéndice A
  (actualmente dice que lo añadirá el autor al entregar).

La especificación de su laptop ya está completa en la Sección 4.1:
Dell Latitude 5401, Intel Core i5-9300H @ 2.40 GHz, 16.0 GB de RAM
(2667 MHz), GPU integrada Intel UHD Graphics 630, Windows 10
Version 22H2 (Build 19045.6466) y Google Chrome 158.0.8127.108
(64 bits, V8 15.8.62.84).

## Limitaciones documentadas en el artículo (Sección 5)

1. Las mediciones de TensorFlow/NumPy se hicieron en una VM AMD EPYC
   4 vCPU sin GPU; las de WebGPU, en la máquina de David (Intel Gen-9).
   NO es la comparación en la misma máquina física que pedía el
   proyecto: las aceleraciones son indicativas, no estrictas.
2. No se alcanzó punto de equilibrio en el rango probado: WebGPU fue
   más lento que TensorFlow CPU en los 5 casos.
3. TensorFlow.js no se midió; queda como trabajo futuro, sin números
   inventados.
4. La transferencia del primer caso (550.1 ms) es anómala frente a
   los demás (5.7–166.6 ms) y se documenta como variabilidad.
