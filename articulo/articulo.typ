// ============================================================================
// Proyecto Final M01 ML 2026-B — Paso 3: Articulo cientifico (Springer LNCS)
// Formato: Typst, estilo LNCS-like (dos columnas, serif, titulos numerados).
// Compilar con:  typst compile articulo.typ articulo.pdf
// Versión en español. La versión en inglés, humanizada, se conserva en
// articulo-en.typ. Los numeros, tablas y figuras provienen de los pasos 1 y 2
// y de las mediciones reales de David (results_webgpu_david.csv). Nada de los
// resultados de WebGPU/TensorFlow.js fue inventado.
// ============================================================================

#set page(paper: "a4", margin: (top: 2.2cm, bottom: 2.2cm, left: 2cm, right: 2cm))
#set text(font: "Liberation Serif", size: 10pt, lang: "es")
#set par(justify: true, leading: 0.65em, first-line-indent: 1em)
#set heading(numbering: "1.")
#show heading: it => {
  set text(size: 11pt, weight: "bold")
  set par(first-line-indent: 0em)
  v(0.6em)
  it
  v(0.2em)
}
#show figure.caption: it => {
  set text(size: 8.5pt)
  set par(first-line-indent: 0em, justify: true)
  it
}
#show table: set text(size: 8pt)
#show table.cell: set par(first-line-indent: 0em, leading: 0.4em)

// ---------- Title block (single column) ----------
#align(center)[
  #text(size: 17pt, weight: "bold")[
    Regresión Lineal Vectorizada en WebGPU:\
    Una Implementación en WGSL y Evaluación\
    de Rendimiento frente a TensorFlow
  ]
  #v(0.8em)
  #text(size: 11pt)[David Contreras Vizcaino #super("1")]
  #v(0.4em)
  #text(size: 9.5pt)[#super("1") Matrícula M261131050 — Aprendizaje Automático (MPIA0101), Proyecto Final M01 ML 2026-B \
  M261131050\@gamadero.tecnm.mx]
]
#v(0.8em)

#align(center)[#text(size: 11pt, weight: "bold")[Resumen]]
#text(size: 9.5pt)[
  *Contexto.* Ejecutar aprendizaje automático en el navegador promete cómputo en el borde privado y sin instalación, pero la web careció de una API de cómputo GPU de bajo nivel y portátil. WebGPU, con su lenguaje WGSL, cierra esa brecha, aunque falta evidencia sobre su velocidad en cargas clásicas. *Objetivo.* Diseñamos, implementamos y evaluamos una regresión lineal vectorizada, entrenada por descenso de gradiente por lotes en WebGPU/WGSL nativo, y la comparamos con TensorFlow (CPU) y NumPy con la misma fórmula, datos y protocolo. *Métodos.* Cuatro kernels WGSL implementan la predicción, el gradiente, la reducción del error cuadrático medio y la actualización de parámetros en fp32, con buffers explícitos y reducciones en memoria compartida. Los datos sintéticos abarcan $N = 10^3$ a $10^6$ instancias y $D = 2$ a $100$ características, con semillas fijas, $alpha = 0.1$ y hasta 100 épocas. *Resultados.* Todas las implementaciones convergen al nivel de ruido irreducible (MSE $approx 0.010$, $R^2 > 0.99$), así que coinciden numéricamente. En una GPU integrada Intel Gen-9, sin embargo, WebGPU fue más lenta que TensorFlow CPU en los cinco casos medidos (aceleración $S = 0.26$–$0.48$), sin punto de equilibrio: un warm-up fijo de 470.3 ms y la transferencia dominan las cargas pequeñas. *Conclusiones.* WebGPU/WGSL nativo es una forma correcta y viable de ejecutar regresión lineal en el navegador, pero en hardware integrado el arranque y la transferencia pesan más que el cómputo paralelo; si existe un punto de equilibrio, está más allá de $N = 10^6$ para $D = 10$.
]
#v(0.4em)
#text(size: 9.5pt)[*Palabras clave:* WebGPU · WGSL · regresión lineal · descenso de gradiente · GPGPU · TensorFlow]

#pagebreak()
#set page(columns: 2)
#set par(first-line-indent: 1em)

// ============================================================================
// 1. INTRODUCCIÓN
// ============================================================================
= Introducción

El aprendizaje automático se ha ido desplazando poco a poco del centro de datos al borde: la inferencia —y, cada vez más, también el entrenamiento— ocurre ahora en portátiles, teléfonos y navegadores, cerca de donde se generan los datos y donde más importan la privacidad, la latencia y la disponibilidad sin conexión. El navegador es el entorno de ejecución más extendido del mundo, pero durante años solo ofreció dos opciones poco atractivas para acelerar el cálculo numérico: JavaScript en la CPU, o WebGL, una API de gráficos reutilizada para cómputo de propósito general mediante fragment shaders y texturas. WebGL permitió que bibliotecas como TensorFlow.js llevaran el aprendizaje automático a la web, pero su modelo de programación —texturas como tensores, fragment shaders como kernels, sin compute shaders ni un modelo de memoria explícito— era un apaño, no un diseño.

WebGPU replantea ese compromiso. Estandarizada por el Grupo de Trabajo GPU for the Web del W3C, WebGPU expone una API de GPU moderna y explícita que se corresponde directamente con Vulkan, Metal y Direct3D 12, y viene con su propio lenguaje de shaders, WGSL, pensado para la seguridad, la portabilidad y la validación estática. Para el aprendizaje automático, lo decisivo es que WebGPU ofrece compute shaders, buffers de almacenamiento, workgroups con memoria compartida y un control fino sobre el lanzamiento y la sincronización, es decir, las primitivas que exige la programación GPGPU. Chrome y Edge incluyeron WebGPU por defecto en 2023, y Firefox y Safari les siguieron en 2025, así que hoy la API está ampliamente disponible en los navegadores de escritorio.

Nos planteamos una pregunta deliberadamente acotada y falsable: para el algoritmo de aprendizaje más sencillo y no trivial —la regresión lineal vectorizada entrenada por descenso de gradiente por lotes—, ¿puede una implementación nativa y escrita a mano en WebGPU/WGSL superar a la línea base estándar de TensorFlow en CPU y, en caso afirmativo, a partir de qué tamaño de problema? La regresión lineal es un buen instrumento para probarlo. Sus matemáticas son cerradas y no admiten ambigüedad, su costo por época es $O(N dot D)$, su convergencia se puede comprobar frente a la solución de mínimos cuadrados, y sus dos operaciones dominantes —un producto matriz-vector y un producto matriz transpuesta-vector— son justo los kernels que también necesitará cualquier modelo mayor. Si WebGPU no gana aquí, cualquier ventaja que tenga en modelos más grandes tiene que venir de otro lado, y hay que medirla, no darla por supuesta.

Nuestra contribución es triple. Primero, una implementación completa y sin dependencias de la regresión lineal vectorizada en WebGPU/WGSL, con cuatro kernels de cómputo, gestión explícita de buffers y un generador reproducible de datos sintéticos, publicada como código abierto. Segundo, un protocolo de benchmarking estricto —misma fórmula, mismos datos, mismas semillas, misma tasa de aprendizaje, mismo número de épocas, gradientes escritos a mano en todos los backends, sin optimizadores de alto nivel— aplicado a TensorFlow 2.22 (CPU) y NumPy con $N = 10^3$–$10^6$ y $D = 2$–$100$, con 90 entrenamientos medidos. Tercero, mediciones reales de WebGPU tomadas en Chrome sobre una GPU integrada Intel Gen-9, reportadas con honestidad, incluido el resultado negativo: no se alcanzó ningún punto de equilibrio en el rango evaluado, y analizamos por qué.

El resto del artículo se organiza como sigue. La Sección 2 revisa el trabajo relacionado sobre aprendizaje automático en la web y aceleración por GPU. La Sección 3 expone las matemáticas y la arquitectura en WGSL. La Sección 4 describe la configuración experimental y los resultados. La Sección 5 discute lo que encontramos —la aceleración, los costos fijos y las limitaciones, incluida la advertencia importante de que las mediciones de CPU y GPU no se tomaron en la misma máquina física—. La Sección 6 concluye y esboza el trabajo futuro.

// ============================================================================
// 2. TRABAJO RELACIONADO
// ============================================================================
= Trabajo relacionado

*Aprendizaje automático en el navegador.* El aprendizaje en el navegador, tal como lo conocemos, empezó con deeplearn.js y su sucesor TensorFlow.js. Smilkov y cols. describen una biblioteca que ejecuta modelos en el navegador y en Node.js, usando texturas de WebGL como almacenamiento de tensores y fragment shaders como kernels de cómputo, con una API compatible con el TensorFlow de Python. TensorFlow.js convirtió al navegador en una plataforma de ML de pleno derecho, pero su backend de WebGL hereda las limitaciones de una API de gráficos: sin compute shaders, con acceso indirecto a la memoria a través de texturas y con un control limitado sobre el paralelismo y la sincronización. Nuestro trabajo es distinto en su naturaleza: prescindimos por completo de la biblioteca y programamos la GPU directamente a través de WebGPU, así que lo que medimos es el rendimiento de la API y de nuestros kernels, no el de la capa de abstracción de un framework.

*WebGPU y WGSL.* La especificación de WebGPU define la API —adaptadores, dispositivos, colas, buffers, bind groups y pipelines de cómputo—, mientras que la especificación de WGSL define el lenguaje de shaders, un lenguaje con sabor a Rust, validado estáticamente, con espacios de direcciones explícitos (`storage`, `uniform`, `workgroup`) y sin comportamiento indefinido. Ambas especificaciones son las referencias normativas de este trabajo. Las implementaciones compilan WGSL a SPIR-V, DXIL o MSL en tiempo de ejecución: Dawn en los navegadores basados en Chromium y wgpu (naga) en Firefox. Esa portabilidad es una de las razones centrales de nuestra elección: el mismo módulo WGSL funciona, en principio, en cualquier navegador conforme, mientras que un programa CUDA solo funciona en hardware de NVIDIA.

*Aceleración por GPU del aprendizaje clásico.* La optimización basada en gradientes en GPU se entiende bien fuera del navegador. TensorFlow y PyTorch ofrecen kernels muy optimizados y ajustados por cada fabricante para las operaciones con matrices, y sus backends de CPU usan BLAS multihilo. Esa literatura vuelve una y otra vez a la misma lección: el costo fijo del framework domina los problemas pequeños, porque lanzar un kernel —o un grafo— cuesta una cantidad fija de tiempo que solo los problemas grandes pueden amortizar. Bottou y cols. analizan los métodos de optimización para aprendizaje a gran escala y el costo de evaluar el gradiente; Ruder revisa las variantes del descenso de gradiente y sus compromisos prácticos. Nuestro benchmark reproduce esa lección en un entorno nuevo y la cuantifica para WebGPU, donde los costos fijos son la compilación de shaders, la creación de pipelines y la transferencia del host al dispositivo.

*Metodología de benchmarking.* Comparar aceleradores con justicia exige controlar todas las variables salvo la que se está evaluando. Abadi y cols., al presentar TensorFlow, ya insistían en la medición reproducible y de extremo a extremo, por encima de los micro-benchmarks de operadores aislados. Seguimos ese principio: una fórmula, una especificación de conjunto de datos, una tasa de aprendizaje, gradientes escritos a mano en todos los backends y una referencia cerrada de mínimos cuadrados que permite comprobar la corrección con independencia de la velocidad. Mientras que otras evaluaciones de ML en la web solo reportan la latencia de inferencia, nosotros medimos el entrenamiento completo, incluidos el warm-up y la transferencia, porque son precisamente los costos que deciden si una GPU de navegador gana o pierde.

*Frameworks de inferencia en el borde y en el navegador.* ONNX Runtime Web y otros runtimes similares ya usan WebGPU como backend para inferencia. Complementan este trabajo: muestran que WebGPU se está convirtiendo en la vía estándar de aceleración para los modelos desplegados, mientras que nosotros medimos lo que cuesta entrenar un modelo desde cero en ese mismo entorno. La distinción entre entrenamiento e inferencia importa para el argumento de este artículo. La inferencia suele ser una única pasada hacia adelante, a menudo por lotes, en la que el modelo se carga una vez y el warm-up se amortiza entre muchas consultas; el entrenamiento repite las pasadas hacia adelante y hacia atrás durante muchas épocas, así que el costo por época domina y el warm-up es una fracción menor del total, o eso es lo que suele suponerse. Nuestras mediciones ponen a prueba esa suposición directamente y muestran que, para los tamaños de problema estudiados aquí, el warm-up no es en absoluto una fracción pequeña: con $N = 10^4$ supera el tiempo de entrenamiento. La computación en el borde suele justificarse por la privacidad —los datos nunca salen del dispositivo— y por la latencia —sin ida y vuelta a un servidor—. Ambas justificaciones sobreviven a nuestros resultados: el prototipo entrena por completo en el navegador, sin subir ningún dato a ninguna parte. Lo que no sobrevive es la suposición de que llevar el cómputo a la GPU del borde lo hace automáticamente más rápido. En hardware integrado, el borde puede ser más lento que una CPU, así que la decisión hay que tomarla por dispositivo, por tamaño de problema y por carga de trabajo, con mediciones como las que aquí reportamos.

// ============================================================================
// 3. ARQUITECTURA
// ============================================================================
= Arquitectura de la Regresión Lineal Vectorizada en WebGPU

== Formulación matemática

Consideramos el problema de regresión supervisada con $N$ instancias y $D$ características. Sea $X in RR^(N times (D+1))$ la matriz de diseño aumentada —las $D$ características más una columna de unos para el intercepto—, sea $y in RR^N$ el vector objetivo y sea $theta in RR^(D+1)$ el vector de parámetros. El modelo predice $hat(y) = X theta$, y el entrenamiento minimiza el error cuadrático medio

$ L(theta) = 1 / (2 N) dot || X theta - y ||^2 . $

El gradiente de esta pérdida es $nabla L(theta) = 1 / N dot X^T (X theta - y)$, y el descenso de gradiente por lotes actualiza los parámetros como

$ theta := theta - alpha / N dot X^T (X theta - y) , $

donde $alpha$ es la tasa de aprendizaje y $N$ es el número de instancias (denotado $m$ en la especificación del proyecto). Todo el cómputo de este trabajo se realiza en precisión simple (fp32). La solución cerrada de mínimos cuadrados $theta^* = (X^T X)^(-1) X^T y$ sirve como referencia independiente de corrección: una implementación correcta del descenso de gradiente tiene que converger a ella, y su MSE es el piso por debajo del cual ningún estimador puede bajar en un conjunto de datos dado.

Los datos sintéticos usados en todo el trabajo siguen una especificación fija y reproducible. Las características se extraen como $X_(i j) tilde cal(N)(0, 1)$; los parámetros verdaderos son $theta^"true"_j = ((j mod 5) - 2) dot 0.7$ para $j = 0, ..., D-1$, con intercepto $2.0$; y los objetivos son $y = X_"aug" theta^"true" + epsilon$ con $epsilon tilde cal(N)(0, 0.1^2)$. Por tanto, el nivel de ruido irreducible es $sigma^2 = 0.01$, y cualquier implementación que converja correctamente debe alcanzar MSE $approx 0.010$ y $R^2 > 0.99$. Los datos se generan con una semilla fija (42 por defecto, 42–44 para las repeticiones), así que todos los backends entrenan sobre la misma distribución y, para una semilla dada, sobre los mismos valores. El costo por época es $O(N dot D)$: un producto matriz-vector para predecir, un producto transpuesto para el gradiente y una reducción para el MSE.

== Arquitectura WGSL

La implementación es un único módulo WGSL con cuatro kernels de cómputo que comparten un bind group de ocho bindings, más un host en TypeScript/JavaScript que se encarga de la inicialización del dispositivo, la gestión de buffers y el bucle de entrenamiento. Ninguna biblioteca de aprendizaje automático realiza el cómputo en GPU —ni TensorFlow, ni ONNX Runtime, ni Brain.js—, solo WebGPU nativo y JavaScript plano. La Tabla 1 resume el diseño.

#figure(
  table(
    columns: (auto, 1fr, auto),
    inset: 6pt,
    align: (left, left, left),
    table.header([*Kernel*], [*Operación*], [*Paralelismo*]),
    [predict], [$hat(y) = X theta$; $r = hat(y) - y$], [1 hilo / instancia],
    [gradient], [$g = 1/N dot X^T r$], [1 workgroup (256 hilos) / parámetro],
    [mse_partial], [sumas parciales de $r^2$], [1 workgroup / bloque de 256 instancias],
    [update], [$theta := theta - alpha dot g$], [1 hilo / parámetro],
  ),
  caption: [Los cuatro kernels de cómputo WGSL. Todos usan fp32 y comparten un bind group de ocho bindings.],
) <tab-kernels>

Los ocho bindings son: (0) $X$ ($N times d$, storage, lectura), (1) $theta$ ($d$, storage, lectura-escritura), (2) $hat(y)$ ($N$, storage, lectura-escritura), (3) $y$ ($N$, storage, lectura), (4) residual $r$ ($N$, storage, lectura-escritura), (5) gradiente $g$ ($d$, storage, lectura-escritura), (6) sumas parciales ($ceil(N\/256)$, storage, lectura-escritura) y (7) parámetros ($N$, $d$, $alpha$) como uniform buffer, donde $d = D + 1$. En el host se crea un único bind-group layout explícito que se reutiliza en los cuatro pipelines de cómputo, lo que evita el costo y la superficie de error de tener un layout por kernel.

*Predict.* Un hilo por instancia calcula el producto punto de su fila de $X$ con $theta$ y escribe tanto la predicción como el residual. Este kernel está limitado por la memoria: recorre $X$ una vez por época, con $d$ operaciones de multiplicación y suma por fila.

*Gradient.* Se lanza un workgroup de 256 hilos por cada parámetro $j$. Cada hilo acumula $X_(i j) dot r_i$ sobre las filas, con paso de 256, y luego el workgroup reduce sus 256 sumas parciales en memoria compartida (`workgroup`) con un árbol binario (256 → 128 → … → 1), y el hilo 0 escribe $g_j = "sum" \/ N$. La reducción en memoria compartida es la optimización clave aquí: sustituye $N$ sumas atómicas a la memoria global por $log_2 256$ pasos en memoria compartida por workgroup.

*MSE.* Un workgroup por cada bloque de 256 instancias reduce $r_i^2$ en memoria compartida de la misma manera, y escribe una suma parcial por bloque. El host lee las $ceil(N\/256)$ sumas parciales —una transferencia diminuta— y las divide entre $N$. Leer el MSE en cada época añade una sincronización por época; es deliberado, porque hace observable la curva de convergencia, y su costo forma parte del tiempo por época medido.

*Update.* Un hilo por parámetro aplica $theta_j := theta_j - alpha dot g_j$. El factor $1\/N$ ya está incorporado en el kernel del gradiente, así que la actualización es una única operación de multiplicación y resta fusionada.

El pipeline del host (Listado 1) sigue el ciclo de vida de WebGPU al pie de la letra: solicita un adaptador, solicita un dispositivo, compila el módulo WGSL y crea los cuatro pipelines de cómputo (esto es el warm-up, que se mide por separado), asigna los buffers de almacenamiento y uniform, sube $X$, $y$, el $theta$ inicial $= 0$ y los parámetros con `queue.writeBuffer`, y luego, en cada época, codifica `predict`, `gradient`, `mse_partial` y `update` en command buffers, los envía y espera a `queue.onSubmittedWorkDone()` antes de leer las parciales del MSE. El warm-up, la transferencia y el tiempo por época se miden por separado con `performance.now()`, para poder analizar los tres costos por su cuenta, una distinción que resulta decisiva en la Sección 5.

#figure(
  ```js
  const adapter = await navigator.gpu.requestAdapter();
  const device  = await adapter.requestDevice();
  // compile WGSL module; create 4 compute pipelines (warm-up)
  device.queue.writeBuffer(xBuf, 0, X);       // X, y, theta, params
  await device.queue.onSubmittedWorkDone();   // transfer measured
  for (let epoch = 0; epoch < E; epoch++) {
    pass.dispatchWorkgroups(ceil(N / 256));   // predict
    pass.dispatchWorkgroups(d);               // gradient
    pass.dispatchWorkgroups(ceil(N / 256));   // mse_partial
    pass.dispatchWorkgroups(1);               // update
  }
  ```,
  caption: [Pipeline del host (abreviado). Código completo: src/main.js en el repositorio del proyecto.],
) <lst-host>

Conviene explicitar dos decisiones de diseño. Primero, el kernel del gradiente lanza solo $d$ workgroups, así que con $D$ pequeña infrautiliza la GPU: con $D = 10$, once workgroups no pueden saturar un adaptador con decenas de unidades de cómputo, y el bucle de filas con paso se vuelve sensible a la latencia. Esto es una propiedad de la estructura del algoritmo, no un error, y es una de las razones por las que las aceleraciones medidas en la Sección 4 quedan por debajo de uno. Segundo, la implementación se sincroniza con el host una vez por época para leer el MSE. Una implementación de producción leería la pérdida cada $k$ épocas, o no la leería; nosotros mantenemos la lectura por época porque el proyecto exige una curva de convergencia observable, y contamos su costo con honestidad.

== Verificación de corrección

Antes de confiar en ningún tiempo, verificamos las matemáticas con independencia de la GPU. Un script de NumPy (`verification.py`) replica exactamente la misma fórmula y la misma especificación de datos que los kernels WGSL, y comprueba el gradiente por diferencias finitas con $N = 50$, $D = 3$: el error absoluto máximo entre el gradiente analítico y el gradiente numérico es $2.32 dot 10^(-4)$, con el gradiente analítico $[1.6676, 0.3347, 0.5456, -1.6109]$ frente al numérico $[1.6675, 0.3345, 0.5459, -1.611]$, lo que confirma que $X^T r \/ N$ es el gradiente de $(1 \/ 2 N) || X theta - y ||^2$ y, por tanto, el gradiente que calcula el kernel `gradient`. El mismo script entrena después en cinco casos ($N = 10^3$–$10^5$, $D = 2$–$20$, $alpha = 0.1$) y converge en todos ellos a MSE $approx 0.010$ y $R^2 > 0.99$, con $max |theta - theta^"lstsq" | <= 0.0105$. El código del navegador se revisó sin GPU hasta donde es posible: `node --check` pasa para `src/main.js` y `src/data.js`; `src/data.js`, ejecutado en Node, genera el $theta^"true" = [-1.4, -0.7, 0, 2.0]$ esperado para $D = 3$, semilla 42; todos los identificadores de elementos que usa `src/main.js` existen en `index.html`; los cuatro kernels y los ocho bindings coinciden entre `src/shaders.wgsl` y `src/main.js`; y un servidor HTTP local devuelve HTTP 200 para los cuatro archivos. Lo que ese entorno no pudo verificar —y lo dijimos en su momento— es la ejecución de WebGPU en sí: no había GPU, ni navegador con WebGPU, ni validador de WGSL (naga/tint) en la máquina virtual donde se escribió el código, así que la compilación de shaders y el entrenamiento en GPU tuvieron que probarse en la máquina del autor, donde después funcionaron correctamente (Sección 4.4). Una advertencia más pertenece a este apartado: el generador de JavaScript usa mulberry32 y la verificación en Python usa `default_rng(42)`, así que los dos conjuntos de datos no son idénticos bit a bit para la misma semilla; comparten la distribución, los parámetros verdaderos y el algoritmo, y la comparación válida entre ellos es la convergencia, no el MSE hasta el último decimal.

== Gestión de buffers y flujo de datos

WGSL impone una disciplina estricta que da forma a toda la implementación: un módulo de shaders tiene un único bind group, así que los cuatro kernels comparten los mismos ocho bindings, y el host debe crear un único bind-group layout explícito que satisfaga a todos los kernels a la vez. La Tabla 2 enumera los bindings, sus tipos y sus funciones. El host asigna cada buffer una sola vez, antes del entrenamiento, con tamaños derivados de $N$ y $d$: $X$ ocupa $4 N d$ bytes, $y$ y el residual $4 N$ bytes cada uno, y los vectores pequeños $theta$, el gradiente y las sumas parciales, unos cientos de bytes como mucho. Con $N = 10^6$, $D = 100$, solo $X$ ocupa unos 404 MB en fp32 —la misma cifra que obligó a omitir ese caso en la máquina virtual de CPU—, así que el tamaño de los buffers, y no el cómputo, es el primer límite de recursos con el que se topa el usuario, y es un límite de la representación del problema, no de WebGPU.

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    inset: 5pt,
    align: (right, left, left, left),
    table.header([*Binding*], [*Buffer*], [*Tipo*], [*Función*]),
    [0], [$X$ ($N times d$)], [storage, lectura], [Matriz de diseño, por filas, subida una vez],
    [1], [$theta$ ($d$)], [storage, lectura-escritura], [Parámetros, inicializados a cero],
    [2], [$hat(y)$ ($N$)], [storage, lectura-escritura], [Predicciones, reescritas en cada época],
    [3], [$y$ ($N$)], [storage, lectura], [Objetivos, subidos una vez],
    [4], [residual ($N$)], [storage, lectura-escritura], [$hat(y) - y$, reescrito en cada época],
    [5], [gradiente ($d$)], [storage, lectura-escritura], [Gradiente, un valor por parámetro],
    [6], [parciales ($ceil(N\/256)$)], [storage, lectura-escritura], [Sumas parciales del MSE, leídas por el host],
    [7], [params], [uniform], [$N$, $d$, $alpha$ (alineado a 16 bytes)],
  ),
  caption: [Los ocho bindings compartidos. Un único bind-group layout explícito sirve a los cuatro pipelines de cómputo.],
) <tab-bindings>

El flujo de datos de cada entrenamiento tiene tres fases. En la fase de *configuración*, el host solicita un adaptador y un dispositivo, compila el módulo WGSL y crea los cuatro pipelines de cómputo; esto es el warm-up, y se mide una vez. En la fase de *subida*, el host escribe $X$, $y$, $theta$ y los parámetros con `queue.writeBuffer` y espera a `onSubmittedWorkDone()`; esto es la transferencia, y se mide una vez. En la fase de *entrenamiento*, cada época codifica cuatro lanzamientos —`predict` con $ceil(N\/256)$ workgroups, `gradient` con $d$ workgroups, `mse_partial` con $ceil(N\/256)$ workgroups y `update` con un workgroup—, los envía y espera a que terminen antes de que el host lea las sumas parciales. No se copia ningún dato de vuelta, salvo las sumas parciales y, al final, el propio $theta$. El diseño, por tanto, mantiene los tensores grandes residentes en el dispositivo durante toda la ejecución, que es el patrón correcto para entrenar en GPU; el costo de transferencia se paga una vez, no una vez por época, y el costo por época lo dominan los kernels y la única sincronización para la pérdida.

// ============================================================================
// 4. CONFIGURACIÓN EXPERIMENTAL Y EVALUACIÓN
// ============================================================================
= Configuración experimental y evaluación

== Hardware y software

Se usaron dos máquinas distintas, y esa distinción importa para interpretar los resultados. Las líneas base de CPU (TensorFlow y NumPy) se midieron en una máquina virtual Linux con un procesador AMD EPYC 9D25 (4 vCPU asignadas), 7.7 GiB de RAM, Python 3.12.3, TensorFlow 2.22.0 (`tensorflow-cpu`, Keras 3.16.0) y NumPy 1.26.4/2.5.5, sin GPU (`tf.config.list_physical_devices('GPU')` devuelve una lista vacía). Las mediciones de WebGPU las tomó el autor en Google Chrome 158.0.8127.108 (64 bits, V8 15.8.62.84), en una laptop Dell Latitude 5401 con CPU Intel Core i5-9300H @ 2.40 GHz, 16.0 GB de RAM (2667 MHz), GPU integrada Intel UHD Graphics 630 (adaptador reportado como `intel / gen-9`), 954 GB de almacenamiento y Windows 10 Version 22H2 (Build 19045.6466), usando el prototipo de la Sección 3 servido en local (`python3 -m http.server`) en `http://localhost:8000/`. Las ejecuciones de WebGPU son mediciones únicas por caso (una semilla, una repetición), mientras que las líneas base de CPU son medias de tres repeticiones (semillas 42, 43 y 44). La Sección 5 discute lo que esto permite concluir y lo que no.

== Metodología

El protocolo fue el mismo en todos los backends. La tasa de aprendizaje es $alpha = 0.1$; el número de épocas es $E = 100$, salvo para $N = 10^6$, donde $E = 50$ (la Sección 4.3 explica por qué); la semilla es 42 (42–44 para las repeticiones de CPU); y toda la aritmética es fp32. Los gradientes se escriben a mano en todos los backends —`tf.matmul` con `GradientTape` sobre MSE/2 en TensorFlow, `X.T @@ r \/ N` en NumPy y los kernels WGSL de la Sección 3—, sin optimizadores de alto nivel (sin Adam ni SGD de Keras). La única diferencia entre backends es, por tanto, la biblioteca y el hardware que ejecutan las mismas operaciones con matrices. Los conjuntos de datos son sintéticos y controlados, según la especificación de la Sección 3, con $N in {10^3, 10^4, 10^5, 10^6}$ y $D in {2, 10, 20, 100}$. El caso $N = 10^6$, $D = 100$ se omitió en la máquina virtual de CPU porque solo la matriz de diseño ocupa unos 404 MB en fp32 y no cabía con seguridad en la RAM disponible; se registra como omitido, no como estimado.

En cada ejecución se miden tres cantidades por separado. El *warm-up* es la compilación de shaders más la creación de pipelines en WebGPU (470.3 ms en todas las ejecuciones de WebGPU, medido una vez al cargar la página; véase la Sección 5) y la compilación del grafo en TensorFlow (6–124 ms). La *transferencia* es la subida del host al dispositivo de $X$, $y$, $theta$ y los parámetros en WebGPU, esperada con `onSubmittedWorkDone()`; en las líneas base de CPU es cero por construcción. El *tiempo por época* es el tiempo total de entrenamiento dividido entre el número de épocas, sin contar la generación de datos, el warm-up ni la referencia cerrada. La calidad numérica se reporta como MSE final y $R^2$, y como $max |theta - theta^"lstsq" |$ frente a la solución de mínimos cuadrados.

== Resultados de base: TensorFlow y NumPy

La Tabla 3 resume las líneas base de CPU (medias de tres repeticiones). Dos cosas destacan. Primero, TensorFlow en modo eager tiene un piso fijo de aproximadamente 1.3–1.8 ms por época, visible en todos los casos con $N <= 10^4$, donde NumPy es entre 14 y 83 veces más rápido. Eso no significa que NumPy supere a TensorFlow en potencia bruta de cómputo; es el costo de lanzar un grafo con `GradientTape`, que solo los problemas grandes amortizan. Segundo, el cruce se produce en $N dot D approx 10^7$: con $N = 10^5$, $D = 100$ y con $N = 10^6$, $D = 10$ y $20$, TensorFlow en CPU ya es más rápido que NumPy, hasta 3.2 veces con $N = 10^6$, $D = 20$ (15.23 ms frente a 48.42 ms por época). NumPy escala linealmente con $N dot D$, como predice el costo $O(N dot D)$ (Figura 2), mientras que TensorFlow escala peor en los problemas pequeños y mejor en los grandes. Y lo importante: los dos backends coinciden en precisión hasta la sexta cifra decimal en todos los casos; la diferencia es de tiempo, no de precisión.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 5pt,
    align: (right, right, right, right, right, right),
    table.header([*N*], [*D*], [*Épocas*], [*NumPy (ms/ép.)*], [*TF CPU (ms/ép.)*], [*TF / NumPy*]),
    [1,000], [2], [100], [0.016], [1.292], [83×],
    [1,000], [10], [100], [0.022], [1.479], [68×],
    [1,000], [20], [100], [0.022], [1.739], [78×],
    [1,000], [100], [100], [0.038], [2.150], [56×],
    [10,000], [2], [100], [0.038], [1.537], [41×],
    [10,000], [10], [100], [0.098], [1.798], [18×],
    [10,000], [20], [100], [0.134], [1.820], [14×],
    [10,000], [100], [100], [0.208], [3.450], [17×],
    [100,000], [2], [100], [0.369], [2.736], [7.4×],
    [100,000], [10], [100], [1.202], [4.351], [3.6×],
    [100,000], [20], [100], [3.950], [5.062], [1.3×],
    [100,000], [100], [100], [9.356], [7.273], [0.78×],
    [1,000,000], [2], [50], [8.576], [12.219], [1.4×],
    [1,000,000], [10], [50], [16.442], [12.652], [0.77×],
    [1,000,000], [20], [50], [48.422], [15.230], [0.32×],
  ),
  caption: [Líneas base de CPU: tiempo por época (medias de 3 repeticiones, semillas 42–44). TensorFlow 2.22 en CPU y NumPy, AMD EPYC con 4 vCPU, sin GPU. Datos completos: benchmark/results/summary.csv.],
) <tab-baseline>

Una ejecución anterior e independiente de TensorFlow (12 casos, una sola repetición, oneDNN desactivado) corrobora el mismo patrón y coincide con la Tabla 3 dentro de la variabilidad esperada entre ejecuciones; sus casos con $N = 10^6$ usaron solo 20 épocas y no convergieron (MSE 0.22–1.52), por eso la rejilla canónica de la Tabla 3 usa 50 épocas para $N = 10^6$. Esa corrección vale la pena decirla explícitamente: el número de épocas debe fijarse por la convergencia, no por el tamaño del problema. Veinte épocas miden tiempo, no precisión.

La Tabla 4 reporta la precisión numérica de las líneas base, caso por caso. Lo que muestra es que la precisión no depende del backend: para cada $N$ y cada $D$, TensorFlow y NumPy llegan al mismo MSE y al mismo $R^2$ con la precisión reportada, porque ejecutan la misma aritmética sobre los mismos datos. El MSE es $approx 0.010$ en todas las filas —el piso de ruido $sigma^2$— y $R^2$ crece con $D$, de alrededor de 0.996 con $D = 2$ a 0.9999 con $D = 100$, porque un modelo más rico explica una mayor parte de la varianza de $y$. La distancia a la solución de mínimos cuadrados queda por debajo de $0.003$ para $N <= 10^5$ y en torno a $0.0075$ con $N = 10^6$, donde 50 épocas no terminan de converger; el MSE, sin embargo, ya está en el piso de ruido, que es la cantidad que importa para predecir.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    inset: 5pt,
    align: (right, right, right, right, right),
    table.header([*N*], [*D*], [*MSE final*], [*$R^2$ final*], [*máx. $|theta - theta^"lstsq" | $*]),
    [1,000], [2], [0.010018], [0.9959], [0.00005],
    [1,000], [10], [0.009741], [0.9990], [0.00008],
    [1,000], [20], [0.010077], [0.9995], [0.00016],
    [1,000], [100], [0.009725], [0.9999], [0.00269],
    [10,000], [2], [0.010092], [0.9959], [0.00004],
    [10,000], [10], [0.010073], [0.9990], [0.00004],
    [10,000], [20], [0.009979], [0.9995], [0.00005],
    [10,000], [100], [0.010021], [0.9999], [0.00011],
    [100,000], [2], [0.009983], [0.9960], [0.00004],
    [100,000], [10], [0.010004], [0.9990], [0.00004],
    [100,000], [20], [0.009961], [0.9995], [0.00004],
    [100,000], [100], [0.009982], [0.9999], [0.00004],
    [1,000,000], [2], [0.010094], [0.9959], [0.00751],
    [1,000,000], [10], [0.010185], [0.9990], [0.00748],
    [1,000,000], [20], [0.010322], [0.9995], [0.00747],
  ),
  caption: [Precisión numérica de las líneas base de CPU (medias de 3 repeticiones; idéntica para TensorFlow y NumPy con la precisión mostrada). MSE $approx sigma^2 = 0.010$ en todos los casos.],
) <tab-accuracy>

La Figura 1 muestra el mismo escalado desde el otro lado: el tiempo por época frente a $D$ con $N$ fijo. Con $N = 10^3$, el tiempo es casi plano en $D$ para ambos backends, porque domina el costo fijo; con $N = 10^5$ y $10^6$, el tiempo crece con $D$ y la curva de TensorFlow cruza por debajo de la de NumPy. Juntas, las dos figuras dejan claro el punto metodológico central del artículo: que un backend «gane» depende de dónde se haga la comparación en el plano $(N, D)$, y un solo número de benchmark, sin $N$ ni $D$, dice muy poco.

#figure(
  image("figs/tiempo_vs_D.png", width: 100%),
  caption: [Tiempo por época frente a $D$ (log–log) para las líneas base de CPU, por backend. Con $N$ pequeña las curvas son planas (domina el costo fijo); con $N$ grande crecen con $D$ y TensorFlow cruza por debajo de NumPy. Fuente: benchmark/plots/tiempo_vs_D.png.],
) <fig-tiempo-d>

#figure(
  image("figs/tiempo_vs_N.png", width: 100%),
  caption: [Tiempo por época frente a $N$ (log–log) para las líneas base de CPU, por backend. NumPy escala linealmente con $N dot D$; TensorFlow tiene un piso fijo de costo con $N$ pequeña y gana con $N dot D$ grande. Fuente: benchmark/plots/tiempo_vs_N.png.],
) <fig-tiempo-n>

== Convergencia

La Figura 3 muestra el historial del MSE para $N = 10{,}000$, $D = 10$, semilla 42. El MSE baja de 13.80 en la primera época a $approx 0.010$ —el nivel de ruido irreducible $sigma^2$— y $R^2$ supera 0.99. El patrón se repite en los 90 entrenamientos de CPU: todos los casos convergen a MSE $approx 0.010$ y $R^2 > 0.99$, con $max |theta - theta^"lstsq" | <= 0.003$ para $N <= 10^5$ (alrededor de 0.0075 con $N = 10^6$ y 50 épocas, ya que 50 épocas no llegan del todo a la solución cerrada, aunque el MSE ya está en $sigma^2$). Las ejecuciones de WebGPU reproducen la misma convergencia: MSE $0.009954$–$0.010454$ y $R^2$ $0.998931$–$0.999898$ en los cinco casos medidos (Tabla 5). La equivalencia numérica queda, por tanto, establecida en los tres backends; lo que difiere es solo el tiempo.

#figure(
  image("figs/mse_vs_epoca.png", width: 100%),
  caption: [Convergencia del MSE a lo largo de las épocas ($N = 10{,}000$, $D = 10$, semilla 42). El MSE baja de 13.80 a $approx 0.010 = sigma^2$. Fuente: benchmark/plots/mse_vs_epoca.png.],
) <fig-mse>

== Sensibilidad a las épocas y a la tasa de aprendizaje

La tasa de aprendizaje se mantuvo fija en $alpha = 0.1$ en todas las ejecuciones; no la ajustamos. Mantenerla fija hace justa la comparación —ajustar $alpha$ por backend la habría confundido—, pero también es una limitación, y los datos muestran por qué el número de épocas importa tanto como la tasa de aprendizaje. En la primera ejecución de TensorFlow, los casos con $N = 10^6$ recibieron solo 20 épocas y no convergieron: MSE 0.22–1.52 y $R^2$ 0.978–0.985, frente a los valores convergidos de MSE $approx 0.010$ y $R^2 > 0.995$ obtenidos con 50 épocas en la rejilla canónica. El mismo patrón aparece con $N = 10^5$, $D = 100$, donde 50 épocas dejaron el MSE en 0.0129, cerca del piso de ruido pero sin llegar a él. La lección es que el tiempo por época y la precisión final son cantidades distintas, y un benchmark que fija el número de épocas sin comprobar la convergencia mide lo primero mientras finge medir lo segundo. En este estudio, el número de épocas se fijó, por tanto, por convergencia —100 épocas para $N <= 10^5$ y 50 para $N = 10^6$—, y el único caso en el que 50 épocas dejan todavía una brecha visible, $N = 10^6$ con $max |theta - theta^"lstsq" | approx 0.0075$, se reporta como tal. Si una $alpha$ mayor, un esquema decreciente u otro optimizador cambiarían el orden de los backends es una pregunta abierta; el orden que aquí reportamos es el orden con $alpha = 0.1$ y descenso de gradiente por lotes, y así debe citarse.

== Resultados de WebGPU

La Tabla 5 es el resultado central del artículo: las cinco mediciones de WebGPU tomadas por el autor en Chrome sobre la GPU integrada Intel Gen-9, frente a las medias de TensorFlow en CPU y NumPy para los mismos casos, tomadas de la Tabla 3. La aceleración se define como $S = T_"ref" \/ T_"WebGPU"$, donde $T_"ref"$ es el tiempo por época de referencia; $S > 1$ significa que WebGPU es más rápida y $S < 1$ significa que es más lenta. La Figura 4 representa la misma comparación para $D = 10$.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    inset: 5pt,
    align: (right, right, right, right, right, right, right),
    table.header([*N*], [*D*], [*WebGPU*], [*TF CPU*], [*NumPy*], [*S frente a TF*], [*S frente a NumPy*]),
    [1,000], [10], [5.49], [1.479], [0.022], [0.27], [0.004],
    [10,000], [10], [4.99], [1.798], [0.098], [0.36], [0.020],
    [100,000], [10], [9.20], [4.351], [1.202], [0.47], [0.13],
    [100,000], [100], [27.99], [7.273], [9.356], [0.26], [0.33],
    [1,000,000], [10], [26.53], [12.652], [16.442], [0.48], [0.62],
  ),
  caption: [Tiempo por época (ms) para los cinco casos de WebGPU medidos por el autor (Intel Gen-9, Chrome, una sola ejecución, semilla 42) frente a las medias de las líneas base de CPU de la Tabla 3. Aceleración $S = T_"ref" \/ T_"WebGPU"$; $S < 1$ en todos los casos.],
) <tab-webgpu>

#figure(
  image("figs/tiempo_vs_N_david.png", width: 100%),
  caption: [Tiempo por época frente a $N$ ($D = 10$, $alpha = 0.1$): WebGPU en la GPU integrada Intel Gen-9 del autor frente a TensorFlow en CPU y NumPy en la máquina virtual AMD EPYC. WebGPU es más lenta en todos los valores de $N$ de este rango. Nótese la advertencia sobre la comparación entre máquinas en la Sección 5.1.],
) <fig-david>

La Tabla 6 reporta la contabilidad completa de WebGPU, incluidos los costos fijos que la Tabla 5 oculta. El warm-up —compilación de shaders más creación de pipelines— es de 470.3 ms en las cinco ejecuciones, porque se mide una vez al cargar la página, no una vez por ejecución; es un costo fijo de la sesión, no del entrenamiento. El tiempo de transferencia varía mucho, de 5.7 ms con $N = 10^3$ a 550.1 ms con $N = 10^4$, $D = 10$, y luego 23.2, 115.5 y 166.6 ms en los casos mayores. El valor de 550.1 ms destaca frente a los otros cuatro y lo más plausible es que sea un efecto de la primera asignación o del controlador; lo reportamos tal como se midió y lo señalamos, en lugar de suavizarlo. Incluso sin contar ese valor atípico, el costo fijo es decisivo: con $N = 10^4$, $D = 10$, el warm-up más la transferencia suman 1,020.4 ms frente a 499.3 ms de entrenamiento real; con $N = 10^6$, $D = 10$, el costo fijo es de 636.9 ms frente a 1,326.4 ms de entrenamiento. La GPU nunca llega a amortizar sus costos fijos dentro del rango evaluado.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 5pt,
    align: (right, right, right, right, right, right),
    table.header([*N*], [*D*], [*Warm-up (ms)*], [*Transferencia (ms)*], [*Entrenamiento total (ms)*], [*MSE / $R^2$*]),
    [1,000], [10], [470.3], [5.7], [548.7], [0.010340 / 0.998974],
    [10,000], [10], [470.3], [550.1], [499.3], [0.010106 / 0.998962],
    [100,000], [10], [470.3], [23.2], [920.3], [0.009998 / 0.998972],
    [100,000], [100], [470.3], [115.5], [2,798.6], [0.009954 / 0.999898],
    [1,000,000], [10], [470.3], [166.6], [1,326.4], [0.010454 / 0.998931],
  ),
  caption: [Contabilidad completa de WebGPU para los cinco casos medidos por el autor ($alpha = 0.1$, semilla 42, fp32; $E = 100$, salvo $E = 50$ con $N = 10^6$). El warm-up se mide una vez al cargar la página. Fuente: results_webgpu_david.csv.],
) <tab-overhead>

No se alcanzó ningún punto de equilibrio. La aceleración frente a TensorFlow en CPU sí crece con $N$ —0.27, 0.36 y 0.47 con $D = 10$ para $N = 10^3$, $10^4$ y $10^5$— hasta llegar a 0.48 con $N = 10^6$, pero nunca cruza el 1. Frente a NumPy el patrón es el mismo, de 0.004 a 0.62. La tendencia sugiere que podría existir un punto de equilibrio más allá de $N = 10^6$ para $D = 10$, pero los datos no lo muestran, y no extrapolamos un punto de cruce a partir de una tendencia: el caso con $D = 100$ y $N = 10^5$ rompe el patrón monótono ($S = 0.26$ frente a TensorFlow, menor que con $D = 10$), lo cual concuerda con la estructura del kernel del gradiente —un workgroup por parámetro, con $d = 101$ workgroups recorriendo cada uno $N$ filas— que escala peor que los kernels BLAS tan afinados de las líneas base de CPU cuando crece $D$.

// ============================================================================
// 5. DISCUSIÓN
// ============================================================================
= Discusión

== La advertencia sobre la comparación entre máquinas

La limitación más importante de este estudio hay que decirla antes de sacar ninguna conclusión. La especificación del proyecto pide una comparación estricta en la misma máquina física; esa condición no se cumplió. Las líneas base de TensorFlow y NumPy se midieron en una máquina virtual Linux con un procesador AMD EPYC y sin GPU, mientras que las mediciones de WebGPU se tomaron en la laptop del autor, con una GPU integrada Intel Gen-9, en Chrome. Las aceleraciones de la Tabla 5 comparan, por tanto, dos máquinas distintas además de dos stacks distintos, y son indicativas, no estrictas. Una aceleración de WebGPU por debajo de uno en este par de máquinas no prueba que WebGPU perdería en una máquina con GPU dedicada, ni que TensorFlow en CPU ganaría en la laptop del autor, porque la línea base de CPU nunca se ejecutó en esa laptop. Lo que los números sí prueban, con rigor, son dos hechos separados: (i) en la máquina virtual, TensorFlow y NumPy convergen de forma idéntica y su rendimiento relativo sigue el patrón de costo fijo frente a cómputo de la Tabla 3; y (ii) en la laptop del autor, la implementación nativa de WebGPU converge de forma idéntica y su tiempo por época, su warm-up y su transferencia son los reportados en la Tabla 6. La comparación entre (i) y (ii) es una indicación útil del orden de magnitud, y es la comparación que los entregables del proyecto hacen posible, pero no es el experimento en la misma máquina que preveía la especificación, y no debe citarse como tal. Repetir las líneas base de CPU en la laptop del autor y el prototipo de WebGPU en una máquina con GPU dedicada son los primeros puntos del trabajo futuro (Sección 6).

== Por qué WebGPU perdió en este hardware

Tres mecanismos distintos explican el resultado. Primero, el *warm-up fijo*: 470.3 ms de compilación de shaders y creación de pipelines se cobran una vez por carga de página, y superan todo el tiempo de entrenamiento con $N = 10^4$ (499.3 ms). Para un solo entrenamiento es decisivo; para una sesión en la que se entrenan muchos modelos se amortizaría, pero el proyecto mide un entrenamiento por carga de página, así que el costo es real para el caso de uso planteado. Segundo, la *transferencia y la sincronización*: el host sube toda la matriz de diseño antes de entrenar y lee las parciales del MSE una vez por época. Solo la transferencia va de 5.7 a 550.1 ms, y la lectura por época añade una sincronización que una implementación por lotes y sin pérdida evitaría. Tercero, la *ocupación de los kernels*: el kernel del gradiente lanza un workgroup por parámetro, así que con $D = 10$ solo hay once workgroups en vuelo, y cada uno recorre $N$ filas con paso de 256 hilos. En una GPU integrada, con pocas unidades de cómputo y memoria de sistema compartida, esa estructura no puede saturar el dispositivo, mientras que las líneas base de CPU usan kernels BLAS multihilo que llevan décadas afinados justo para esta operación. El caso con $D = 100$ lo deja claro: WebGPU baja a 27.99 ms por época mientras TensorFlow en CPU solo necesita 7.27 ms, porque $d = 101$ workgroups recorriendo cada uno $10^5$ filas encajan mal en ese hardware, mientras que la multiplicación de matrices por bloques de la CPU maneja bien la matriz más ancha.

Nada de esto es una condena de WebGPU como API. Lo que condena es la combinación de una GPU integrada, un problema de tamaño pequeño a mediano y una estructura de kernels que expone poco paralelismo con $D$ pequeña. Cabría esperar que la misma implementación, en una GPU dedicada y con un kernel de gradiente por teselas —muchos workgroups por parámetro—, se comportara de forma muy distinta, pero eso es una hipótesis por comprobar, no una afirmación que hagamos.

== El tiempo total, no solo el tiempo por época

Las aceleraciones de la Tabla 5 comparan el tiempo por época, la métrica estándar, pero ese no es el tiempo que experimenta realmente el usuario. Un usuario experimenta el warm-up más la transferencia más el entrenamiento. La Tabla 7 vuelve a calcular la comparación sobre ese total, usando las medias de warm-up de TensorFlow del benchmark de CPU (12.0 ms con $N = 10^3$, $D = 10$; 7.2 ms con $N = 10^4$; 15.9 ms con $N = 10^5$, $D = 10$; 54.3 ms con $N = 10^5$, $D = 100$; 123.8 ms con $N = 10^6$) y el warm-up y la transferencia de WebGPU de la Tabla 6. En tiempo total, WebGPU queda aún más atrás: aceleraciones de 0.16, 0.12, 0.32, 0.23 y 0.39, frente a 0.27, 0.36, 0.47, 0.26 y 0.48 por época. La brecha se ensancha justo donde la comparación por época parece mejor, porque los costos fijos son una fracción mayor de un entrenamiento corto. Este es el número que importa para un usuario que abre la página, entrena una vez y la cierra, y es el número que un benchmark que solo reportara el tiempo por época ocultaría.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    inset: 5pt,
    align: (right, right, right, right, right),
    table.header([*N*], [*D*], [*WebGPU total (ms)*], [*TF CPU total (ms)*], [*S (total)*]),
    [1,000], [10], [1,024.7], [159.9], [0.16],
    [10,000], [10], [1,519.7], [187.0], [0.12],
    [100,000], [10], [1,413.8], [451.0], [0.32],
    [100,000], [100], [3,384.4], [781.6], [0.23],
    [1,000,000], [10], [1,963.3], [756.4], [0.39],
  ),
  caption: [Tiempo total de reloj por entrenamiento: warm-up + transferencia + entrenamiento (WebGPU) frente a warm-up + entrenamiento (TensorFlow en CPU). Aceleración $S = T_"TF,total" \/ T_"WebGPU,total"$.],
) <tab-total>

== La línea base que falta: TensorFlow.js

TensorFlow.js no se midió. El protocolo existe (`tfjs_benchmark.js`, backends WebGPU y WebGL), pero no tomamos ningún número, y aquí no se reporta ni se estima ninguno. Eso importa, porque TensorFlow.js es la comparación que el proyecto nombra en primer lugar: es la biblioteca estándar que una implementación nativa debe superar para justificar su existencia. Sin ella, podemos decir que WebGPU nativo es más lento que TensorFlow en CPU en el hardware evaluado, pero no podemos decir si es más rápido o más lento que la biblioteca que la mayoría de los usuarios usaría en el navegador. Medir TensorFlow.js en la laptop del autor, con los mismos conjuntos de datos y el mismo protocolo, es la aportación individual más valiosa para este trabajo.

== Amenazas a la validez

*Repeticiones únicas de WebGPU.* Medimos cada caso de WebGPU una sola vez. Las líneas base de CPU, en cambio, son medias de tres repeticiones, con las desviaciones estándar reportadas en los datos originales. La anomalía en el tiempo de transferencia (550.1 ms con $N = 10^4$, frente a 5.7–166.6 ms en el resto) muestra que las mediciones únicas pueden ser ruidosas, y el valor del warm-up, idéntico hasta la décima de milisegundo en las cinco ejecuciones, es una constante de la carga de página y no una medición por ejecución. Las ejecuciones futuras deberían repetir cada caso de WebGPU al menos tres veces, con una carga de página nueva por repetición, y reportar medias y desviaciones estándar.

*Repetición única de WebGPU.* Cada caso de WebGPU se midió una vez (una semilla, una repetición), mientras que las líneas base de CPU son medias de tres repeticiones. Los resultados son, por tanto, reproducibles en sentido amplio —el mismo código y los mismos parámetros en el hardware especificado en la Sección 4.1—, pero los tiempos de WebGPU no tienen una desviación estándar medida. Repetir cada caso tres veces, con cargas de página nuevas, es el primer punto del trabajo futuro.

*Sincronización por época.* La lectura del MSE en cada época es una decisión deliberada de diseño, pero infla el tiempo por época frente a una implementación que solo reportara la pérdida al final. El efecto es pequeño con $N$ grande y dominante con $N$ pequeña, lo que sesga la comparación en contra de WebGPU justo donde ya es más débil. Una ablación —entrenar con y sin la lectura por época— cuantificaría ese sesgo.

*Solo datos sintéticos.* Todos los conjuntos de datos son sintéticos, gaussianos y bien condicionados. Los conjuntos reales, con características correlacionadas, valores atípicos y mal condicionamiento, cambian el comportamiento de convergencia y pueden cambiar el rendimiento relativo, porque el número de épocas hasta converger, y no solo el tiempo por época, determina el tiempo total de entrenamiento. La especificación del proyecto pide conjuntos de datos reales de referencia, además de los sintéticos; no se incluyeron, y su ausencia limita la generalidad de las conclusiones.

== Reproducibilidad

Cada número de la Sección 4 puede regenerarse a partir de los artefactos publicados; cualquier número que no pueda regenerarse se etiqueta como tal. El prototipo de WebGPU (`index.html`, `src/shaders.wgsl`, `src/main.js`, `src/data.js`) se ejecuta desde un servidor HTTP local, sin dependencias y sin pasos de compilación; el benchmark en Python (`benchmark/generate_data.py`, `train_tf.py`, `train_numpy.py`, `run_benchmark.py`) se ejecuta desde un entorno virtual con `pip install -r requirements.txt`; y las mediciones brutas se publican como CSV (`benchmark/results/results.csv`, `benchmark/results/summary.csv`, `results_webgpu_david.csv`), para que cualquier lector pueda recalcular las aceleraciones de la Tabla 5 y comprobarlas frente a las capturas de las ejecuciones de WebGPU. La única excepción es el propio entorno virtual de TensorFlow (`~/.venv-tf`, 1.6 GB), que no forma parte del repositorio; el archivo de requisitos es el sustituto reproducible. También publicamos los resultados negativos e incompletos —el caso omitido con $N = 10^6$, $D = 100$, las ejecuciones de 20 épocas que no convergieron y la transferencia anómala de 550.1 ms—, porque un benchmark que solo reporta sus éxitos no se puede comprobar, y uno que no se puede comprobar no se puede confiar.

== Implicaciones prácticas

Para quien lo ponga en práctica, la lección es concreta. Si el objetivo es entrenar una vez un modelo lineal pequeño, en un navegador y sobre gráficos integrados, la vía nativa de WebGPU es hoy más lenta que simplemente ejecutar TensorFlow en la CPU, y la brecha la dominan costos que no tienen nada que ver con las matemáticas. Si el objetivo es entrenar repetidamente, entrenar modelos más grandes o usar gráficos dedicados, los costos fijos se amortizan y el balance puede invertirse; pero esa inversión hay que medirla en el hardware objetivo, no darla por supuesta a partir de la promesa de la API. El prototipo, el benchmark y los datos publicados con este artículo hacen que esa medición sea reproducible para cualquiera con un navegador.

// ============================================================================
// 6. CONCLUSIONES Y TRABAJO FUTURO
// ============================================================================
= Conclusiones y trabajo futuro

En este artículo diseñamos, implementamos y evaluamos una regresión lineal vectorizada en WebGPU/WGSL nativo, y la comparamos con rigor —misma fórmula, mismos datos, mismo protocolo— con líneas base de TensorFlow en CPU y NumPy. La implementación es correcta: cuatro kernels de cómputo WGSL con reducciones en memoria compartida de los workgroups reproducen las matemáticas del descenso de gradiente en fp32, y todos los backends convergen al mismo nivel de ruido irreducible (MSE $approx 0.010$, $R^2 > 0.99$), indistinguible de la solución de mínimos cuadrados. El resultado de rendimiento es negativo en el hardware evaluado: en una GPU integrada Intel Gen-9, WebGPU fue más lenta que TensorFlow en CPU en los cinco casos medidos, con aceleraciones de 0.27, 0.36, 0.47, 0.26 y 0.48, y no se alcanzó ningún punto de equilibrio entre $N = 10^3$ y $N = 10^6$. La causa no son las matemáticas, sino los costos fijos: un warm-up fijo de 470.3 ms, una transferencia del host al dispositivo de hasta 550.1 ms y un kernel de gradiente que lanza muy pocos workgroups para saturar una GPU integrada con $D$ pequeña.

Ese resultado negativo es, en sí mismo, la contribución. Muestra, con números medidos y no con afirmaciones, que el punto de equilibrio del entrenamiento con GPU en el navegador depende del hardware, del tamaño del problema y de la estructura de los kernels —no solo de la API— y que no puede darse por supuesto que esté dentro del rango de un proyecto de curso típico. También muestra que un protocolo estricto importa: como todos los backends usaron la misma fórmula y los mismos datos, la coincidencia en precisión es exacta, y las diferencias restantes son pura cuestión de tiempo, lo que hace posible la discusión de la Sección 5.

El trabajo futuro se desprende directamente de las limitaciones. Primero, repetir las líneas base de CPU en la laptop del autor, para que la comparación sea en la misma máquina física, como exige la especificación. Segundo, medir TensorFlow.js (backends WebGPU y WebGL) en la misma laptop y con el mismo protocolo, que es la comparación que el proyecto nombra en primer lugar y que falta. Tercero, repetir cada caso de WebGPU al menos tres veces con cargas de página nuevas, registrar la especificación completa de la laptop y reportar medias y desviaciones estándar. Cuarto, probar en una GPU dedicada y optimizar el kernel del gradiente con teselado por filas —muchos workgroups por parámetro— y con lectura del MSE cada $k$ épocas en lugar de en cada época, para separar los costos algorítmicos de los de sincronización. Quinto, extender la implementación a la regresión logística y a un perceptrón multicapa pequeño, y añadir conjuntos de datos reales de referencia junto a los sintéticos, para comprobar si las conclusiones se generalizan más allá de los datos gaussianos bien condicionados. El código, el benchmark y todos los datos medidos se publican con este artículo para que cada uno de esos pasos pueda realizarse y comprobarse.

// ---------- Apéndice A ----------
= Apéndice A: Artefactos y comandos de reproducción

El proyecto completo se publica como repositorio público en https://github.com/Dcontrev/regresion-lineal-webgpu . La estructura de directorios es: `index.html` y `src/` (prototipo WebGPU, Paso 1); `benchmark/` (líneas base en Python, scripts del benchmark, resultados y gráficas, Paso 2); `articulo/` (este artículo en Typst, `articulo.typ`, y el PDF compilado `articulo.pdf`, Paso 3); y `results_webgpu_david.csv` (las cinco mediciones de WebGPU tomadas por el autor). Para reproducir las ejecuciones de WebGPU, sirva el directorio del proyecto (`python3 -m http.server 8000`), abra `http://localhost:8000/` en Chrome o Edge 113+ con WebGPU activado, configure $N$, $D$, $alpha$, las épocas y la semilla, y pulse «Train in WebGPU»; la página reporta el warm-up, la transferencia, el tiempo por época, el MSE y $R^2$, y ofrece un botón «Copy CSV row» para la tabla comparativa. Para reproducir las líneas base de CPU, cree un entorno virtual, instale los requisitos y ejecute `python3 benchmark/run_benchmark.py --backend all` (unos 85 segundos para la rejilla completa de 90 entrenamientos en la máquina virtual usada aquí), seguido de `python3 benchmark/plot_results.py` para las figuras. Para recompilar este artículo, ejecute `typst compile articulo.typ articulo.pdf` con Typst 0.14 o posterior; no se necesitan paquetes externos, y las figuras se incluyen desde `figs/`.

// ---------- Referencias (estilo Vancouver / LNCS, numeradas) ----------
#pagebreak()
= Referencias

#set par(first-line-indent: 0em, hanging-indent: 1.2em, leading: 0.5em)
#text(size: 9pt)[
[1] World Wide Web Consortium. WebGPU. W3C Candidate Recommendation. https://www.w3.org/TR/webgpu/

[2] World Wide Web Consortium. WebGPU Shading Language (WGSL). W3C Candidate Recommendation. https://www.w3.org/TR/WGSL/

[3] Abadi, M., et al. TensorFlow: A System for Large-Scale Machine Learning. In: Proc. 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI '16), pp. 265–283 (2016). arXiv:1603.04467.

[4] Smilkov, D., Thorat, N., Assogba, Y., et al. TensorFlow.js: Machine Learning for the Web and Beyond. In: Proc. 2nd Conference on Machine Learning and Systems (MLSys 2019). arXiv:1901.05350 (2019).

[5] Paszke, A., Gross, S., Massa, F., et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: Advances in Neural Information Processing Systems 32 (NeurIPS 2019), pp. 8024–8035 (2019). arXiv:1912.01703.

[6] Harris, C. R., Millman, K. J., van der Walt, S. J., et al. Array Programming with NumPy. Nature 585, 357–362 (2020). doi:10.1038/s41586-020-2649-2.

[7] Goodfellow, I., Bengio, Y., Courville, A. Deep Learning. MIT Press, Cambridge (2016).

[8] Bishop, C. M. Pattern Recognition and Machine Learning. Springer, New York (2006).

[9] Hastie, T., Tibshirani, R., Friedman, J. The Elements of Statistical Learning: Data Mining, Inference, and Prediction. 2nd edn. Springer, New York (2009).

[10] James, G., Witten, D., Hastie, T., Tibshirani, R. An Introduction to Statistical Learning with Applications in R. Springer, New York (2013).

[11] Ruder, S. An Overview of Gradient Descent Optimization Algorithms. arXiv:1609.04747 (2016).

[12] Kingma, D. P., Ba, J. Adam: A Method for Stochastic Optimization. In: Proc. 3rd International Conference on Learning Representations (ICLR 2015). arXiv:1412.6980 (2015).

[13] Bottou, L., Curtis, F. E., Nocedal, J. Optimization Methods for Large-Scale Machine Learning. SIAM Review 60(2), 223–311 (2018).

[14] Dean, J., Corrado, G., Monga, R., et al. Large Scale Distributed Deep Networks. In: Advances in Neural Information Processing Systems 25 (NeurIPS 2012), pp. 1223–1231 (2012).

[15] Khronos Group. WebGL 2.0 Specification. https://registry.khronos.org/webgl/specs/latest/2.0/

[16] Springer. Lecture Notes in Computer Science: Conference Proceedings Guidelines. https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines

[17] Microsoft. ONNX Runtime Web. https://onnxruntime.ai/docs/get-started/with-javascript.html

[18] Google. WebGPU in Chrome 113. Chrome Developers. https://developer.chrome.com/blog/webgpu-release
]
