// ============================================================================
// Proyecto Final M01 ML 2026-B — Paso 1: WebGPU / WGSL
// Regresión lineal vectorizada con descenso de gradiente
//
//   theta := theta - (alpha / m) * X^T (X theta - y)        (fp32)
//
// donde m = N (número de instancias) y X es la matriz aumentada
// N x (D+1): las D columnas de características más una columna de 1s
// (intercepto). theta tiene longitud D+1.
//
// IMPORTANTE (WGSL): un módulo tiene UN solo conjunto de bindings.
// Por eso todos los kernels comparten los mismos bindings (0-7) y el
// código JS crea UN layout explícito con esos 8 bindings para los
// 4 pipelines. Cada kernel usa solo el subconjunto que necesita.
//
// Kernels (uno por operación matricial fundamental):
//   1. predict   — y_pred = X theta,  residual = y_pred - y
//   2. gradient  — grad = X^T residual / N   (reducción paralela con
//                  memoria compartida de workgroup)
//   3. mse       — sumas parciales de residual^2 (reducción paralela;
//                  el host suma las parciales, que son pocas)
//   4. update    — theta = theta - alpha * grad
//
// Notas de diseño:
// - Todos los datos son fp32. No se usa ninguna librería de ML.
// - Workgroups de 256 hilos, salvo `update` (64 hilos, un hilo por
//   parámetro; D+1 <= 101 en el proyecto).
// - `gradient` lanza un workgroup por parámetro j. Cada workgroup recorre
//   todas las filas en pasos de 256 y reduce en memoria compartida
//   (árbol binario). Es correcto para cualquier N y D; para N muy grande
//   es el kernel dominante, como se espera (coste O(N*D) por época).
// ============================================================================

struct Params {
    n: u32,      // número de instancias (m)
    d: u32,      // número de parámetros = D_features + 1 (intercepto)
    alpha: f32,  // learning rate
    _pad: f32,   // padding para alinear el struct a 16 bytes
};

// Bindings compartidos por los 4 kernels (ver src/main.js).
@group(0) @binding(0) var<storage, read> x: array<f32>;          // N x d, row-major
@group(0) @binding(1) var<storage, read_write> theta: array<f32>; // d
@group(0) @binding(2) var<storage, read_write> y_pred: array<f32>; // N
@group(0) @binding(3) var<storage, read> y: array<f32>;           // N
@group(0) @binding(4) var<storage, read_write> residual: array<f32>; // N
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;  // d
@group(0) @binding(6) var<storage, read_write> partials: array<f32>; // ceil(N/256)
@group(0) @binding(7) var<uniform> params: Params;

// ---------------------------------------------------------------------------
// 1. Predicción y residuo: un hilo por instancia.
//    y_pred[i] = dot(X[i, :], theta);  residual[i] = y_pred[i] - y[i]
// ---------------------------------------------------------------------------
@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) {
        return;
    }
    let d = params.d;
    var sum = 0.0;
    for (var j: u32 = 0u; j < d; j++) {
        sum += x[i * d + j] * theta[j];
    }
    y_pred[i] = sum;
    residual[i] = sum - y[i];
}

// ---------------------------------------------------------------------------
// 2. Gradiente: un workgroup por parámetro j.
//    grad[j] = (1/N) * sum_i X[i, j] * residual[i]
//    Reducción paralela en memoria compartida (workgroup memory).
// ---------------------------------------------------------------------------
var<workgroup> grad_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn gradient(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let j = wg.x;
    if (j >= params.d) {
        return;
    }
    let d = params.d;
    let n = params.n;
    var acc = 0.0;
    // Recorrido por filas en pasos de 256 (un hilo, muchas filas).
    for (var i = lid.x; i < n; i += 256u) {
        acc += x[i * d + j] * residual[i];
    }
    grad_shared[lid.x] = acc;
    workgroupBarrier();
    // Reducción en árbol: 256 -> 128 -> ... -> 1.
    for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            grad_shared[lid.x] += grad_shared[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        grad[j] = grad_shared[0] / f32(n);
    }
}

// ---------------------------------------------------------------------------
// 3. MSE parcial: un workgroup por bloque de 256 instancias.
//    partials[wg] = sum_{i en el bloque} residual[i]^2
//    El host suma las parciales (son ceil(N/256) valores) y divide por N.
// ---------------------------------------------------------------------------
var<workgroup> mse_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn mse_partial(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n = params.n;
    let i0 = wg.x * 256u;
    var acc = 0.0;
    let i = i0 + lid.x;
    if (i < n) {
        let r = residual[i];
        acc = r * r;
    }
    mse_shared[lid.x] = acc;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
        if (lid.x < stride) {
            mse_shared[lid.x] += mse_shared[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        partials[wg.x] = mse_shared[0];
    }
}

// ---------------------------------------------------------------------------
// 4. Actualización de parámetros: un hilo por parámetro.
//    theta[j] = theta[j] - alpha * grad[j]
//    (grad ya incluye el factor 1/N, ver kernel `gradient`.)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.d) {
        return;
    }
    theta[j] -= params.alpha * grad[j];
}
