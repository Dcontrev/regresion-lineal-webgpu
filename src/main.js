// ============================================================================
// Pipeline WebGPU — Proyecto Final M01 ML 2026-B, Paso 1
// JavaScript puro (ES modules, sin build). Sin TensorFlow, ONNX, Brain.js
// ni ninguna librería de ML de alto nivel para los cálculos en GPU.
// ============================================================================
import { generateSynthetic, variance } from './data.js';

const $ = (id) => document.getElementById(id);
const els = {
  n: $('n'), d: $('d'), alpha: $('alpha'), epochs: $('epochs'), seed: $('seed'),
  trainBtn: $('trainBtn'), status: $('status'), webgpuInfo: $('webgpuInfo'),
  warmup: $('warmup'), transfer: $('transfer'), epochMs: $('epochMs'),
  totalMs: $('totalMs'), mse: $('mse'), r2: $('r2'), thetaTable: $('thetaTable'),
  history: $('history'), chart: $('chart'),
  csvRow: $('csvRow'), copyCsvBtn: $('copyCsvBtn'),
};

let device = null;
let pipelines = null; // { predict, gradient, mse, update }
let shaderModule = null;
let warmupMs = null;

// ---------------------------------------------------------------------------
// Utilidades
// ---------------------------------------------------------------------------
function log(msg, isError = false) {
  els.status.textContent = msg;
  els.status.style.color = isError ? '#b00020' : '';
  console.log('[webgpu-lr]', msg);
}
function fmt(x, digits = 4) {
  return Number(x).toFixed(digits);
}
function buf(device, size, usage, label) {
  return device.createBuffer({ size, usage, label });
}

// ---------------------------------------------------------------------------
// Inicialización de WebGPU + compilación de shaders (warm-up)
// ---------------------------------------------------------------------------
async function initWebGPU() {
  if (!('gpu' in navigator)) {
    throw new Error(
      'Este navegador no expone WebGPU (navigator.gpu no existe). ' +
      'Usa Chrome o Edge 113+ (o un navegador Chromium con WebGPU habilitado), ' +
      'sirviendo esta carpeta con un servidor local. Ver README.md.'
    );
  }
  const t0 = performance.now();
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    throw new Error(
      'No se pudo obtener un adaptador WebGPU en este equipo/navegador. ' +
      'Verifica que tu GPU y tu navegador soporten WebGPU.'
    );
  }
  device = await adapter.requestDevice();
  device.lost.then((info) => {
    log(`Dispositivo WebGPU perdido: ${info.message}`, true);
    device = null;
  });

  const shaderCode = await fetch('./src/shaders.wgsl').then((r) => {
    if (!r.ok) throw new Error(`No se pudo cargar shaders.wgsl (HTTP ${r.status}). ¿Estás sirviendo la carpeta con un servidor local?`);
    return r.text();
  });
  shaderModule = device.createShaderModule({ code: shaderCode, label: 'linear-regression' });
  // La compilación real ocurre al crear los pipelines; medirla es el warm-up.
  const info = await shaderModule.getCompilationInfo().catch(() => null);
  if (info && info.messages.some((m) => m.type === 'error')) {
    throw new Error('Errores de compilación WGSL: ' + info.messages.map((m) => m.message).join(' | '));
  }

  // Layout EXPLÍCITO, igual para los 4 pipelines (ver shaders.wgsl).
  // binding: 0 X (read), 1 theta (read_write), 2 y_pred, 3 y (read),
  //          4 residual, 5 grad, 6 partials, 7 params (uniform).
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const mk = (entryPoint) =>
    device.createComputePipeline({
      layout: pipelineLayout,
      compute: { module: shaderModule, entryPoint },
      label: `lr-${entryPoint}`,
    });
  pipelines = {
    predict: mk('predict'),
    gradient: mk('gradient'),
    mse: mk('mse_partial'),
    update: mk('update'),
    bindGroupLayout,
  };
  warmupMs = performance.now() - t0;
  els.warmup.textContent = `${fmt(warmupMs, 1)} ms`;
  els.webgpuInfo.textContent =
    `WebGPU OK — adaptador: ${adapter.info?.vendor ?? '?'} / ${adapter.info?.architecture ?? '?'} ` +
    `(${adapter.info?.device ?? ''}) · warm-up (compilación de shaders + pipelines): ${fmt(warmupMs, 1)} ms`;
  return true;
}

// ---------------------------------------------------------------------------
// Entrenamiento
// ---------------------------------------------------------------------------
async function train() {
  els.trainBtn.disabled = true;
  try {
    if (!device) await initWebGPU();

    const N = parseInt(els.n.value, 10);
    const nFeatures = parseInt(els.d.value, 10);
    const alpha = parseFloat(els.alpha.value);
    const epochs = parseInt(els.epochs.value, 10);
    const seed = parseInt(els.seed.value, 10);
    if (![1000, 10000, 100000, 1000000].includes(N)) throw new Error('N debe ser 1000, 10000, 100000 o 1000000.');
    if (!(nFeatures >= 2 && nFeatures <= 100)) throw new Error('D debe estar entre 2 y 100.');
    if (!(alpha > 0 && alpha <= 1)) throw new Error('alpha debe estar en (0, 1].');
    if (!(epochs >= 1 && epochs <= 1000)) throw new Error('Épocas entre 1 y 1000.');

    log(`Generando dataset sintético: N=${N}, D=${nFeatures}, seed=${seed}…`);
    const tGen0 = performance.now();
    const { X, y, thetaTrue, d } = generateSynthetic(N, nFeatures, seed, 0.1);
    const varY = variance(y);
    console.log(`[webgpu-lr] generación de datos: ${fmt(performance.now() - tGen0, 1)} ms`);

    // --- Buffers explícitos (Storage + Uniform) ---
    const f32 = Float32Array.BYTES_PER_ELEMENT;
    const numMseGroups = Math.ceil(N / 256);
    const xBuf = buf(device, X.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'X');
    const yBuf = buf(device, y.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'y');
    const thetaBuf = buf(device, d * f32, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'theta');
    const yPredBuf = buf(device, N * f32, GPUBufferUsage.STORAGE, 'y_pred');
    const residualBuf = buf(device, N * f32, GPUBufferUsage.STORAGE, 'residual');
    const gradBuf = buf(device, d * f32, GPUBufferUsage.STORAGE, 'grad');
    const partialsBuf = buf(device, numMseGroups * f32, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, 'mse_partials');
    const stagingBuf = buf(device, numMseGroups * f32, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'mse_staging');
    const thetaStagingBuf = buf(device, d * f32, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'theta_staging');
    const paramsBuf = buf(device, 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'params');

    // --- Transferencia CPU -> GPU (medida) ---
    const tTr0 = performance.now();
    device.queue.writeBuffer(xBuf, 0, X);
    device.queue.writeBuffer(yBuf, 0, y);
    device.queue.writeBuffer(thetaBuf, 0, new Float32Array(d)); // theta inicial = 0
    device.queue.writeBuffer(gradBuf, 0, new Float32Array(d));
    const params = new ArrayBuffer(16);
    const pv = new DataView(params);
    pv.setUint32(0, N, true);
    pv.setUint32(4, d, true);
    pv.setFloat32(8, alpha, true);
    device.queue.writeBuffer(paramsBuf, 0, params);
    // writeBuffer es encolado; esperar a que el trabajo se complete
    // para que la medida incluya la transferencia real.
    await device.queue.onSubmittedWorkDone();
    const transferMs = performance.now() - tTr0;
    els.transfer.textContent = `${fmt(transferMs, 1)} ms`;

    const bindGroup = device.createBindGroup({
      layout: pipelines.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: xBuf } },
        { binding: 1, resource: { buffer: thetaBuf } },
        { binding: 2, resource: { buffer: yPredBuf } },
        { binding: 3, resource: { buffer: yBuf } },
        { binding: 4, resource: { buffer: residualBuf } },
        { binding: 5, resource: { buffer: gradBuf } },
        { binding: 6, resource: { buffer: partialsBuf } },
        { binding: 7, resource: { buffer: paramsBuf } },
      ],
    });

    // --- Bucle de entrenamiento ---
    const history = [];
    let totalMs = 0;
    log(`Entrenando… N=${N}, D=${nFeatures}, alpha=${alpha}, épocas=${epochs}`);
    for (let epoch = 0; epoch < epochs; epoch++) {
      const t0 = performance.now();
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipelines.predict);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(N / 256));
      pass.setPipeline(pipelines.gradient);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(d); // un workgroup por parámetro
      pass.setPipeline(pipelines.mse);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(numMseGroups);
      pass.setPipeline(pipelines.update);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(d / 64));
      pass.end();
      encoder.copyBufferToBuffer(partialsBuf, 0, stagingBuf, 0, numMseGroups * f32);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      const epochMs = performance.now() - t0;
      totalMs += epochMs;

      await stagingBuf.mapAsync(GPUMapMode.READ);
      const partials = new Float32Array(stagingBuf.getMappedRange().slice(0));
      stagingBuf.unmap();
      let sumSq = 0;
      for (let i = 0; i < partials.length; i++) sumSq += partials[i];
      const mse = sumSq / N;
      history.push({ epoch: epoch + 1, mse, ms: epochMs });
      if ((epoch + 1) % 10 === 0 || epoch === 0 || epoch === epochs - 1) {
        log(`Época ${epoch + 1}/${epochs} — MSE=${fmt(mse, 6)} · ${fmt(epochMs, 2)} ms`);
        drawChart(history);
      }
    }

    // --- Lectura de theta final (GPU -> CPU) ---
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(thetaBuf, 0, thetaStagingBuf, 0, d * f32);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await thetaStagingBuf.mapAsync(GPUMapMode.READ);
    const thetaFinal = new Float32Array(thetaStagingBuf.getMappedRange().slice(0));
    thetaStagingBuf.unmap();

    const lastMse = history[history.length - 1].mse;
    const r2 = 1 - lastMse / varY;
    els.epochMs.textContent = `${fmt(totalMs / epochs, 2)} ms / época`;
    els.totalMs.textContent = `${fmt(totalMs, 1)} ms (${epochs} épocas)`;
    els.mse.textContent = fmt(lastMse, 6);
    els.r2.textContent = fmt(r2, 6);
    els.thetaTable.innerHTML =
      '<tr><th>j</th><th>θ verdadero</th><th>θ aprendido</th><th>error</th></tr>' +
      Array.from(thetaFinal).map((v, j) =>
        `<tr><td>${j}</td><td>${fmt(thetaTrue[j])}</td><td>${fmt(v)}</td><td>${fmt(v - thetaTrue[j])}</td></tr>`
      ).join('');
    els.history.textContent = history.map((h) => `época ${h.epoch}: MSE=${fmt(h.mse, 6)} (${fmt(h.ms, 2)} ms)`).join('\n');
    // Fila CSV para la tabla comparativa del Paso 2 (ver benchmark.md).
    const csv = `${N},${nFeatures},${alpha},${epochs},${seed},${fmt(totalMs / epochs, 3)},${fmt(lastMse, 6)},${fmt(r2, 6)},${fmt(warmupMs, 1)},${fmt(transferMs, 1)}`;
    els.csvRow.textContent = csv;
    els.copyCsvBtn.disabled = false;
    els.copyCsvBtn.onclick = async () => {
      try {
        await navigator.clipboard.writeText(csv);
        els.copyCsvBtn.textContent = '¡Copiado!';
        setTimeout(() => { els.copyCsvBtn.textContent = 'Copiar fila CSV'; }, 2000);
      } catch {
        els.csvRow.textContent = csv + '\n(Copia manual: el portapapeles no está disponible en este contexto.)';
      }
    };
    drawChart(history);
    log(`Listo. MSE final=${fmt(lastMse, 6)}, R²=${fmt(r2, 6)}, ${fmt(totalMs / epochs, 2)} ms/época.`);
  } catch (err) {
    console.error(err);
    log(`Error: ${err.message}`, true);
  } finally {
    els.trainBtn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Gráfica MSE vs. época (canvas, sin librerías)
// ---------------------------------------------------------------------------
function drawChart(history) {
  const c = els.chart;
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, W, H);
  if (history.length < 2) return;
  const maxMse = Math.max(...history.map((h) => h.mse)) * 1.05 || 1;
  const minMse = 0;
  ctx.strokeStyle = '#999';
  ctx.strokeRect(40, 10, W - 50, H - 40);
  ctx.fillStyle = '#333';
  ctx.font = '11px sans-serif';
  ctx.fillText(`MSE máx ${fmt(maxMse, 4)}`, 45, 22);
  ctx.fillText('0', 45, H - 18);
  ctx.fillText('época →', W - 70, H - 18);
  ctx.strokeStyle = '#1565c0';
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((h, i) => {
    const x = 40 + (i / (history.length - 1)) * (W - 50);
    const y = 10 + (1 - (h.mse - minMse) / (maxMse - minMse)) * (H - 40);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

els.trainBtn.addEventListener('click', train);

// Detección temprana de WebGPU al cargar la página.
(async () => {
  try {
    await initWebGPU();
    log('WebGPU listo. Configura los parámetros y pulsa Entrenar.');
  } catch (err) {
    console.error(err);
    els.trainBtn.disabled = true;
    log(`WebGPU no disponible: ${err.message}`, true);
  }
})();
