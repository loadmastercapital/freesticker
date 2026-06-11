/* eslint-disable @typescript-eslint/no-explicit-any */
// Bundled separately into an IIFE string — do not import directly.

import * as ort from 'onnxruntime-web';

const MODEL_URL =
  'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx';

const INPUT_SIZE = 1024;
const MEAN = [0.5, 0.5, 0.5];
const STD  = [1.0, 1.0, 1.0];

let session: ort.InferenceSession | null = null;

function post(msg: Record<string, unknown>) { self.postMessage(msg); }

async function fetchWithProgress(url: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching model`);
  const total = parseInt(res.headers.get('content-length') ?? '0', 10);
  const reader = res.body!.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total > 0) post({ type: 'progress', percent: Math.round((received / total) * 100) });
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return buf.buffer;
}

async function getSession(): Promise<ort.InferenceSession> {
  if (session) return session;
  const hasWebGL = (() => {
    try { const c = new OffscreenCanvas(1, 1); return !!(c.getContext('webgl') || c.getContext('webgl2')); }
    catch { return false; }
  })();
  post({ type: 'status', status: 'downloading' });
  const buf = await fetchWithProgress(MODEL_URL);
  post({ type: 'status', status: 'loading' });
  session = await ort.InferenceSession.create(buf, {
    executionProviders: (hasWebGL ? ['webgl', 'wasm'] : ['wasm']) as any,
  });
  return session;
}

function sigmoid(x: number) { return 1 / (1 + Math.exp(-x)); }

async function preprocess(blob: Blob) {
  const bmp = await createImageBitmap(blob);
  const origW = bmp.width, origH = bmp.height;
  const canvas = new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(bmp, 0, 0, INPUT_SIZE, INPUT_SIZE);
  bmp.close();
  const { data } = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const N = INPUT_SIZE * INPUT_SIZE;
  const tensor = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    tensor[i]         = (data[i * 4]     / 255 - MEAN[0]) / STD[0];
    tensor[N + i]     = (data[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    tensor[2 * N + i] = (data[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return { tensor: new ort.Tensor('float32', tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]), origW, origH };
}

async function composite(blob: Blob, maskF32: Float32Array, maskW: number, maskH: number, alreadySigmoid: boolean): Promise<Blob> {
  const bmp = await createImageBitmap(blob);
  const { width: w, height: h } = bmp;
  const maskRGBA = new Uint8ClampedArray(maskW * maskH * 4);
  for (let i = 0; i < maskW * maskH; i++) {
    const v = Math.round((alreadySigmoid ? maskF32[i] : sigmoid(maskF32[i])) * 255);
    maskRGBA[i * 4] = maskRGBA[i * 4 + 1] = maskRGBA[i * 4 + 2] = v;
    maskRGBA[i * 4 + 3] = 255;
  }
  const maskBmp = await createImageBitmap(new ImageData(maskRGBA, maskW, maskH));
  const mc = new OffscreenCanvas(w, h);
  const mCtx = mc.getContext('2d')!;
  mCtx.drawImage(maskBmp, 0, 0, w, h);
  const scaled = mCtx.getImageData(0, 0, w, h);
  const rc = new OffscreenCanvas(w, h);
  const rCtx = rc.getContext('2d')!;
  rCtx.drawImage(bmp, 0, 0);
  const img = rCtx.getImageData(0, 0, w, h);
  for (let i = 0; i < w * h; i++) img.data[i * 4 + 3] = scaled.data[i * 4];
  rCtx.putImageData(img, 0, 0);
  return rc.convertToBlob({ type: 'image/png' });
}

self.onmessage = async ({ data }: MessageEvent) => {
  if (data.type !== 'remove') return;
  try {
    const sess = await getSession();
    post({ type: 'status', status: 'processing' });
    const blob: Blob = data.blob;
    const { tensor, origW, origH } = await preprocess(blob);
    const inputName = sess.inputNames[0];
    const results = await sess.run({ [inputName]: tensor });
    const out = results[sess.outputNames[0]];
    const maskF32 = out.data as Float32Array;
    const maskH = out.dims[out.dims.length - 2] as number;
    const maskW = out.dims[out.dims.length - 1] as number;
    const sampleMax = maskF32.slice(0, 1000).reduce((a, v) => Math.max(a, v), -Infinity);
    const sampleMin = maskF32.slice(0, 1000).reduce((a, v) => Math.min(a, v), Infinity);
    const alreadySigmoid = sampleMax <= 1.0 && sampleMin >= 0.0;

    // Quality check
    let bgPixels = 0;
    for (let i = 0; i < maskF32.length; i++) {
      if ((alreadySigmoid ? maskF32[i] : sigmoid(maskF32[i])) < 0.15) bgPixels++;
    }
    const bgRemoved = bgPixels / maskF32.length > 0.03;

    const result = await composite(blob, maskF32, maskW, maskH, alreadySigmoid);
    post({ type: 'result', blob: result, bgRemoved, origW, origH });
  } catch (err: any) {
    post({ type: 'error', message: err?.message ?? String(err) });
  }
};
