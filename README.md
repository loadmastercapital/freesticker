# @loadmaster/freesticker

In-browser AI background removal. No server. No account. No uploads.

Powered by [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) + onnxruntime-web. The model runs entirely on the user's device via WebGL (GPU) with a WASM fallback.

## Install

```bash
npm install @loadmaster/freesticker onnxruntime-web
```

> `onnxruntime-web` is a peer dependency — you control the version.

## Usage

```ts
import { createRemover } from '@loadmaster/freesticker';

const remover = createRemover();

// Optional: track download + inference progress
const unsub = remover.on(event => {
  if (event.type === 'progress') console.log(`Downloading model: ${event.percent}%`);
  if (event.type === 'status')   console.log(event.status); // 'downloading' | 'loading' | 'processing'
});

// Remove background — returns a PNG Blob with transparent background
const input = document.querySelector('input[type=file]').files[0];
const { blob, bgRemoved } = await remover.remove(input);

if (!bgRemoved) {
  console.warn('Model kept everything opaque — try a photo with more contrast');
}

// Use the result
const url = URL.createObjectURL(blob);
document.querySelector('img').src = url;

// Clean up when done
unsub();
remover.destroy();
```

## API

### `createRemover(): Remover`

Creates a new remover instance backed by a dedicated Web Worker. The model is downloaded from HuggingFace on first use and cached by the browser thereafter (~44 MB, one-time).

### `remover.remove(input, opts?): Promise<RemoveResult>`

| Param | Type | Description |
|---|---|---|
| `input` | `Blob \| File` | Source image (any format the browser can decode) |
| `opts.signal` | `AbortSignal` | Cancel the operation |

Returns:

```ts
{
  blob:       Blob;    // PNG with transparent background
  bgRemoved:  boolean; // false if model kept everything opaque
  origW:      number;  // original image width in px
  origH:      number;  // original image height in px
}
```

### `remover.on(listener): () => void`

Subscribe to events. Returns an unsubscribe function.

```ts
type RmbgEvent =
  | { type: 'progress'; percent: number }
  | { type: 'status';   status: 'downloading' | 'loading' | 'processing' }
```

### `remover.destroy()`

Terminates the Web Worker. Call this when you're done (e.g. component unmount).

## Framework examples

### React

```tsx
import { useEffect, useRef } from 'react';
import { createRemover, type Remover } from '@loadmaster/freesticker';

export function useRemover() {
  const ref = useRef<Remover | null>(null);
  if (!ref.current) ref.current = createRemover();
  useEffect(() => () => ref.current?.destroy(), []);
  return ref.current;
}
```

### Vue

```ts
import { onUnmounted } from 'vue';
import { createRemover } from '@loadmaster/freesticker';

const remover = createRemover();
onUnmounted(() => remover.destroy());
```

### Vanilla

```html
<script type="module">
  import { createRemover } from 'https://cdn.jsdelivr.net/npm/@loadmaster/freesticker/dist/index.js';
  const remover = createRemover();
  // ...
</script>
```

## Vite / ONNX WASM config

onnxruntime-web needs its WASM files served as static assets. Add this to `vite.config.ts`:

```ts
import { defineConfig } from 'vite';

export default defineConfig({
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  server: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
});
```

## License

MIT - runtime code only. The RMBG-1.4 model is licensed under the [Bria AI non-commercial license](https://bria.ai/rmbg-1-4-model-license/). For commercial use, contact Bria AI or wait for an MIT-licensed replacement model.
