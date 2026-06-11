import { WORKER_CODE } from './worker-code.generated';

export interface RemoveOptions {
  signal?: AbortSignal;
}

export interface RemoveResult {
  blob: Blob;
  bgRemoved: boolean;
  origW: number;
  origH: number;
}

export type RmbgEvent =
  | { type: 'progress'; percent: number }
  | { type: 'status';   status: 'downloading' | 'loading' | 'processing' };

type Listener = (event: RmbgEvent) => void;

export interface Remover {
  /** Remove the background from an image blob or File. */
  remove(input: Blob | File, opts?: RemoveOptions): Promise<RemoveResult>;
  /** Subscribe to download/inference progress events. */
  on(listener: Listener): () => void;
  /** Terminate the underlying worker. Call when done. */
  destroy(): void;
}

export function createRemover(): Remover {
  // Inline worker so the package works with any bundler — no Worker URL config needed.
  const blob = new Blob([WORKER_CODE], { type: 'text/javascript' });
  const url  = URL.createObjectURL(blob);
  const worker = new Worker(url);
  URL.revokeObjectURL(url); // safe to revoke after construction

  const listeners = new Set<Listener>();

  worker.onmessage = ({ data }) => {
    if (data.type === 'progress' || data.type === 'status') {
      listeners.forEach(fn => fn(data as RmbgEvent));
    }
  };

  return {
    remove(input, opts) {
      return new Promise<RemoveResult>((resolve, reject) => {
        const onAbort = () => { reject(new DOMException('Aborted', 'AbortError')); };
        opts?.signal?.addEventListener('abort', onAbort, { once: true });

        const prev = worker.onmessage;
        worker.onmessage = ({ data }) => {
          if (data.type === 'progress' || data.type === 'status') {
            listeners.forEach(fn => fn(data as RmbgEvent));
            return;
          }
          worker.onmessage = prev;
          opts?.signal?.removeEventListener('abort', onAbort);
          if (data.type === 'result') resolve(data as RemoveResult);
          else reject(new Error(data.message ?? 'Unknown worker error'));
        };

        worker.postMessage({ type: 'remove', blob: input });
      });
    },

    on(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },

    destroy() {
      worker.terminate();
      listeners.clear();
    },
  };
}
