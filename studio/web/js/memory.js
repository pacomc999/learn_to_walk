// The page's own memory, for the readout at the bottom of the sidebar:
// the JavaScript memory of this tab (Chrome and Edge only) and how much the studio keeps in the browser's storage.

const MEGABYTE = 1e6;

// { heapMb: number or null, storedMb: number or null }
export async function pageMemory() {
  const heap = performance.memory ? performance.memory.usedJSHeapSize / MEGABYTE : null;
  let stored = null;
  try {
    if (navigator.storage && navigator.storage.estimate) stored = (await navigator.storage.estimate()).usage / MEGABYTE;
  } catch { /* some browsers keep this private */ }
  return { heapMb: heap, storedMb: stored };
}

// "35 MB", or "1.2 GB" for big numbers
export function fmtMegabytes(megabytes) {
  if (megabytes === null || megabytes === undefined) return "-";
  if (megabytes >= 1000) return `${(megabytes / 1000).toFixed(1)} GB`;
  return `${Math.round(megabytes)} MB`;
}
