/* Linked cursors: plots with one `syncKey` share the cursor's x. */
type SyncFn = (x: number | null, from: symbol) => void;
const SYNC = new Map<string, Set<SyncFn>>();
export function publishCursor(key: string, x: number | null, from: symbol) {
  for (const fn of SYNC.get(key) ?? []) fn(x, from);
}
export function subscribeCursor(key: string, fn: SyncFn): () => void {
  let set = SYNC.get(key);
  if (!set) { set = new Set(); SYNC.set(key, set); }
  set.add(fn);
  return () => { set!.delete(fn); if (!set!.size) SYNC.delete(key); };
}
