import type { Preview, Segment, Source } from "./types";

/** Adds a segment, ignoring duplicates and keeping the list ordered by start time. */
export function mergeSegment(list: Segment[], seg: Segment): Segment[] {
  if (list.some((s) => s.id === seg.id)) return list;
  const next = [...list, seg];
  // Segments from two sources can arrive slightly out of order; sort only when needed.
  if (list.length > 0 && list[list.length - 1].start_ms > seg.start_ms) {
    next.sort((a, b) => a.start_ms - b.start_ms || a.id - b.id);
  }
  return next;
}

export function removeSegments(list: Segment[], ids: number[]): Segment[] {
  const drop = new Set(ids);
  return list.filter((s) => !drop.has(s.id));
}

/** The current live preview per speaker. */
export type Previews = Partial<Record<Source, Preview>>;

/** Shows or updates a speaker's live preview; each speaker has at most one. */
export function applyPreview(previews: Previews, preview: Preview): Previews {
  return { ...previews, [preview.source]: preview };
}

/** Removes a speaker's preview, e.g. when their finished line arrives. */
export function clearPreview(previews: Previews, source: Source): Previews {
  if (!previews[source]) return previews;
  const next = { ...previews };
  delete next[source];
  return next;
}

export function previewLines(previews: Previews): Preview[] {
  return Object.values(previews)
    .filter((p): p is Preview => p !== undefined)
    .sort((a, b) => a.start_ms - b.start_ms);
}
