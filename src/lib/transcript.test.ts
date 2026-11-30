import { describe, expect, it } from "vitest";
import { mergeSegment, removeSegments } from "./transcript";
import type { Segment } from "./types";

const seg = (id: number, start_ms: number): Segment => ({
  id,
  session_id: 1,
  source: "them",
  start_ms,
  end_ms: start_ms + 1000,
  text: `line ${id}`,
});

describe("mergeSegment", () => {
  it("appends in-order segments", () => {
    expect(mergeSegment([seg(1, 0)], seg(2, 2000)).map((s) => s.id)).toEqual([1, 2]);
  });

  it("ignores a segment it already has", () => {
    const list = [seg(1, 0)];
    expect(mergeSegment(list, seg(1, 0))).toBe(list);
  });

  it("sorts a late-arriving earlier segment into place", () => {
    const list = [seg(1, 0), seg(2, 5000)];
    expect(mergeSegment(list, seg(3, 2000)).map((s) => s.id)).toEqual([1, 3, 2]);
  });
});

describe("removeSegments", () => {
  it("drops the given ids", () => {
    expect(removeSegments([seg(1, 0), seg(2, 1), seg(3, 2)], [2]).map((s) => s.id)).toEqual([1, 3]);
  });
});
