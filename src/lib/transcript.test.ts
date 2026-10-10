import { describe, expect, it } from "vitest";
import { applyPreview, clearPreview, mergeSegment, previewLines, removeSegments } from "./transcript";
import type { Preview, Segment } from "./types";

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

describe("previews", () => {
  const preview = (source: Preview["source"], start_ms: number, text: string): Preview => ({
    session_id: 1,
    source,
    start_ms,
    text,
  });

  it("keeps one preview per speaker, replacing it as the phrase grows", () => {
    let p = applyPreview({}, preview("them", 1000, "so the"));
    p = applyPreview(p, preview("them", 1000, "so the plan is"));
    p = applyPreview(p, preview("me", 3000, "right"));
    expect(previewLines(p).map((x) => x.text)).toEqual(["so the plan is", "right"]);
  });

  it("clears a speaker's preview when their finished line arrives", () => {
    const p = applyPreview(applyPreview({}, preview("them", 1000, "so the plan")), preview("me", 3000, "right"));
    expect(previewLines(clearPreview(p, "them")).map((x) => x.source)).toEqual(["me"]);
  });

  it("lists previews in time order", () => {
    const p = applyPreview(applyPreview({}, preview("me", 5000, "later")), preview("them", 1000, "earlier"));
    expect(previewLines(p).map((x) => x.text)).toEqual(["earlier", "later"]);
  });
});
