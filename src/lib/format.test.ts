import { describe, expect, it } from "vitest";
import { formatBytes, formatOffset, sessionLabel } from "./format";
import type { Session } from "./types";

describe("formatOffset", () => {
  it.each([
    [0, "00:00"],
    [65_000, "01:05"],
    [3_725_000, "1:02:05"],
    [-500, "00:00"],
  ])("%i ms -> %s", (ms, text) => {
    expect(formatOffset(ms)).toBe(text);
  });
});

describe("formatBytes", () => {
  it.each([
    [512, "512 B"],
    [2048, "2 KB"],
    [874_188_075, "834 MB"],
    [1_610_612_736, "1.5 GB"],
  ])("%i -> %s", (n, text) => {
    expect(formatBytes(n)).toBe(text);
  });
});

describe("sessionLabel", () => {
  const base: Session = { id: 1, mode: "lecture", in_person: false, title: null, started_at: 0, ended_at: null };

  it("uses the title when there is one", () => {
    expect(sessionLabel({ ...base, title: "Linear algebra" })).toBe("Linear algebra");
  });

  it("falls back to mode and start time", () => {
    expect(sessionLabel(base).startsWith("Lecture · ")).toBe(true);
  });
});
