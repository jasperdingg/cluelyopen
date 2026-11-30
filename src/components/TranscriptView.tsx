import { useEffect, useRef } from "react";
import { formatOffset, SOURCE_LABEL } from "../lib/format";
import type { Preview, Segment } from "../lib/types";

interface Props {
  segments: Segment[];
  /** Live, unsaved lines for phrases still being spoken. */
  previews: Preview[];
  live: boolean;
}

export function TranscriptView({ segments, previews, live }: Props) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (live) endRef.current?.scrollIntoView({ block: "end" });
  }, [segments.length, previews, live]);

  if (segments.length === 0 && previews.length === 0) {
    return (
      <div className="transcript empty muted">
        {live ? "Listening… text appears a second or two after someone finishes a phrase." : "No transcript."}
      </div>
    );
  }

  return (
    <div className="transcript">
      {segments.map((s) => (
        <p key={s.id} className={`line ${s.source}`}>
          <span className="time">{formatOffset(s.start_ms)}</span>
          <span className="who">{SOURCE_LABEL[s.source]}</span>
          <span className="text">{s.text}</span>
        </p>
      ))}
      {previews.map((p) => (
        <p key={`preview-${p.source}`} className={`line preview ${p.source}`}>
          <span className="time">{formatOffset(p.start_ms)}</span>
          <span className="who">{SOURCE_LABEL[p.source]}</span>
          <span className="text">{p.text}</span>
        </p>
      ))}
      <div ref={endRef} />
    </div>
  );
}
