import { useEffect, useRef } from "react";
import { formatOffset, SOURCE_LABEL } from "../lib/format";
import type { Segment } from "../lib/types";

export function TranscriptView({ segments, live }: { segments: Segment[]; live: boolean }) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (live) endRef.current?.scrollIntoView({ block: "end" });
  }, [segments.length, live]);

  if (segments.length === 0) {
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
      <div ref={endRef} />
    </div>
  );
}
