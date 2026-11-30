import { sessionLabel } from "../lib/format";
import type { Session } from "../lib/types";

interface Props {
  sessions: Session[];
  selectedId: number | null;
  liveId: number | null;
  onSelect: (id: number) => void;
}

export function SessionList({ sessions, selectedId, liveId, onSelect }: Props) {
  return (
    <nav className="sessions">
      {sessions.length === 0 && <p className="muted pad">No sessions yet.</p>}
      {sessions.map((s) => (
        <button key={s.id} className={s.id === selectedId ? "session selected" : "session"} onClick={() => onSelect(s.id)}>
          {s.id === liveId && <span className="dot live" />}
          {sessionLabel(s)}
        </button>
      ))}
    </nav>
  );
}
