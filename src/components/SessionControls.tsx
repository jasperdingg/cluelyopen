import { useState } from "react";
import type { Mode, RecordingState } from "../lib/types";

interface Props {
  recording: RecordingState;
  busy: "starting" | "stopping" | null;
  onStart: (mode: Mode, inPerson: boolean) => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
}

export function SessionControls({ recording, busy, onStart, onPause, onResume, onStop }: Props) {
  const [mode, setMode] = useState<Mode>("meeting");
  const [inPerson, setInPerson] = useState(false);

  if (busy === "starting") return <div className="controls muted">Loading speech model…</div>;
  if (busy === "stopping") return <div className="controls muted">Finishing transcript…</div>;

  if (recording.session_id === null) {
    return (
      <div className="controls">
        <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
          <option value="meeting">Meeting</option>
          <option value="lecture">Lecture</option>
        </select>
        <label className="check">
          <input type="checkbox" checked={inPerson} onChange={(e) => setInPerson(e.target.checked)} />
          In person
        </label>
        <button className="primary" onClick={() => onStart(mode, inPerson)}>
          Start
        </button>
      </div>
    );
  }

  return (
    <div className="controls">
      <span className={recording.paused ? "dot paused" : "dot live"} />
      <span>{recording.paused ? "Paused" : "Recording"}</span>
      {recording.paused ? <button onClick={onResume}>Resume</button> : <button onClick={onPause}>Pause</button>}
      <button className="danger" onClick={onStop}>
        Stop
      </button>
    </div>
  );
}
