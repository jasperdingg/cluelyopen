import { useEffect, useRef, useState } from "react";
import "./App.css";
import { ModelSetup } from "./components/ModelSetup";
import { SessionControls } from "./components/SessionControls";
import { SessionList } from "./components/SessionList";
import { TranscriptView } from "./components/TranscriptView";
import { api, events } from "./lib/api";
import { applyPreview, clearPreview, mergeSegment, previewLines, removeSegments, type Previews } from "./lib/transcript";
import type { Mode, ModelStatus, RecordingState, Segment, Session } from "./lib/types";

export default function App() {
  const [model, setModel] = useState<ModelStatus | null>(null);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [previews, setPreviews] = useState<Previews>({});
  const [recording, setRecording] = useState<RecordingState>({ session_id: null, paused: false });
  const [busy, setBusy] = useState<"starting" | "stopping" | null>(null);
  const [warning, setWarning] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const selectedRef = useRef<number | null>(null);
  selectedRef.current = selectedId;

  useEffect(() => {
    api.modelStatus().then(setModel).catch((e) => setError(String(e)));
    api.listSessions().then(setSessions).catch((e) => setError(String(e)));
    api.recordingState().then((r) => {
      setRecording(r);
      if (r.session_id !== null) setSelectedId(r.session_id);
    });
  }, []);

  useEffect(() => {
    const subscriptions = [
      events.onSegment((seg) => {
        if (seg.session_id !== selectedRef.current) return;
        setSegments((list) => mergeSegment(list, seg));
        setPreviews((p) => clearPreview(p, seg.source));
      }),
      events.onPreview((preview) => {
        if (preview.session_id === selectedRef.current) setPreviews((p) => applyPreview(p, preview));
      }),
      events.onSegmentsRemoved((ids) => setSegments((list) => removeSegments(list, ids))),
      events.onRecordingState((state) => {
        setRecording(state);
        if (state.session_id === null) setPreviews({});
      }),
      events.onWarning(setWarning),
    ];
    return () => {
      subscriptions.forEach((p) => p.then((unlisten) => unlisten()));
    };
  }, []);

  useEffect(() => {
    setPreviews({});
    if (selectedId === null) {
      setSegments([]);
      return;
    }
    const id = selectedId;
    api
      .getSegments(id)
      // Keep any live segments that arrived while loading.
      .then((loaded) => setSegments((current) => current.filter((s) => s.session_id === id).reduce(mergeSegment, loaded)))
      .catch((e) => setError(String(e)));
  }, [selectedId]);

  async function start(mode: Mode, inPerson: boolean) {
    setError(null);
    setWarning(null);
    setBusy("starting");
    try {
      const session = await api.startSession(mode, inPerson);
      setSessions((list) => [session, ...list]);
      setSegments([]);
      setSelectedId(session.id);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  }

  async function stop() {
    setBusy("stopping");
    try {
      await api.stopSession();
      setSessions(await api.listSessions());
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  }

  async function run(action: () => Promise<void>) {
    try {
      await action();
    } catch (e) {
      setError(String(e));
    }
  }

  if (!model) return null;
  if (!model.installed) {
    return <ModelSetup status={model} onInstalled={() => api.modelStatus().then(setModel)} />;
  }

  return (
    <div className="app">
      <header>
        <h1>cluelyopen</h1>
        <SessionControls
          recording={recording}
          busy={busy}
          onStart={start}
          onPause={() => run(api.pauseSession)}
          onResume={() => run(api.resumeSession)}
          onStop={stop}
        />
      </header>
      {warning && (
        <div className="banner warn" onClick={() => setWarning(null)}>
          {warning}
        </div>
      )}
      {error && (
        <div className="banner error" onClick={() => setError(null)}>
          {error}
        </div>
      )}
      <main>
        <SessionList sessions={sessions} selectedId={selectedId} liveId={recording.session_id} onSelect={setSelectedId} />
        <TranscriptView segments={segments} previews={previewLines(previews)} live={selectedId !== null && selectedId === recording.session_id} />
      </main>
    </div>
  );
}
