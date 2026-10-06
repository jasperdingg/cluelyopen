import { useEffect, useState } from "react";
import { api, events } from "../lib/api";
import { formatBytes } from "../lib/format";
import type { ModelProgress, ModelStatus } from "../lib/types";

export function ModelSetup({ status, onInstalled }: { status: ModelStatus; onInstalled: () => void }) {
  const [progress, setProgress] = useState<ModelProgress | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const unlisten = events.onModelProgress(setProgress);
    return () => {
      unlisten.then((f) => f());
    };
  }, []);

  async function download() {
    setError(null);
    setProgress({ downloaded: 0, total: status.size });
    try {
      await api.downloadModel();
      onInstalled();
    } catch (e) {
      setError(String(e));
      setProgress(null);
    }
  }

  const percent = progress ? Math.floor((progress.downloaded / progress.total) * 100) : 0;
  return (
    <div className="setup">
      <h1>Speech model needed</h1>
      <p>
        cluelyopen transcribes on your GPU with Whisper large-v3-turbo. It's a one-time {formatBytes(status.size)}{" "}
        download from Hugging Face; after that, audio never leaves your laptop.
      </p>
      {progress ? (
        <>
          <progress max={100} value={percent} />
          <p className="muted">
            {percent}% · {formatBytes(progress.downloaded)} of {formatBytes(progress.total)}
          </p>
        </>
      ) : (
        <button className="primary" onClick={download}>
          Download model
        </button>
      )}
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}
