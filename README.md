# cluelyopen

A personal, Windows-only meeting and lecture assistant. It records your mic and system audio, transcribes them locally with Whisper on your GPU, and saves the transcripts on your own machine. Live Claude answers and after-session notes are planned next.

## Run

You'll need Windows 11, Rust, Node 20+, Visual Studio Build Tools 2022, LLVM and CUDA 12.9.

```
npm install
npx tauri dev
```

On first launch it downloads an 834 MB speech model.
