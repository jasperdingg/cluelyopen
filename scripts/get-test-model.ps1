# Downloads the tiny English Whisper model used by the ignored integration tests.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$dir = Join-Path $PSScriptRoot "..\target\test-models"
New-Item -ItemType Directory -Force $dir | Out-Null
$dest = Join-Path $dir "ggml-tiny.en.bin"
$expected = "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f"
if (-not (Test-Path $dest)) {
    Invoke-WebRequest "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin" -OutFile $dest
}
$actual = (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) {
    Remove-Item $dest
    throw "checksum mismatch: $actual"
}
"OK: $dest"
