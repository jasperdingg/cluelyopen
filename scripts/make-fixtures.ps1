# Generates the speech WAV fixtures used by cluely-core tests (16 kHz, 16-bit, mono) with Windows TTS.
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$dir = Join-Path $PSScriptRoot "..\crates\core\tests\fixtures"
New-Item -ItemType Directory -Force $dir | Out-Null
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)

function Save-Speech([string]$name, [scriptblock]$build) {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $synth.SetOutputToWaveFile((Join-Path $dir $name), $format)
    $prompt = New-Object System.Speech.Synthesis.PromptBuilder
    & $build $prompt
    $synth.Speak($prompt)
    $synth.Dispose()
}

# 1 s silence, sentence, 2 s silence, sentence, 1 s silence.
Save-Speech "hello.wav" {
    param($p)
    $p.AppendBreak([TimeSpan]::FromSeconds(1))
    $p.AppendText("Hello, this is a test of the transcription system.")
    $p.AppendBreak([TimeSpan]::FromSeconds(2))
    $p.AppendText("The quick brown fox jumps over the lazy dog.")
    $p.AppendBreak([TimeSpan]::FromSeconds(1))
}

# A single short word; tests trim the surrounding silence to get well under 1 s of audio.
Save-Speech "yes.wav" { param($p) $p.AppendText("Yes.") }

Get-ChildItem $dir | ForEach-Object { "{0}: {1} bytes" -f $_.Name, $_.Length }
