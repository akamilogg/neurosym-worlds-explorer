# Runs `python -m parasite_world <args>` with the GPU environment of this machine (Torch + Triton for Windows).
# Usage, from the repository root:  .\lib\python\parasite.ps1 life runs/.models/qwen05 runs/parasite-ep2-b --tasks 300
param([Parameter(ValueFromRemainingArguments = $true)] $Rest)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '../..')
$python = if ($env:PARASITE_PYTHON) { $env:PARASITE_PYTHON } else { 'E:\infinity-server\infinity-env\Scripts\python.exe' }
$env:PYTHONPATH = (Join-Path $root 'lib/python') + ';' + (Join-Path $root 'runs/.triton')
$env:CC = Join-Path $root 'runs/.triton/triton/runtime/tcc/tcc.exe'
$env:TRITON_CACHE_DIR = Join-Path $root 'runs/.triton-cache'
Push-Location $root
try {
    & $python -m parasite_world @Rest
    if ($LASTEXITCODE -ne 0) { throw "parasite_world ended with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
