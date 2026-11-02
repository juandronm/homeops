<#
.SYNOPSIS
    Pull the HomeOps default models into Ollama and check the GPU setup.

.DESCRIPTION
    Reads LLM_MODEL, VISION_MODEL and EMBED_MODEL from .env (falls back to the
    RTX 4060 defaults), warns about missing OLLAMA_* settings, pulls each model,
    then warms up the text model and checks it runs fully on the GPU.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\pull_models.ps1

.EXAMPLE
    .\scripts\pull_models.ps1 -Models qwen3:4b -SkipGpuCheck
#>
[CmdletBinding()]
param(
    [string[]]$Models,
    [string]$EnvFile = (Join-Path $PSScriptRoot "..\.env"),
    [switch]$SkipGpuCheck
)

# Not "Stop": PS 5.1 turns ollama's progress output on stderr into errors.
$ErrorActionPreference = "Continue"

function Read-DotEnv([string]$Path) {
    $values = @{}
    if (-not (Test-Path $Path)) { return $values }
    foreach ($line in Get-Content $Path) {
        # KEY=value  # optional comment
        if ($line -match '^\s*([A-Z_][A-Z0-9_]*)\s*=\s*([^#]*)') {
            $values[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'")
        }
    }
    return $values
}

function Get-Setting([hashtable]$DotEnv, [string]$Name, [string]$Default) {
    $fromProcess = [Environment]::GetEnvironmentVariable($Name)
    if ($fromProcess) { return $fromProcess }
    if ($DotEnv.ContainsKey($Name) -and $DotEnv[$Name]) { return $DotEnv[$Name] }
    return $Default
}

# --- 1. Ollama installed? ---
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    throw "ollama not found on PATH. Install it from https://ollama.com/download"
}
Write-Host "Using $(ollama --version)"

# --- 2. Recommended OLLAMA_* settings (README, 'Models' section) ---
$recommended = [ordered]@{
    OLLAMA_MAX_LOADED_MODELS = "2"  # qwen3:8b on the GPU + bge-m3 on the CPU
    OLLAMA_NUM_PARALLEL      = "1"
    OLLAMA_FLASH_ATTENTION   = "1"
    OLLAMA_KV_CACHE_TYPE     = "q8_0"
    OLLAMA_KEEP_ALIVE        = "30m"
    OLLAMA_CONTEXT_LENGTH    = "8192"
}
$settingsOk = $true
foreach ($name in $recommended.Keys) {
    # Ollama reads user/machine vars, so check those, not only this shell
    $value = [Environment]::GetEnvironmentVariable($name, "User")
    if (-not $value) { $value = [Environment]::GetEnvironmentVariable($name, "Machine") }
    if ($value -ne $recommended[$name]) {
        $settingsOk = $false
        $shown = if ($value) { $value } else { "<not set>" }
        Write-Warning "$name is $shown, recommended $($recommended[$name])"
    }
}
if ($settingsOk) { Write-Host "OLLAMA_* settings: OK" }
else { Write-Host "Set the vars with: setx NAME VALUE, then restart Ollama." }

# --- 3. Pull models ---
$dotEnv = Read-DotEnv $EnvFile
$textModel = Get-Setting $dotEnv "LLM_MODEL" "qwen3:8b"
if (-not $Models) {
    $Models = @(
        $textModel,
        (Get-Setting $dotEnv "VISION_MODEL" "qwen2.5vl:7b"),
        (Get-Setting $dotEnv "EMBED_MODEL" "bge-m3")
    ) | Select-Object -Unique
}

foreach ($model in $Models) {
    Write-Host "`n==> ollama pull $model"
    ollama pull $model
    if ($LASTEXITCODE -ne 0) { throw "Failed to pull $model" }
}

# --- 4. Warm up the text model and check it sits fully on the GPU ---
if ($SkipGpuCheck) { exit 0 }

Write-Host "`n==> Warming up $textModel"
ollama run $textModel "Responde solo: hola" --hidethinking | Out-Host
$ps = ollama ps | Out-String
Write-Host $ps

$row = ($ps -split "`n") | Where-Object { $_ -match [regex]::Escape($textModel) } | Select-Object -First 1
if (-not $row) {
    Write-Warning "$textModel is not loaded; could not check the GPU."
    exit 1
}
if ($row -match '100% GPU') {
    Write-Host "OK: $textModel runs 100% on the GPU." -ForegroundColor Green
} else {
    Write-Warning "$textModel is not fully on the GPU. Lower OLLAMA_CONTEXT_LENGTH or close other GPU apps."
    exit 1
}
