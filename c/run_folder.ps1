# 对目录内所有 16kHz wav 运行 C int8 推理
param(
    [string]$Model = (Join-Path $PSScriptRoot "model\model_int8.bin"),
    [Parameter(Mandatory = $true)][string]$InDir,
    [Parameter(Mandatory = $true)][string]$OutDir
)
$ErrorActionPreference = "Stop"
$exe = Join-Path $PSScriptRoot "build\audio_denoise.exe"
if (-not (Test-Path $exe)) { throw "please run c\build.ps1 first" }
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }
Get-ChildItem $InDir -Filter *.wav | Sort-Object Name | ForEach-Object {
    $out = Join-Path $OutDir $_.Name
    & $exe $Model $_.FullName $out | Select-String "wrote|time"
}
Write-Host "done -> $OutDir"
