# 使用 Visual Studio 2022 的 MSVC 编译 C int8 推理程序
$ErrorActionPreference = "Stop"

$vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    $vswhere = Join-Path $env:ProgramFiles "Microsoft Visual Studio\Installer\vswhere.exe"
}
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ toolchain not found" }

Import-Module (Join-Path $vs "Common7\Tools\Microsoft.VisualStudio.DevShell.dll")
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments "-arch=x64" | Out-Null

Push-Location $PSScriptRoot
if (-not (Test-Path build)) { New-Item -ItemType Directory build | Out-Null }

$sources = @(
    "src\audio_main.c",
    "src\api\audio_api.c",
    "src\common\audio_common.c",
    "src\common\audio_error.c",
    "src\common\audio_mem.c",
    "src\common\audio_wav_io.c",
    "src\fft\audio_fft_core.c",
    "src\fft\audio_fft_stft.c",
    "src\ainr\audio_ainr_nn.c",
    "src\ainr\audio_ainr_model.c",
    "src\agc\audio_agc.c"
)
cl /nologo /O2 /openmp /utf-8 /W3 /Isrc /Isrc\api /Isrc\common /Isrc\fft /Isrc\ainr /Isrc\agc /Fobuild\ $sources /Febuild\audio_denoise.exe
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { throw "compile failed" }
Write-Host "built c\build\audio_denoise.exe"
