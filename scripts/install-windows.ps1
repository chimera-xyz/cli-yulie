Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

param(
    [string]$BuildDir = ".\build",
    [string]$Configuration = "Release",
    [string]$InstallDir = "$env:LOCALAPPDATA\YulieCLI",
    [switch]$SkipBuild,
    [switch]$SkipPathUpdate
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$BuildDir = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot $BuildDir))
$InstallDir = [System.IO.Path]::GetFullPath($InstallDir)
$BinDir = Join-Path $InstallDir "bin"
$ModelsDir = Join-Path $InstallDir "models"
$ConfigPath = Join-Path $InstallDir "config.json"

function Find-YulieBinary {
    param(
        [string]$Root,
        [string]$Config
    )

    $candidates = @(
        (Join-Path $Root "bin\yulie.exe"),
        (Join-Path $Root "bin\$Config\yulie.exe"),
        (Join-Path $Root "$Config\yulie.exe")
    )

    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }

    throw "yulie.exe tidak ditemukan di folder build."
}

Write-Host "Repo root  : $RepoRoot"
Write-Host "Build dir  : $BuildDir"
Write-Host "Install dir: $InstallDir"

if (-not $SkipBuild) {
    cmake -S $RepoRoot -B $BuildDir `
        -DLLAMA_BUILD_SERVER=ON `
        -DLLAMA_BUILD_TESTS=OFF `
        -DLLAMA_BUILD_EXAMPLES=OFF

    cmake --build $BuildDir --config $Configuration --target yulie
}

$BinaryPath = Find-YulieBinary -Root $BuildDir -Config $Configuration

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
Copy-Item -Force $BinaryPath (Join-Path $BinDir "yulie.exe")

if (-not (Test-Path $ConfigPath)) {
    @"
{
  "version": 1,
  "active_model": "",
  "system_prompt": "Anda adalah Yulie AI, asisten internal Yulie Sekuritas Indonesia. Jawab ringkas, profesional, akurat, dan utamakan Bahasa Indonesia kecuali pengguna meminta bahasa lain.",
  "scan_paths": [
    "$($ModelsDir.Replace('\', '\\'))"
  ],
  "models": []
}
"@ | Set-Content -Encoding UTF8 $ConfigPath
}

if (-not $SkipPathUpdate) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $segments = @()
    if ($userPath) {
        $segments = $userPath.Split(';', [System.StringSplitOptions]::RemoveEmptyEntries)
    }

    $alreadyExists = $false
    foreach ($segment in $segments) {
        if ($segment.TrimEnd('\') -ieq $BinDir.TrimEnd('\')) {
            $alreadyExists = $true
            break
        }
    }

    if (-not $alreadyExists) {
        $newPath = if ([string]::IsNullOrWhiteSpace($userPath)) { $BinDir } else { "$userPath;$BinDir" }
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Host "PATH user diupdate dengan: $BinDir"
    }
}

Write-Host ""
Write-Host "Install selesai."
Write-Host "Binary : $(Join-Path $BinDir 'yulie.exe')"
Write-Host "Models : $ModelsDir"
Write-Host "Config : $ConfigPath"
Write-Host ""
Write-Host "Langkah berikutnya:"
Write-Host "1. Taruh file GGUF di $ModelsDir"
Write-Host "2. Buka terminal baru"
Write-Host "3. Jalankan: yulie"
Write-Host ""
Write-Host "Kalau model ada di lokasi lain, sekali saja jalankan:"
Write-Host "yulie -m C:\path\ke\model.gguf"
