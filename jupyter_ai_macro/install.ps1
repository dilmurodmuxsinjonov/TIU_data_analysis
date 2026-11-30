<#
.SYNOPSIS
    Jupyter AI Macro — Windows uchun bitta buyruqli o'rnatuvchi (Ollama + Model + Fon agenti).
.EXAMPLE
    .\jupyter_ai_macro\install.ps1
.EXAMPLE
    .\jupyter_ai_macro\install.ps1 -Model "qwen2.5:3b" -Hotkey "ctrl+alt+a" -ReadyKey "A"
#>
param(
    [string]$Model = "auto",
    [string]$Hotkey = "ctrl+alt+a",
    [string]$ReadyKey = "A",
    [switch]$ForceConfig,
    [switch]$NoStart
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$Message) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Resolve-Python {
    foreach ($candidate in @("python", "py")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            if ($candidate -eq "py") {
                return @("py", "-3")
            }
            return @($cmd.Source)
        }
    }
    throw "Python 3 topilmadi. Avval Python 3.10+ o'rnating."
}

function Invoke-Python([string[]]$PythonCmd, [string[]]$Arguments, [switch]$AllowNonZero) {
    if ($PythonCmd.Length -gt 1) {
        $prefix = $PythonCmd[1..($PythonCmd.Length - 1)]
        & $PythonCmd[0] @prefix @Arguments
    } else {
        & $PythonCmd[0] @Arguments
    }
    if (-not $AllowNonZero -and $LASTEXITCODE -ne 0) {
        throw "Python buyrug'i xato bilan tugadi (exit=$LASTEXITCODE): $($Arguments -join ' ')"
    }
}

function Resolve-OllamaExe {
    $cmd = Get-Command "ollama" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $knownPaths = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"),
        (Join-Path $env:ProgramFiles "Ollama\ollama.exe")
    )
    foreach ($p in $knownPaths) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

function Test-OllamaReady {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Ensure-RepoRoot {
    if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "agent.py"))) {
        return (Split-Path -Parent $PSScriptRoot)
    }
    $targetDir = Join-Path $HOME ".jupyter_ai_macro\repo"
    if (-not (Test-Path (Join-Path $targetDir "jupyter_ai_macro\agent.py"))) {
        Write-Step "Repozitoriy yuklab olinmoqda: $targetDir"
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            throw "Masofaviy o'rnatish uchun git kerak. Yoki repozitoriyni qo'lda klonlang."
        }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $targetDir) | Out-Null
        git clone --depth 1 https://github.com/dilmurodmuxsinjonov/TIU_data_analysis.git $targetDir
        if ($LASTEXITCODE -ne 0) {
            throw "Repozitoriyni klonlab bo'lmadi."
        }
    }
    return $targetDir
}

Write-Step "1/6: Muhit va Python tekshirilmoqda"
$pythonCmd = Resolve-Python
$repoRoot = Ensure-RepoRoot
$pkgDir = Join-Path $repoRoot "jupyter_ai_macro"
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$repoRoot;$($env:PYTHONPATH)" } else { $repoRoot }
Write-Host "Repo   : $repoRoot"
Write-Host "Python : $($pythonCmd -join ' ')"

Write-Step "2/6: Python kutubxonalari o'rnatilmoqda"
Invoke-Python -PythonCmd $pythonCmd -Arguments @("-m", "pip", "install", "--quiet", "-r", (Join-Path $pkgDir "requirements.txt"))

Write-Step "3/6: Ollama tekshirilmoqda / o'rnatilmoqda"
$ollamaExe = Resolve-OllamaExe
if (-not $ollamaExe) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "Ollama winget orqali o'rnatilmoqda..."
        winget install -e --id Ollama.Ollama --silent --accept-package-agreements --accept-source-agreements | Out-Null
    } else {
        Write-Host "OllamaSetup.exe yuklab olinmoqda..."
        $setupExe = Join-Path $env:TEMP "OllamaSetup.exe"
        Invoke-WebRequest -Uri "https://ollama.com/download/OllamaSetup.exe" -OutFile $setupExe
        Start-Process -FilePath $setupExe -ArgumentList "/VERYSILENT" -Wait
        Remove-Item $setupExe -ErrorAction SilentlyContinue
    }
    $ollamaExe = Resolve-OllamaExe
    if (-not $ollamaExe) {
        throw "Ollama o'rnatildi, lekin ollama.exe topilmadi. Terminalni qayta ochib urinib ko'ring."
    }
}
Write-Host "Ollama : $ollamaExe"

if (-not (Test-OllamaReady)) {
    Write-Host "Ollama serveri fon rejimda ishga tushirilmoqda..."
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if (Test-OllamaReady) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        throw "Ollama serveri 30 soniya ichida 127.0.0.1:11434 portida ko'tarilmadi."
    }
}
Write-Host "Ollama serveri tayyor (http://127.0.0.1:11434)."

Write-Step "4/6: Uskuna profili va lokal model yuklab olinmoqda"
$selectedModel = $Model
if ($selectedModel -eq "auto") {
    $selectedModel = (Invoke-Python -PythonCmd $pythonCmd -Arguments @("-c", "from jupyter_ai_macro.hardware import detect_hardware; print(detect_hardware().recommended_model)") | Out-String).Trim()
}
Write-Host "Tanlangan model: $selectedModel"
& $ollamaExe pull $selectedModel
if ($LASTEXITCODE -ne 0) {
    throw "Ollama modelini yuklab bo'lmadi: $selectedModel"
}

Write-Step "5/6: Konfiguratsiya yaratilmoqda (~/.jupyter_ai_macro/config.json)"
$initArgs = @("-m", "jupyter_ai_macro", "init-config", "--model", $selectedModel, "--hotkey", $Hotkey, "--ready-key", $ReadyKey)
if ($ForceConfig) { $initArgs += "--force" }
Invoke-Python -PythonCmd $pythonCmd -Arguments $initArgs

if (-not $NoStart) {
    Write-Step "6/6: Fon agenti ishga tushirilmoqda va tekshirilmoqda"
    Invoke-Python -PythonCmd $pythonCmd -Arguments @("-m", "jupyter_ai_macro", "restart")
    Invoke-Python -PythonCmd $pythonCmd -Arguments @("-m", "jupyter_ai_macro", "doctor") -AllowNonZero
} else {
    Write-Step "6/6: -NoStart berilgan — fon agenti ishga tushirilmadi"
}

Write-Host "`nO'rnatish yakunlandi!" -ForegroundColor Green
Write-Host "Foydalanish:"
Write-Host "  1. Jupyter yacheykasida o'zbekcha savolni belgilang."
Write-Host "  2. [$Hotkey] bosing -> javob tayyor bo'lgach '$ReadyKey' chiqadi."
Write-Host "  3. Kerakli joyda [Ctrl+V] bosib javobni qo'ying."
Write-Host "`nBoshqaruv buyruqlari:"
Write-Host "  python -m jupyter_ai_macro status | stop | restart | logs | doctor"
