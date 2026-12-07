param(
    [string]$Mode = ""
)

$ErrorActionPreference = "SilentlyContinue"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
cmd /c "" | Out-Null
$Host.UI.RawUI.WindowTitle = "Qwen4-35B-A3B | 1M MFlashKV + Looped-Qwen4 v2.2"

$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Dir

$Exe     = Join-Path $Dir "rustingstrata-mflashkv.exe"
$Model   = "weights\Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS-00001-of-00002.gguf"
$Adapter = "adapters\Looped-Qwen4-35B-A3B\ckpt_best.safetensors"
$env:STRATA_NVRTC = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64\nvrtc64_130_0.dll"

$Addr      = "127.0.0.1:18241"
$WebUrl    = "http://$Addr/"
$BaseUrl   = "http://$Addr/v1"
$AnthUrl   = "http://$Addr/v1/messages"
$ApiKey    = "sk-local"
$ModelName = "Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS"

$E  = [char]27
$C0 = "$E[0m"
$CB = "$E[1m"
$CC = "$E[96m"
$CG = "$E[92m"
$CY = "$E[93m"
$CM = "$E[95m"
$CD = "$E[90m"
$CW = "$E[97m"
$CR = "$E[91m"

function Test-ServerOnline {
    try {
        $r = Invoke-RestMethod -Uri "$BaseUrl/models" -TimeoutSec 2 -ErrorAction Stop
        if ($r.data -and $r.data.Count -gt 0) {
            return $r.data[0]
        }
    } catch {}
    return $null
}

function Stop-QwenServer {
    Get-Process -Name "rustingstrata*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 400
}

function Draw-Card([string]$ActiveMode, $LiveModel, [string]$Toast = "") {
    Clear-Host
    $status = if ($LiveModel) {
        $ctxLive = if ($LiveModel.meta.n_ctx) { "{0:N0}" -f [int64]$LiveModel.meta.n_ctx } else { "1 048 576" }
        "${CG}${CB}● ОНЛАЙН${C0} ${CD}(контекст: $ctxLive токенов)${C0}"
    } else {
        "${CY}${CB}○ ОСТАНОВЛЕН${C0}"
    }

    Write-Host ""
    Write-Host "${CC}╔══════════════════════════════════════════════════════════════════════════════╗${C0}"
    Write-Host "${CC}║${C0}  ${CB}${CW}Qwen4-35B-A3B Heretic Uncensored${C0}  ${CM}● 1M MFlashKV SSD${C0}  ${CY}● Looped v2.2 (72L)${C0}  ${CC}║${C0}"
    Write-Host "${CC}╠══════════════════════════════════════════════════════════════════════════════╣${C0}"
    Write-Host ("${CC}║${C0}  Статус       : $status")
    Write-Host ("${CC}║${C0}  ${CB}${CW}Web Chat${C0}     : ${CG}$WebUrl${C0}")
    Write-Host ("${CC}║${C0}  ${CB}${CW}Base URL${C0}     : ${CC}$BaseUrl${C0}  ${CD}(OpenAI-совместимый API)${C0}")
    Write-Host ("${CC}║${C0}  ${CB}${CW}Anthropic${C0}    : ${CC}$AnthUrl${C0}")
    Write-Host ("${CC}║${C0}  ${CB}${CW}API Key${C0}      : ${CY}$ApiKey${C0}  ${CD}(любой непустой ключ, локально без проверки)${C0}")
    Write-Host ("${CC}║${C0}  ${CB}${CW}Model Name${C0}   : ${CM}$ModelName${C0}")
    if ($ActiveMode) {
        Write-Host ("${CC}║${C0}  ${CB}${CW}Режим${C0}        : ${CG}$ActiveMode${C0}")
    }
    Write-Host "${CC}╠══════════════════════════════════════════════════════════════════════════════╣${C0}"
    Write-Host "${CC}║${C0}  ${CD}Фишка API: передавай ${CW}`"loop_passes`": 1 | 2 | 3${CD} в JSON для 40 / 56 / 72 слоёв${C0}  ${CC}║${C0}"
    Write-Host "${CC}╚══════════════════════════════════════════════════════════════════════════════╝${C0}"
    if ($Toast) {
        Write-Host "  ${CG}✓ $Toast${C0}"
    }
    Write-Host ""
}

function Launch-Server([string]$Selected) {
    if (-not (Test-Path (Join-Path $Dir $Model))) {
        Write-Host "${CR}Файл модели не найден: $Model${C0}"
        Read-Host "Нажми Enter"
        exit 1
    }

    Stop-QwenServer

    $common = @(
        "serve",
        "--model", $Model,
        "--gpu",
        "--mflashkv",
        "--ctx", "1048576",
        "--kv", "q4",
        "--threads", "6",
        "--chunk", "512",
        "--mtp", "2",
        "--fast-cpu",
        "--vram-margin", "640",
        "--cache-ram", "0",
        "--reasoning-effort", "xhigh",
        "--max-tokens", "24576",
        "--temp", "1",
        "--top-p", "0.95",
        "--top-k", "20",
        "--min-p", "0",
        "--addr", $Addr,
        "--pretty",
        "--graph"
    )

    switch ($Selected) {
        "1" {
            $label = "1M MFlashKV + Looped T=3 (72 слоя, глубокий think xhigh)"
            $argsList = $common + @("--loop-adapter", $Adapter, "--loop-passes", "3")
        }
        "2" {
            $label = "1M MFlashKV Турбо T=1 (40 слоёв, ~38-43 ток/с, без WDDM-свопа)"
            $argsList = $common
        }
        "3" {
            $label = "1M MFlashKV + Looped T=3 + LoopCD (omega=0.15, макс. точность планирования)"
            $argsList = $common + @("--loop-adapter", $Adapter, "--loop-passes", "3", "--loop-cd-omega", "0.15")
        }
        default {
            $label = "1M MFlashKV + Looped T=3 (72 слоя, глубокий think xhigh)"
            $argsList = $common + @("--loop-adapter", $Adapter, "--loop-passes", "3")
        }
    }

    Draw-Card -ActiveMode $label -LiveModel $null -Toast "Запускаю сервер (Ctrl+C чтобы остановить)..."
    & $Exe @argsList
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "${CR}Сервер завершился с кодом $LASTEXITCODE${C0}"
        Read-Host "Нажми Enter чтобы вернуться в меню"
    }
}

if ($Mode -in @("1", "2", "3")) {
    Launch-Server $Mode
    exit 0
}

$toast = ""
while ($true) {
    $live = Test-ServerOnline
    Draw-Card -ActiveMode "" -LiveModel $live -Toast $toast
    $toast = ""

    Write-Host "  ${CB}${CW}Выбери действие (нажми клавишу):${C0}"
    Write-Host ""
    Write-Host "    ${CG}${CB}[1]${C0}  Запустить ${CB}1M + Looped T=3${C0} ${CD}(72 слоя, ~25-29 ток/с, глубокий think, loop_passes 1/2/3 на лету)${C0}"
    Write-Host "    ${CC}${CB}[2]${C0}  Запустить ${CB}1M Турбо T=1${C0}    ${CD}(40 слоёв, ~38-43 ток/с, 2 100+ экспертов в VRAM)${C0}"
    Write-Host "    ${CM}${CB}[3]${C0}  Запустить ${CB}1M + Looped + CD${C0} ${CD}(72 слоя, omega=0.15 для агентов и планирования)${C0}"
    Write-Host ""
    Write-Host "    ${CY}[O]${C0}  Открыть веб-чат в браузере  ${CD}($WebUrl)${C0}"
    Write-Host "    ${CY}[U]${C0}  Скопировать Base URL        ${CD}($BaseUrl)${C0}"
    Write-Host "    ${CY}[M]${C0}  Скопировать имя модели      ${CD}($ModelName)${C0}"
    Write-Host "    ${CY}[K]${C0}  Скопировать всё блоком      ${CD}(Base URL + API Key + Model Name)${C0}"
    Write-Host "    ${CR}[S]${C0}  Остановить сервер           ${CD}│${C0}  ${CD}[Q] Выход${C0}"
    Write-Host ""
    Write-Host -NoNewline "  ${CC}▶${C0} "

    $key = [Console]::ReadKey($true)
    $ch = $key.KeyChar.ToString().ToUpperInvariant()

    switch ($ch) {
        "1" { Launch-Server "1" }
        "2" { Launch-Server "2" }
        "3" { Launch-Server "3" }
        "O" {
            Start-Process $WebUrl
            $toast = "Открыл в браузере: $WebUrl"
        }
        "U" {
            Set-Clipboard -Value $BaseUrl
            $toast = "Base URL скопирован: $BaseUrl"
        }
        "M" {
            Set-Clipboard -Value $ModelName
            $toast = "Model Name скопирован: $ModelName"
        }
        "K" {
            $block = "Base URL: $BaseUrl`r`nAPI Key: $ApiKey`r`nModel: $ModelName"
            Set-Clipboard -Value $block
            $toast = "Скопировал в буфер: Base URL + API Key + Model Name"
        }
        "S" {
            Stop-QwenServer
            $toast = "Сервер остановлен."
        }
        "Q" { exit 0 }
        default {
            if ($key.Key -eq [ConsoleKey]::Enter) { Launch-Server "1" }
            elseif ($key.Key -eq [ConsoleKey]::Escape) { exit 0 }
        }
    }
}
