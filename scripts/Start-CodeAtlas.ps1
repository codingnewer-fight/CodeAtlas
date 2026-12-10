param(
    [switch]$Stop,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$local = Join-Path $project '.codeatlas'
New-Item -ItemType Directory -Force -Path $local | Out-Null
$configPath = Join-Path $local 'local-launch.json'
$runtimePath = Join-Path $local 'local-runtime.json'

function Read-JsonFile($path) {
    if (Test-Path -LiteralPath $path) {
        Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
    }
}

function Get-LocalJson($url) {
    try {
        Invoke-RestMethod -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    } catch {
        $null
    }
}

function Get-OwnedProcess($record) {
    if ($null -eq $record) { return }
    $process = Get-Process -Id ([int]$record.id) -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $record.started) {
        $process
    }
}

function Get-ProcessRecord($process) {
    @{
        id = $process.Id
        started = $process.StartTime.ToUniversalTime().Ticks.ToString()
    }
}

function Stop-OwnedProcess($record) {
    $process = Get-OwnedProcess $record
    if ($process) {
        & taskkill.exe /PID $process.Id /T /F | Out-Null
        if ($LASTEXITCODE -ne 0 -and (Get-OwnedProcess $record)) {
            throw "Could not stop process $($process.Id)."
        }
    }
}

function Save-Run {
    $run | ConvertTo-Json | Set-Content -LiteralPath $runtimePath -Encoding UTF8
}

function Start-LocalProcess($executable, $arguments, $name) {
    $options = @{
        FilePath = $executable
        ArgumentList = $arguments
        WorkingDirectory = $project
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = Join-Path $local "local-$name.log"
        RedirectStandardError = Join-Path $local "local-$name-error.log"
    }
    Start-Process @options
}

function Wait-LocalJson($url, $process, $name) {
    $deadline = [DateTime]::UtcNow.AddSeconds(25)
    while ([DateTime]::UtcNow -lt $deadline) {
        if ($process.HasExited) { break }
        $payload = Get-LocalJson $url
        if ($null -ne $payload) { return $payload }
        Start-Sleep -Milliseconds 350
    }
    throw "Service did not start at $url. See $(Join-Path $local "local-$name-error.log")."
}

function Resolve-ProjectPath($path) {
    if ([IO.Path]::IsPathRooted($path)) { return $path }
    Join-Path $project $path
}

$lockPath = Join-Path $local 'local-launch.lock'
$lock = [IO.File]::Open($lockPath, 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $config = Read-JsonFile $configPath
    $previous = Read-JsonFile $runtimePath
    $run = @{ web = $previous.web; ollama = $previous.ollama }

    if ($Stop) {
        Stop-OwnedProcess $run.web
        Stop-OwnedProcess $run.ollama
        $run = @{ web = $null; ollama = $null }
        Save-Run
        Write-Host 'CodeAtlas stopped.'
        return
    }

    $webPort = 8000
    $ollamaPort = 11434
    if ($config.webPort) { $webPort = [int]$config.webPort }
    if ($config.ollamaPort) { $ollamaPort = [int]$config.ollamaPort }
    foreach ($port in @($webPort, $ollamaPort)) {
        if ($port -lt 1 -or $port -gt 65535) { throw "Invalid local port: $port" }
    }
    if ($webPort -eq $ollamaPort) { throw 'CodeAtlas and Ollama require different ports.' }

    $webUrl = "http://127.0.0.1:$webPort"
    $ollamaUrl = "http://127.0.0.1:$ollamaPort"
    $runningWeb = Get-LocalJson "$webUrl/health"
    if ($runningWeb -and -not (Get-OwnedProcess $run.web)) {
        throw "Port $webPort is already serving another process. Stop it or set webPort in $configPath."
    }

    $startedWeb = $null
    $startedOllama = $null
    try {
        $models = Get-LocalJson "$ollamaUrl/api/tags"
        if ($null -eq $models) {
            $ollama = (Get-Command ollama.exe -ErrorAction SilentlyContinue).Source
            if ($config.ollama) { $ollama = Resolve-ProjectPath $config.ollama }
            if (-not $ollama) { throw 'Ollama is not installed or is missing from PATH.' }
            if ($config.models) { $env:OLLAMA_MODELS = Resolve-ProjectPath $config.models }
            $env:OLLAMA_HOST = "127.0.0.1:$ollamaPort"
            $env:OLLAMA_KEEP_ALIVE = '1m'
            $env:OLLAMA_FLASH_ATTENTION = '1'
            $env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
            $process = Start-LocalProcess $ollama @('serve') 'ollama'
            $startedOllama = Get-ProcessRecord $process
            $run.ollama = $startedOllama
            Save-Run
            $models = Wait-LocalJson "$ollamaUrl/api/tags" $process 'ollama'
        }
        $names = @($models.models | ForEach-Object { $_.name })
        if ($names -notcontains 'bge-m3:latest' -and $names -notcontains 'bge-m3') {
            throw 'BGE-M3 is missing. Run ollama pull bge-m3 once before launching CodeAtlas.'
        }
        if ($names -notcontains 'qwen2.5:7b-instruct') {
            Write-Warning 'Qwen 7B is missing. Source search is available.'
        }

        if (-not $runningWeb) {
            $python = Join-Path $project '.venv\Scripts\python.exe'
            if ($config.python) { $python = Resolve-ProjectPath $config.python }
            if (-not (Test-Path -LiteralPath $python)) {
                throw "CodeAtlas Python environment was not found. Set python in $configPath or install the project in .venv."
            }
            $state = Join-Path $local 'local-workspace'
            if ($config.state) { $state = Resolve-ProjectPath $config.state }

            $env:PYTHONPATH = Join-Path $project 'src'
            $env:CODEATLAS_STATE_DIR = $state
            $env:CODEATLAS_VECTOR_BACKEND = 'usearch'
            $env:CODEATLAS_EMBEDDING_PROVIDER = 'ollama'
            $env:CODEATLAS_EMBEDDING_MODEL = 'bge-m3'
            $env:CODEATLAS_EMBEDDING_BASE_URL = $ollamaUrl
            $env:CODEATLAS_CHAT_PROVIDER = 'ollama'
            $env:CODEATLAS_CHAT_MODEL = 'qwen2.5:7b-instruct'
            $env:CODEATLAS_CHAT_BASE_URL = "$ollamaUrl/v1"
            $env:CODEATLAS_CHAT_COMPLETIONS_URL = ''
            $env:CODEATLAS_CHAT_API_KEY = 'ollama'
            $env:CODEATLAS_ADAPTIVE_RETRIEVAL_ENABLED = 'false'
            $env:CODEATLAS_QUERY_REWRITE_ENABLED = 'false'
            $env:CODEATLAS_RETRIEVAL_GRAPH_ENABLED = 'false'
            $env:CODEATLAS_EXACT_NAVIGATION_ENABLED = 'true'
            $env:CODEATLAS_CALL_SOURCE_RERANK_ENABLED = 'true'
            $env:CODEATLAS_SCOPED_CALLS_ENABLED = 'true'
            $env:CODEATLAS_FOCUSED_EVIDENCE_ENABLED = 'true'
            $env:CODEATLAS_LEXICAL_MODULE_ANCHOR_ENABLED = 'true'

            $arguments = @('-B', '-m', 'codeatlas.cli', 'serve', '--host', '127.0.0.1', '--port', "$webPort")
            $process = Start-LocalProcess $python $arguments 'web'
            $startedWeb = Get-ProcessRecord $process
            $run.web = $startedWeb
            Save-Run
            Wait-LocalJson "$webUrl/health" $process 'web' | Out-Null
        }
    } catch {
        if ($startedWeb) {
            Stop-OwnedProcess $startedWeb
            $run.web = $null
        }
        if ($startedOllama) {
            Stop-OwnedProcess $startedOllama
            $run.ollama = $null
        }
        Save-Run
        throw
    }

    Write-Host "CodeAtlas is ready at $webUrl"
    if (-not $NoBrowser) { Start-Process $webUrl }
} finally {
    $lock.Dispose()
}
