param(
    [string]$ProjectRoot = 'D:\Algal Bloom',
    [string]$EnvironmentRoot = "$env:USERPROFILE\anaconda3\envs\physiodecomp",
    [switch]$FiguresOnly
)
$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $EnvironmentRoot 'python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Python environment missing: $EnvironmentRoot" }
# Process-local DLL paths; no persistent system changes.
$env:PATH = "$EnvironmentRoot;$EnvironmentRoot\Library\bin;$EnvironmentRoot\Scripts;$env:PATH"
$scriptRoot = Join-Path $ProjectRoot 'd3motr1x\scripts'
$resultRoot = Join-Path $ProjectRoot 'd3motr1x\results'
$logRoot = Join-Path $ProjectRoot 'd3motr1x\logs'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$runLog = Join-Path $logRoot ("SharedZ_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
Start-Transcript -Path $runLog | Out-Null
try {
if (-not $FiguresOnly) {
    & $pythonPath -u (Join-Path $scriptRoot '14_shared_z_pipeline.py') --repo $ProjectRoot --output $resultRoot --checkpoints
    if ($LASTEXITCODE -ne 0) { throw 'Shared-Z training failed' }
    & $pythonPath -u (Join-Path $scriptRoot '15_verify_shared_z.py') --repo $ProjectRoot --output $resultRoot
    if ($LASTEXITCODE -ne 0) { throw 'Prediction verification failed' }
}
& $pythonPath -u (Join-Path $scriptRoot '13_checkin_visuals.py') --repo-root $ProjectRoot --output $resultRoot
if ($LASTEXITCODE -ne 0) { throw 'Figure rendering failed' }

} finally {
    Stop-Transcript | Out-Null
}
