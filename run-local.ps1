$ErrorActionPreference = 'Stop'

$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Python virtual environment not found: $pythonExe. Create .venv and install requirements first."
}

$quotedPython = "'" + $pythonExe.Replace("'", "''") + "'"
$processes = @(
    @{ Title = 'Clinic AI API'; Module = 'app.run' },
    @{ Title = 'Clinic AI Document Worker'; Module = 'app.worker' }
)

foreach ($item in $processes) {
    $command = "`$Host.UI.RawUI.WindowTitle = '$($item.Title)'; & $quotedPython -m $($item.Module)"
    Start-Process -FilePath 'powershell.exe' `
        -ArgumentList @('-NoExit', '-Command', $command) `
        -WorkingDirectory $PSScriptRoot
}

Write-Host 'Clinic AI API and document worker started in separate PowerShell windows.'
