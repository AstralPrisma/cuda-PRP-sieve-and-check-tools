[CmdletBinding()]
param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot "..\build"),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Architectures = @("sm_86", "sm_89", "sm_100", "sm_120")
)

$ErrorActionPreference = "Stop"
$toolDirectory = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$outputPath = [IO.Path]::GetFullPath($OutputDirectory)
$nvcc = if ($env:NVCC) { $env:NVCC } else { "nvcc.exe" }

New-Item -ItemType Directory -Path $outputPath -Force | Out-Null
Push-Location $toolDirectory
try {
    foreach ($arch in $Architectures) {
        if ($arch -notmatch '^sm_\d+$') { throw "Invalid architecture: $arch" }
        & $nvcc -O3 -std=c++17 --threads 1 "-arch=$arch" --default-stream per-thread --cudart=static `
            -Xcompiler=/utf-8 -Xcompiler=/Zc:preprocessor -Xcompiler=/wd4038 `
            -o (Join-Path $outputPath "CSSV_$arch.exe") "src\CSSV.cu"
        if ($LASTEXITCODE -ne 0) { throw "nvcc failed for $arch" }
    }
}
finally {
    Pop-Location
}
