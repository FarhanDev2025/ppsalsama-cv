$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force reports | Out-Null
$report = [ordered]@{ at = (Get-Date -Format o); computer = $null; cpu = $null; os = $null; gpu = $null; camera = $null; errors = @() }
$queries = @{computer="Win32_ComputerSystem";cpu="Win32_Processor";os="Win32_OperatingSystem";gpu="Win32_VideoController"}
foreach ($key in $queries.Keys) {
 try {
  $items = Get-CimInstance $queries[$key] -ErrorAction Stop
  $report[$key] = switch ($key) {
   computer { $items | Select-Object Manufacturer,Model,TotalPhysicalMemory }
   cpu { $items | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors }
   os { $items | Select-Object Caption,Version,OSArchitecture }
   gpu { $items | Select-Object Name }
  }
 } catch { $report.errors += "$key : $($_.Exception.Message)" }
}
try { $report.camera = Get-CimInstance Win32_PnPEntity -ErrorAction Stop | Where-Object { $_.PNPClass -in @("Camera","Image") } | Select-Object Name,Status } catch { $report.errors += $_.Exception.Message }
$report | ConvertTo-Json -Depth 5 | Set-Content -Encoding utf8 "reports\hardware-audit.json"
Write-Output "Audit disimpan di reports\hardware-audit.json"

