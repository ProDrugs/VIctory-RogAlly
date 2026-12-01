# Free-Memory.ps1 (started by Free-Memory.cmd, 12-01): closes background apps the game does not need, so it has more
# memory. Run it before you play (or while you play: it never touches the game).
#
# Never touched: the game (victory.exe, victory-zen5.exe), Claude, Windows' own parts (taskbar, Start, search,
# keyboard, Defender), the Ally's own software (ASUS: the overlay, controller, lights; AMD's drivers), the Xbox parts,
# audio.
# Closed: Edge's background processes (only while no Edge window is open: no tabs are lost), Widgets and its news
# feed, OneDrive (it stops syncing until it starts again at your next sign-in), Mixed Reality pairing, cross-device
# resume, App Actions. Steam (and Lossless Scaling with it): only if you answer Yes.
# Closed apps that come back by themselves later (at the next sign-in, or when you open them) are fine: run it again.
# -Quiet: no questions (Steam is left alone) and no message at the end, a line of text instead.
param([switch]$Quiet)
Add-Type -AssemblyName System.Windows.Forms
function Get-FreeGB { (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB }
$before = Get-FreeGB
$closed = New-Object System.Collections.Generic.List[string]

function Close-Apps([string[]]$names) {
    foreach ($n in $names) {
        $found = @(Get-Process $n -ErrorAction SilentlyContinue)
        $ok = 0
        foreach ($p in $found) { try { Stop-Process -Id $p.Id -Force -ErrorAction Stop; $ok++ } catch { } }
        if ($ok -and -not $closed.Contains($n)) { $closed.Add($n) }
    }
}

# Edge: its background processes only, never open windows.
$edge = @(Get-Process msedge -ErrorAction SilentlyContinue)
if ($edge -and -not ($edge | Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero })) { Close-Apps 'msedge' }

# OneDrive its own way first, then whatever is left of it.
$oneDrive = Join-Path $env:LOCALAPPDATA 'Microsoft\OneDrive\OneDrive.exe'
if ((Get-Process OneDrive -ErrorAction SilentlyContinue) -and (Test-Path -LiteralPath $oneDrive)) {
    & $oneDrive /shutdown
    Start-Sleep -Seconds 3
    $closed.Add('OneDrive')
}
Close-Apps 'OneDrive', 'OneDrive.Sync.Service', 'FileCoAuth', 'WidgetBoard', 'WidgetService', 'MicrosoftStartFeedProvider',
    'MixedRealityPairingHelper', 'CrossDeviceResume', 'AppActions'

# Steam, only if you say so (it runs Lossless Scaling too).
$steam = @(Get-Process steam -ErrorAction SilentlyContinue)
if ($steam -and -not $Quiet) {
    $answer = [System.Windows.Forms.MessageBox]::Show(
        'Steam is running. Close it too? (Lossless Scaling closes with it. You can start Steam again any time.)',
        'Free memory', 'YesNo')
    if ($answer -eq 'Yes') {
        foreach ($ls in @(Get-Process LosslessScaling -ErrorAction SilentlyContinue)) { [void]$ls.CloseMainWindow() }
        if ($steam[0].Path) { Start-Process -FilePath $steam[0].Path -ArgumentList '-shutdown' }
        $until = (Get-Date).AddSeconds(20)
        while ((Get-Date) -lt $until -and (Get-Process steam -ErrorAction SilentlyContinue)) { Start-Sleep -Milliseconds 500 }
        Close-Apps 'steamwebhelper', 'LosslessScaling'
        $closed.Add('Steam')
    }
}

Start-Sleep -Seconds 3
$after = Get-FreeGB
$claude = (Get-Process claude -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum / 1GB
$lines = @()
$lines += if ($closed.Count) { 'Closed: ' + ($closed -join ', ') + '.' } else { 'Nothing to close: those apps were not running.' }
$lines += 'Free memory: {0:N1} GB before, {1:N1} GB now.' -f $before, $after
if ($claude -gt 0.1) { $lines += 'Claude is still open ({0:N1} GB): close it yourself when you are done with it.' -f $claude }
foreach ($n in @('Taskmgr', 'SystemSettings')) {
    if (Get-Process $n -ErrorAction SilentlyContinue) { $lines += "$(if ($n -eq 'Taskmgr') { 'Task Manager' } else { 'Settings' }) is open: close it with its X if you do not need it." }
}
if ($Quiet) { $lines -join ' ' } else { [void][System.Windows.Forms.MessageBox]::Show(($lines -join "`n"), 'Free memory') }
