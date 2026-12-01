# Lossless Scaling helpers for VIctory (12-01): find it, close and start it, write a "VIctory" profile into its
# Settings.xml, read its hotkey, bring the game's window to the front and press the hotkey.
# Dot-source it: . .\lossless.ps1
# Lossless Scaling keeps its settings in %LOCALAPPDATA%\Lossless Scaling\Settings.xml and writes that file when it
# closes, so the profile is written only while it is closed (Stop-Lossless first, Start-Lossless after).

Add-Type -AssemblyName System.Windows.Forms
if (-not ('VictoryLossless' -as [type])) {
    Add-Type @"
using System; using System.Runtime.InteropServices; using System.Text;
public static class VictoryLossless {
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr l);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern int GetClassName(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
  [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint a, uint b, bool attach);
  [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
  [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
}
"@
}

$script:LosslessSteamId = 993090

function Get-LosslessSettingsPath { Join-Path $env:LOCALAPPDATA 'Lossless Scaling\Settings.xml' }

# LosslessScaling.exe: the running one, else Steam's libraries (the registry's Steam path and libraryfolders.vdf).
function Find-LosslessExe {
    $running = Get-Process LosslessScaling -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($running -and $running.Path) { return $running.Path }
    $steam = $null
    foreach ($key in 'HKCU:\Software\Valve\Steam', 'HKLM:\SOFTWARE\WOW6432Node\Valve\Steam', 'HKLM:\SOFTWARE\Valve\Steam') {
        try {
            $item = Get-ItemProperty $key -ErrorAction Stop
            if ($item.SteamPath) { $steam = $item.SteamPath; break }
            if ($item.InstallPath) { $steam = $item.InstallPath; break }
        } catch { }
    }
    $libraries = @()
    if ($steam) {
        $libraries += $steam
        $vdf = Join-Path $steam 'steamapps\libraryfolders.vdf'
        if (Test-Path $vdf) {
            foreach ($m in [regex]::Matches((Get-Content $vdf -Raw), '"path"\s+"([^"]+)"')) { $libraries += $m.Groups[1].Value.Replace('\\', '\') }
        }
    }
    $libraries += 'C:\Program Files (x86)\Steam'
    foreach ($lib in ($libraries | Select-Object -Unique)) {
        $exe = Join-Path $lib 'steamapps\common\Lossless Scaling\LosslessScaling.exe'
        if (Test-Path -LiteralPath $exe) { return $exe }
    }
    return $null
}

# Closes Lossless Scaling the way its own window's close does (it saves its settings then); after $Seconds, ends it.
function Stop-Lossless([int]$Seconds = 15) {
    $p = Get-Process LosslessScaling -ErrorAction SilentlyContinue
    if (-not $p) { return }
    foreach ($one in $p) { [void]$one.CloseMainWindow() }
    $until = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $until -and (Get-Process LosslessScaling -ErrorAction SilentlyContinue)) { Start-Sleep -Milliseconds 300 }
    $left = Get-Process LosslessScaling -ErrorAction SilentlyContinue
    if ($left) { $left | Stop-Process -Force; Start-Sleep -Seconds 1 }
}

# Starts Lossless Scaling through Steam (as its Play button does), and waits up to $Seconds for its window.
function Start-Lossless([int]$Seconds = 60) {
    if (-not (Get-Process LosslessScaling -ErrorAction SilentlyContinue)) {
        try { Start-Process "steam://rungameid/$script:LosslessSteamId" -ErrorAction Stop }
        catch {
            # No Steam link handler: the exe itself (Steam starts it properly if it has to).
            $exe = Find-LosslessExe
            if ($exe) { try { Start-Process -FilePath $exe -ErrorAction Stop } catch { return $null } } else { return $null }
        }
    }
    $until = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $until) {
        $p = Get-Process LosslessScaling -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($p -and $p.MainWindowHandle -ne [IntPtr]::Zero) { return $p }
        Start-Sleep -Milliseconds 500
    }
    return (Get-Process LosslessScaling -ErrorAction SilentlyContinue | Select-Object -First 1)
}

# The settings this profile uses (VIctory's, 12-01). Each can be changed by name: @{ LSFG3Target = '60' }.
# CaptureApi must be WGC: with DXGI (desktop duplication) Lossless Scaling 3.2.2's graphics memory grew 70-77 MB a
# second while it scaled VIctory's window (fixed and adaptive alike; 4.4 GB after a minute, kept until it closed);
# with WGC it stayed at 63 MB (x331, 12-01).
function Get-VictoryProfileValues {
    [ordered]@{
        AutoScale = 'false'; AutoScaleDelay = '0'
        ScalingType = 'Off'; ResizeBeforeScaling = 'false'; WindowedMode = 'false'
        FrameGeneration = 'LSFG3'; LSFG3Mode1 = 'ADAPTIVE'; LSFG3Multiplier = '2'; LSFG3Target = '60'
        LSFGFlowScale = '100'; LSFGSize = 'BALANCED'
        SyncMode = 'DEFAULT'; MaxFrameLatency = '3'; QueueTarget = '1'; CaptureApi = 'WGC'
        DrawFps = 'true'; HdrSupport = 'false'
    }
}

# Writes the profile named $Title (game filter $Filter) into Settings.xml, made from the Default profile (so every
# field this version of Lossless Scaling knows is there) with $Values over it. -AlsoDefault: the Default profile gets
# the same values (tests only). The file is written in place (opened, not made anew), and only if it reads as XML.
function Set-VictoryProfile {
    param(
        [System.Collections.IDictionary]$Values = (Get-VictoryProfileValues),
        [string]$Title = 'VIctory',
        [string]$Filter = 'victory-zen5.exe;victory.exe',
        [string]$Path = (Get-LosslessSettingsPath),
        [switch]$AlsoDefault
    )
    if (-not (Test-Path -LiteralPath $Path)) { throw "no Lossless Scaling settings at $Path (start it once first)" }
    $xml = New-Object System.Xml.XmlDocument
    $xml.PreserveWhitespace = $false
    $xml.Load($Path)
    $profiles = $xml.SelectSingleNode('/Settings/GameProfiles')
    if (-not $profiles) { throw "no GameProfiles in $Path" }
    $default = $profiles.SelectSingleNode("Profile[Title='Default']")
    if (-not $default) { $default = $profiles.SelectSingleNode('Profile') }
    if (-not $default) { throw "no profile to start from in $Path" }
    foreach ($old in @($profiles.SelectNodes("Profile[Title='$Title']"))) { [void]$profiles.RemoveChild($old) }
    $new = $default.CloneNode($true)
    $new.SelectSingleNode('Title').InnerText = $Title
    $filterNode = $new.SelectSingleNode('Path')
    if (-not $filterNode) {
        $filterNode = $xml.CreateElement('Path')
        [void]$new.InsertAfter($filterNode, $new.SelectSingleNode('Title'))
    }
    $filterNode.InnerText = $Filter
    $targets = @($new)
    if ($AlsoDefault) { $targets += $default }
    foreach ($t in $targets) {
        foreach ($k in $Values.Keys) {
            $node = $t.SelectSingleNode($k)
            if (-not $node) { $node = $xml.CreateElement($k); [void]$t.AppendChild($node) }
            $node.InnerText = [string]$Values[$k]
        }
    }
    [void]$profiles.AppendChild($new)
    $settings = New-Object System.Xml.XmlWriterSettings
    $settings.Indent = $true
    $settings.IndentChars = '  '
    $settings.Encoding = New-Object System.Text.UTF8Encoding($true)
    $memory = New-Object System.IO.MemoryStream
    $writer = [System.Xml.XmlWriter]::Create($memory, $settings)
    $xml.Save($writer)
    $writer.Close()
    $bytes = $memory.ToArray()
    $check = New-Object System.Xml.XmlDocument
    $check.LoadXml([System.Text.Encoding]::UTF8.GetString($bytes).TrimStart([char]0xFEFF))
    $file = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    try { $file.SetLength(0); $file.Write($bytes, 0, $bytes.Length) } finally { $file.Close() }
}

# Lossless Scaling's scale hotkey from its settings: @{ Key = 'S'; Modifiers = @('Alt', 'Control') }.
function Get-LosslessHotkey([string]$Path = (Get-LosslessSettingsPath)) {
    $key = 'S'; $mods = @('Alt', 'Control')
    try {
        $xml = [xml](Get-Content -LiteralPath $Path -Raw)
        if ($xml.Settings.Hotkey) { $key = [string]$xml.Settings.Hotkey }
        if ($null -ne $xml.Settings.HotkeyModifierKeys) { $mods = @(([string]$xml.Settings.HotkeyModifierKeys) -split '[ ,]+' | Where-Object { $_ -and $_ -ne 'None' }) }
    } catch { }
    @{ Key = $key; Modifiers = $mods }
}

function Get-VirtualKey([string]$name) {
    if ($name -match '^[A-Z]$') { return [byte][char]$name }
    if ($name -match '^D([0-9])$') { return [byte](0x30 + [int]$Matches[1]) }
    if ($name -match '^F([0-9]{1,2})$') { return [byte](0x6F + [int]$Matches[1]) }
    try {
        Add-Type -AssemblyName WindowsBase, PresentationCore -ErrorAction Stop
        return [byte][System.Windows.Input.KeyInterop]::VirtualKeyFromKey([System.Windows.Input.Key]$name)
    } catch { return [byte][char]'S' }
}

# Presses the hotkey (modifiers down, key down and up, modifiers up).
function Send-LosslessHotkey($Hotkey = (Get-LosslessHotkey)) {
    $mods = foreach ($m in $Hotkey.Modifiers) {
        switch ($m) { 'Control' { 0x11 } 'Alt' { 0x12 } 'Shift' { 0x10 } 'Windows' { 0x5B } }
    }
    $vk = Get-VirtualKey $Hotkey.Key
    foreach ($m in $mods) { [VictoryLossless]::keybd_event([byte]$m, 0, 0, [UIntPtr]::Zero); Start-Sleep -Milliseconds 30 }
    [VictoryLossless]::keybd_event($vk, 0, 0, [UIntPtr]::Zero); Start-Sleep -Milliseconds 60
    [VictoryLossless]::keybd_event($vk, 0, 2, [UIntPtr]::Zero); Start-Sleep -Milliseconds 30
    [array]::Reverse($mods)
    foreach ($m in $mods) { [VictoryLossless]::keybd_event([byte]$m, 0, 2, [UIntPtr]::Zero); Start-Sleep -Milliseconds 30 }
}

# The visible windows of a process: handle, title, class, rectangle.
function Get-ProcessWindows([int]$ProcessId) {
    $script:found = New-Object System.Collections.ArrayList
    [VictoryLossless]::EnumWindows({ param($h, $l)
        $p = 0; [void][VictoryLossless]::GetWindowThreadProcessId($h, [ref]$p)
        if ($p -eq $ProcessId -and [VictoryLossless]::IsWindowVisible($h)) {
            $t = New-Object System.Text.StringBuilder 512; [void][VictoryLossless]::GetWindowText($h, $t, 512)
            $c = New-Object System.Text.StringBuilder 256; [void][VictoryLossless]::GetClassName($h, $c, 256)
            $r = New-Object VictoryLossless+RECT; [void][VictoryLossless]::GetWindowRect($h, [ref]$r)
            [void]$script:found.Add([pscustomobject]@{ Handle = $h; Title = $t.ToString(); Class = $c.ToString(); L = $r.L; T = $r.T; W = $r.R - $r.L; H = $r.B - $r.T })
        }
        $true }, [IntPtr]::Zero) | Out-Null
    $script:found
}

# The game's window: VIctory's (its title carries " fps " once it draws), not the minimized console.
function Find-VictoryWindow([int]$ProcessId) {
    Get-ProcessWindows $ProcessId | Where-Object { $_.Title.Contains(' fps ') -and $_.L -gt -30000 -and $_.W -gt 300 } | Select-Object -First 1
}

# Whether Lossless Scaling is scaling: its output windows are up (classes LosslessScaling and LosslessScalingBlk,
# seen 12-01 with 3.2.2; its settings window is a WPF HwndWrapper[LosslessScaling;;...]).
function Test-LosslessScaling {
    $p = Get-Process LosslessScaling -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $p) { return $false }
    $over = Get-ProcessWindows $p.Id | Where-Object { $_.Class -like 'LosslessScaling*' }
    return [bool]$over
}

# Brings a window to the front (the Alt press lets a background program do it), restoring it if minimized.
function Set-WindowFront([IntPtr]$Handle) {
    if ([VictoryLossless]::GetForegroundWindow() -eq $Handle) { return $true }
    if ([VictoryLossless]::IsIconic($Handle)) { [void][VictoryLossless]::ShowWindow($Handle, 9) }
    [VictoryLossless]::keybd_event(0x12, 0, 0, [UIntPtr]::Zero)
    [void][VictoryLossless]::SetForegroundWindow($Handle)
    [VictoryLossless]::keybd_event(0x12, 0, 2, [UIntPtr]::Zero)
    Start-Sleep -Milliseconds 200
    if ([VictoryLossless]::GetForegroundWindow() -eq $Handle) { return $true }
    $front = [VictoryLossless]::GetForegroundWindow()
    $p = 0; $frontThread = [VictoryLossless]::GetWindowThreadProcessId($front, [ref]$p)
    $mine = [VictoryLossless]::GetCurrentThreadId()
    [void][VictoryLossless]::AttachThreadInput($mine, $frontThread, $true)
    [void][VictoryLossless]::BringWindowToTop($Handle)
    [void][VictoryLossless]::SetForegroundWindow($Handle)
    [void][VictoryLossless]::AttachThreadInput($mine, $frontThread, $false)
    Start-Sleep -Milliseconds 200
    return ([VictoryLossless]::GetForegroundWindow() -eq $Handle)
}
