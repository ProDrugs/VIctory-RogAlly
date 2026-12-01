# Makes the game's window cover the whole screen without a frame (started hidden by Play.ps1; 11-30).
# Done from outside, and only once the game draws (its window title shows the frame rate), because changing the
# window while the game makes its swap chain can leave both waiting: a white window that never draws (11-30 22:48;
# run x163). VICTORY_BORDERLESS=1 is left off for that reason (its own move and resize also did not stick here).
# Checks every 2 s for 10 minutes and puts the window back if it moved; stops once it has stayed for a minute or
# the game has closed.
# -Lsfg (Play-LSFG.cmd, 12-01): once the window has covered the screen for 3 s, it is brought to the front and
# Lossless Scaling's hotkey is pressed once (lossless.ps1), so its frame generation starts on the finished window,
# never on the loading one that is changed after (the same reason the frame is taken away only now).
# Usage: fullscreen.ps1 [-GamePid <pid>] [-Lsfg]   (without a pid: waits up to 5 minutes for victory.exe or victory-zen5.exe)
param([int]$GamePid = 0, [double]$Minutes = 10, [switch]$Lsfg)
$lsfgStarted = $false
Add-Type -AssemblyName System.Windows.Forms
Add-Type @"
using System; using System.Runtime.InteropServices; using System.Text;
public static class VictoryFullScreen {
  public delegate bool EnumProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc f, IntPtr l);
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);
  [DllImport("user32.dll")] public static extern IntPtr SetWindowLongPtr(IntPtr h, int i, IntPtr v);
  [DllImport("user32.dll")] public static extern IntPtr GetWindowLongPtr(IntPtr h, int i);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
}
"@
if ($GamePid -eq 0) {
    $until = (Get-Date).AddMinutes(5)
    while ((Get-Date) -lt $until -and $GamePid -eq 0) {
        $p = Get-Process victory, victory-zen5 -ErrorAction SilentlyContinue | Sort-Object StartTime -Descending | Select-Object -First 1
        if ($p) { $GamePid = $p.Id } else { Start-Sleep -Seconds 2 }
    }
    if ($GamePid -eq 0) { exit 0 }
}
function Find-GameWindow([uint32]$id) {
    $script:found = [IntPtr]::Zero
    [VictoryFullScreen]::EnumWindows({ param($h, $l)
        $p = 0; [void][VictoryFullScreen]::GetWindowThreadProcessId($h, [ref]$p)
        if ($p -eq $id -and [VictoryFullScreen]::IsWindowVisible($h)) {
            $sb = New-Object System.Text.StringBuilder 512; [void][VictoryFullScreen]::GetWindowText($h, $sb, 512)
            $r = New-Object VictoryFullScreen+RECT; [void][VictoryFullScreen]::GetWindowRect($h, [ref]$r)
            # Not the minimized console (its title is the exe's path). And only once VIctory draws into it: its title
            # then carries the frame rate (" fps "). Moved before that, while the swap chain is being made, the
            # window's thread and ours waited for each other: a white window that never drew (11-30 22:48, as x163
            # once). The game's window may be minimized too: Play.ps1 starts the exe minimized (for its console),
            # and Windows minimizes the first window it shows as well (seen 12-01); it is restored below.
            $iconic = [VictoryFullScreen]::IsIconic($h)
            if (-not $sb.ToString().EndsWith('.exe') -and ($iconic -or ($r.R - $r.L) -gt 300) -and $sb.ToString().Contains(' fps ')) { $script:found = $h }
        }
        $true }, [IntPtr]::Zero) | Out-Null
    $script:found
}
$screen = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$end = (Get-Date).AddMinutes($Minutes)
$goodSince = $null
$drawingSince = $null
while ((Get-Date) -lt $end) {
    if (-not (Get-Process -Id $GamePid -ErrorAction SilentlyContinue)) { break }
    $h = Find-GameWindow ([uint32]$GamePid)
    # Five seconds more after the first frame rate in the title, so the frames are well under way.
    if ($h -ne [IntPtr]::Zero -and -not $drawingSince) { $drawingSince = Get-Date }
    if ($h -ne [IntPtr]::Zero -and ((Get-Date) - $drawingSince).TotalSeconds -ge 5) {
        if ([VictoryFullScreen]::IsIconic($h)) {
            # Minimized (see Find-GameWindow): restored (SW_RESTORE), then made full on the next pass.
            [void][VictoryFullScreen]::ShowWindow($h, 9)
            $goodSince = $null
            Start-Sleep -Seconds 1
            continue
        }
        $r = New-Object VictoryFullScreen+RECT; [void][VictoryFullScreen]::GetWindowRect($h, [ref]$r)
        $full = $r.L -eq $screen.X -and $r.T -eq $screen.Y -and ($r.R - $r.L) -eq $screen.Width -and ($r.B - $r.T) -eq $screen.Height
        $style = [VictoryFullScreen]::GetWindowLongPtr($h, -16).ToInt64()
        $framed = ($style -band 0x00C00000) -ne 0
        if ($framed) {
            # The frame taken away here, from outside, once the game draws (not VICTORY_BORDERLESS's own thread,
            # which changes the window while the swap chain is being made): WS_POPUP | WS_VISIBLE.
            [void][VictoryFullScreen]::SetWindowLongPtr($h, -16, [IntPtr]0x90000000L)
        }
        if ($framed -or -not $full) {
            # SWP_SHOWWINDOW | SWP_FRAMECHANGED, at the top of the order.
            [void][VictoryFullScreen]::SetWindowPos($h, [IntPtr]::Zero, $screen.X, $screen.Y, $screen.Width, $screen.Height, 0x0060)
            $goodSince = $null
        } elseif (-not $goodSince) {
            $goodSince = Get-Date
        } elseif ($Lsfg -and -not $lsfgStarted -and ((Get-Date) - $goodSince).TotalSeconds -ge 3) {
            # Lossless Scaling on: the game in front (it scales the window in front), the hotkey pressed, checked,
            # pressed again once if it did not start. Never pressed while it already scales (that would stop it).
            . (Join-Path $PSScriptRoot 'lossless.ps1')
            $lsfgStarted = $true
            if ((Get-Process LosslessScaling -ErrorAction SilentlyContinue) -and -not (Test-LosslessScaling)) {
                $hotkey = Get-LosslessHotkey
                for ($try = 0; $try -lt 2 -and -not (Test-LosslessScaling); $try++) {
                    [void](Set-WindowFront $h)
                    Send-LosslessHotkey $hotkey
                    Start-Sleep -Seconds 3
                }
            }
        } elseif (((Get-Date) - $goodSince).TotalSeconds -ge 60) {
            break
        }
    }
    Start-Sleep -Seconds 2
}
