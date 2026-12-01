# VIctory for the ROG Ally: starts the game with the settings tested on 11-30 (runs x325 to x329), with no log,
# no crash recording and no measuring extras. Start it with Play.cmd (double-click), or one of the other .cmd files:
# Play.cmd = -Original -NoFsr, Play-FSR.cmd = -Original, Play-FrameGen.cmd = no switch, Play-LSFG.cmd = -Lsfg.
# The first time it asks for the game's folder (the package with asusroggame.exe and MicrosoftGame.config) and
# remembers it in game-path.txt beside this file. Delete game-path.txt to choose again.
# -Log (Problems-log.cmd: Play.ps1 -Original -NoFsr -Log) writes a log (log.txt beside this file) for when something
# goes wrong; it costs a little speed.
# Play-LSFG.cmd (Play.ps1 -Lsfg, 12-01): Lossless Scaling (Steam) makes the in-between frames instead of VIctory's own
# (VICTORY_INTERP=0): its "VIctory" profile is written if missing (lossless.ps1), Lossless Scaling is
# started through Steam if it is not running, and fullscreen.ps1 presses its hotkey once the game covers the screen.
# -Original (Play.cmd and Play-FSR.cmd; Play-FSR.cmd was Play-Original.cmd until 12-01 evening): the game's own frames
# only, nothing made in between (VICTORY_INTERP=0, no Lossless Scaling): every frame shown is a real one, shown as soon
# as it is ready. The owner's pick on 12-01 ("it was the best": Play-LSFG.cmd with Lossless Scaling closed).
# -DataDir <folder> (tests only): the saves are kept there instead of %LOCALAPPDATA%\victory\data, so a test start
# never loads or replaces the player's own saves.
# -ExePath <file>, -Extra 'NAME=value;NAME2=value2', -LogFile <file> (tests only): another exe than the package's, more
# settings set last (captures, a log level), and the log written there instead of log.txt beside this file.
# -NoFsr (Play.cmd, 12-01 evening, the owner: "For fsr make it Play-FSR and the one with no fsr is Play"): the 3D is drawn
# at the full 1280x720 (VICTORY_FFX_SCALE=1.0) instead of half of it and enlarged by FSR; FSR then only smooths edges
# over the frames (with 8 jitter steps, AMD's count for full size). Play-FSR.cmd is the half size with FSR, as before.
param([switch]$Log, [switch]$Lsfg, [switch]$Original, [switch]$NoFsr, [string]$DataDir = '', [string]$ExePath = '',
    [string]$Extra = '', [string]$LogFile = '')
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Add-Type -AssemblyName System.Windows.Forms
function Say([string]$text) { [void][System.Windows.Forms.MessageBox]::Show($text, 'VIctory') }

# Which exe: victory-zen5.exe uses the instructions of Zen 5 processors (AMD family 26, such as the Ryzen AI Z2 Extreme
# of the ROG Xbox Ally X) and may stop at once on an older processor; victory.exe runs on any x86-64 processor with
# AVX2 (every ROG Ally) and is about 3% slower. Both are the same code with the same settings.
$family = 0
try {
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    if ($cpu.Manufacturer -like '*AMD*' -and $cpu.Caption -match 'Family (\d+)') { $family = [int]$Matches[1] }
} catch { }
$zen5 = Join-Path $here 'victory-zen5.exe'
$exe = if ($family -ge 26 -and (Test-Path $zen5)) { $zen5 } else { Join-Path $here 'victory.exe' }
if ($ExePath) { $exe = $ExePath }
if (-not (Test-Path $exe)) { Say "$exe is missing beside Play.ps1."; exit 1 }

# Tested with 24 GB (17.6 GB of it seen by Windows, 6 GB given to the graphics card). With less, the game may run out
# of memory in the city: said once.
$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$warned = Join-Path $here 'memory-warned.txt'
if ($ramGB -lt 15 -and -not (Test-Path $warned)) {
    Say "This build was tested on a ROG Xbox Ally X with 24 GB of memory (Windows sees 17.6 GB of it). This machine shows $ramGB GB, so the game may run out of memory in the city. It is safe to try; if it stops, see README.md (Troubleshooting)."
    Set-Content $warned "$ramGB GB, $(Get-Date -Format s)"
}

# A VIctory still running: ask before closing it.
$running = Get-Process victory, victory-zen5 -ErrorAction SilentlyContinue
if ($running) {
    $answer = [System.Windows.Forms.MessageBox]::Show('VIctory is already running. Close it and start again?', 'VIctory', 'YesNo')
    if ($answer -ne 'Yes') { exit 0 }
    # (It may have closed by itself meanwhile: no error then.)
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

# The game's folder and its exe.
function Find-GameExe([string]$dir) {
    if (-not $dir -or -not (Test-Path -LiteralPath $dir -PathType Container)) { return $null }
    $named = Join-Path $dir 'asusroggame.exe'
    if (Test-Path -LiteralPath $named) { return $named }
    $config = Join-Path $dir 'MicrosoftGame.config'
    if (Test-Path -LiteralPath $config) {
        try {
            $xml = [xml](Get-Content -LiteralPath $config -Raw)
            $name = @($xml.Game.ExecutableList.Executable)[0].Name
            if ($name -and (Test-Path -LiteralPath (Join-Path $dir $name))) { return (Join-Path $dir $name) }
        } catch { }
    }
    return $null
}
$pathFile = Join-Path $here 'game-path.txt'
$game = if (Test-Path $pathFile) { (Get-Content $pathFile -Raw).Trim() } else { '' }
if (-not (Find-GameExe $game)) {
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = 'Choose the game''s folder: the package with asusroggame.exe and MicrosoftGame.config'
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit 1 }
    $game = $dialog.SelectedPath
    if (-not (Find-GameExe $game)) { Say "No asusroggame.exe (or MicrosoftGame.config naming the game's exe) in $game."; exit 1 }
    [System.IO.File]::WriteAllText($pathFile, $game, (New-Object System.Text.UTF8Encoding($false)))
}
$gameExe = Find-GameExe $game

# victory.toml beside the exe (it is read from the working folder): the game's folder and the cache of made shaders
# and pipelines. A 'cache' folder beside this file is used if there is one (copied from another Ally), else one in
# %LOCALAPPDATA%\victory-ally\cache, made on the first start (the first start is slow while it fills).
$cache = Join-Path $here 'cache'
if (-not (Test-Path $cache)) { $cache = Join-Path $env:LOCALAPPDATA 'victory-ally\cache' }
New-Item -ItemType Directory -Force $cache | Out-Null
$toml = "[paths]`r`ngame_dir = '$game'`r`ncache_dir = '$cache'`r`ntest_titles = []`r`n"
[System.IO.File]::WriteAllText((Join-Path $here 'victory.toml'), $toml, (New-Object System.Text.UTF8Encoding($false)))

# The settings: x329's (11-30) less what only measures (captures, profile, scripted keys, A/B, slot listings,
# clock watch, crash recording) and with the log off.
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$settings = [ordered]@{
    VICTORY_LOG = 'off'
    # Full screen is done by fullscreen.ps1 from outside once the game draws, not by VICTORY_BORDERLESS=1 (that
    # changes the window while the swap chain is being made; 11-30 22:48 a white window that never drew).
    VICTORY_AMBIENT = '0.7'; VICTORY_AMBIENT_AIR = '2'; VICTORY_ASK_STANDS = '1'; VICTORY_ASYNC_SUBMIT = '1'
    VICTORY_BRAKE_WAIT_SWEEP = '1'; VICTORY_BURY_LAG = '8'; VICTORY_CARD_AWAKE = '1'; VICTORY_CARD_REHASH_RUNS = '1'
    VICTORY_CARD_STEPS = '2'; VICTORY_COPY_BESIDE = '1'; VICTORY_DESC_DATA = '1'; VICTORY_DSTORAGE_WORKERS = '3'
    VICTORY_EMPTY_WATCH = '1'; VICTORY_ENTRY_NARROW = '1'; VICTORY_FFX_PHASES = '32'; VICTORY_FFX_SCALE = '0.5'
    VICTORY_FIDELITYFX_DIR = (Join-Path $here 'fidelityfx'); VICTORY_FILL_TITLE = '2'; VICTORY_FSR_DEPTH_COPY = '1'
    VICTORY_FSR_PC = '1'; VICTORY_FSR_SHARPNESS = '0.5'
    VICTORY_HALF_RATE = '7a071f906f98311b,39f0e9aeb156a61c,919bafe017d59512'
    VICTORY_HEAP = 'mimalloc'; VICTORY_HEAP_LEAN = '1'; VICTORY_HEAP_SYNC_EARLY = '1'; VICTORY_INDIRECT_BATCH = '2'
    VICTORY_INDIRECT_WINDOW = '1'; VICTORY_INPLACE = '3'; VICTORY_INPLACE_BIG = '1'; VICTORY_INPLACE_KEEP = '1'
    # Loading screens and menus at full size, past the 256 cap (VICTORY_TEXTURE_MAX) that stays for the world (12-01,
    # 105e265, x333: 20 pictures, 28 MB, none in the world, no cost there).
    VICTORY_INTERFACE_WHOLE = '1'
    VICTORY_INTERP = '1'; VICTORY_INTERP_COMPUTE_HIGH = '1'; VICTORY_JOIN_COPIES = '1'; VICTORY_JOIN_PARTS = '8'
    VICTORY_KEEP_UNTIL_ROOM = '1'; VICTORY_LAND_ASIDE = '1'; VICTORY_LANE_HELPS = '1'; VICTORY_LANE_SPLIT = '4'
    VICTORY_LATE_PLAIN = '1'; VICTORY_LAZY_ALIAS = '1'; VICTORY_LOD_FILE = (Join-Path $here 'lod.txt')
    VICTORY_LOOKUP_OUTSIDE = '1'; VICTORY_MAP_THREADS = '1'
    # The beach's near sand drawn (12-01): mesh draws the game sizes with 0 in y or z run their x groups, as on the
    # console (before: none, and the sea showed through a black hole). ~20 such draws a frame at the beach, none on
    # the city walk (x334: no cost there).
    VICTORY_MESH_ONE_D = '1'
    # Phone callers heard (12-01 night, f941854, from lobomfz/VIctory-xmem b69806a3): the title sends their voice
    # through a short convolution of the audio DSP, which VIctory does not compute and gave as silence; such short
    # convolutions now pass their input through, louder. 0 turns it off if callers ever sound wrong.
    VICTORY_DSP_PASS = '1'
    VICTORY_MEMORY_BRAKE = '1'; VICTORY_MEMORY_BRAKE_GPU_MB = '10600'; VICTORY_MEMORY_BRAKE_HARD_MB = '11200'
    VICTORY_MEMORY_BRAKE_MB = '1'; VICTORY_MEMORY_BRAKE_RELEASE_MB = '1'; VICTORY_MEMORY_BRAKE_WAIT_MS = '20'
    VICTORY_MISSING_NEUTRAL = '1'; VICTORY_NEUTRAL_SRGB = '1'; VICTORY_OUTPUT = '1280x720'; VICTORY_PEDS = 'shadows'
    VICTORY_PIPELINE_WORKERS = '3'; VICTORY_PLACED_FORGET = '5'; VICTORY_PORT_CONSTANTS = '1'; VICTORY_PORT_GUARD = '1'
    VICTORY_PORT_JOURNAL = '1'; VICTORY_PREFETCH_FREE = '1'; VICTORY_PRELUDE_POOL = '1'; VICTORY_REFRESH_SKIP = '1'
    VICTORY_RELAY = '2'; VICTORY_RELAY_COPY = '1'; VICTORY_RESIDENCY = '1'; VICTORY_ROOT_CBV_SIZED = '1'
    VICTORY_SECTION_MB = '2'; VICTORY_SHOW_AFTER = '1'; VICTORY_SKIP_NAMES = 'MirrorReflection,BreakableGlass'
    VICTORY_SPARE_AT_RESET = '1'; VICTORY_SPARSE_WINDOWS = '1'; VICTORY_STALE_TEXTURES = 'own'; VICTORY_STORE_BESIDE = '1'
    VICTORY_SUBMIT_DEPTH = '16'; VICTORY_SYNC_WAITS = '1'; VICTORY_TEXBACK_WAIT = '1'; VICTORY_TEXTURE_BUDGET_MB = '2400'
    VICTORY_TEXTURE_FRONT = '1'; VICTORY_TEXTURE_FRONT_MB = '0'; VICTORY_TEXTURE_KEEP = 'budget'
    VICTORY_TEXTURE_LOOK_MS = '1000'; VICTORY_TEXTURE_MAX = '256'; VICTORY_TEXTURE_NO_WAIT = '1'
    VICTORY_TEXTURE_ROOM_PERCENT = '75'; VICTORY_TEXTURE_WANTED = '1'; VICTORY_THIN = '1'; VICTORY_THIN_SUBMITTED_FIRST = '1'
    VICTORY_THIN_THREADS = '8'; VICTORY_TITLE_POOLS = 'watch'; VICTORY_TITLE_PRIORITIES = '0'; VICTORY_UPLOAD_AHEAD = '1'
    VICTORY_VIEW_CANON = '1'; VICTORY_WIDE_BACK = '1'; VICTORY_WINDOW_BUDGET_MB = '640'; VICTORY_WINDOW_DEDUP = '1'
    VICTORY_WINDOW_KB = '256'
}
if ($Log) { $settings.VICTORY_LOG = 'warn' }
if ($Original) { $settings.VICTORY_INTERP = '0' }
if ($NoFsr) { $settings.VICTORY_FFX_SCALE = '1.0'; $settings.VICTORY_FFX_PHASES = '8' }
if ($DataDir) { New-Item -ItemType Directory -Force $DataDir | Out-Null; $settings.VICTORY_DATA_DIR = $DataDir }
foreach ($pair in ($Extra -split ';' | Where-Object { $_ -match '=' })) {
    $extraName, $extraValue = $pair -split '=', 2
    $settings[$extraName.Trim()] = $extraValue.Trim()
}

# Lossless Scaling: its profile, and it running, before the game starts (it makes the frames between VIctory's then).
if ($Lsfg) {
    . (Join-Path $here 'lossless.ps1')
    if (-not (Find-LosslessExe)) {
        Say 'Lossless Scaling was not found (it is a Steam app: install it from your Steam library, start it once, then use Play-LSFG.cmd again). Starting the game without it, with VIctory''s own in-between frames.'
        $Lsfg = $false
    }
}
if ($Lsfg) {
    $settingsFile = Get-LosslessSettingsPath
    if (-not (Test-Path -LiteralPath $settingsFile)) {
        # Never started on this machine: once, so it writes its settings file, then closed.
        [void](Start-Lossless); Start-Sleep -Seconds 5; Stop-Lossless
    }
    if (Test-Path -LiteralPath $settingsFile) {
        # Written only when missing: changes made to it in Lossless Scaling stay. (Delete the profile there to get
        # these settings back.)
        $exists = $false
        try { $exists = [bool](([xml](Get-Content -LiteralPath $settingsFile -Raw)).SelectSingleNode("/Settings/GameProfiles/Profile[Title='VIctory']")) } catch { }
        if (-not $exists) {
            # It writes its settings when it closes, so it is closed first (its own way), then started again below.
            Stop-Lossless
            try { Set-VictoryProfile } catch { Say "Lossless Scaling's settings could not be written ($_). It will use its own settings." }
        }
    }
    $ls = Start-Lossless
    if ($ls -and $ls.MainWindowHandle -ne [IntPtr]::Zero) { [void][VictoryLossless]::ShowWindow($ls.MainWindowHandle, 6) }
    $settings.VICTORY_INTERP = '0'
}
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }

$arguments = @('run', "`"$gameExe`"", '--execute', '--console', 'series-s')
if ($Log) {
    $errorLog = if ($LogFile) { $LogFile } else { Join-Path $here 'log.txt' }
    $outLog = if ($LogFile) { "$LogFile-out.txt" } else { Join-Path $here 'log-out.txt' }
    $game = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $here -WindowStyle Minimized -PassThru `
        -RedirectStandardError $errorLog -RedirectStandardOutput $outLog
} else {
    $game = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $here -WindowStyle Minimized -PassThru
}
# The window over the whole screen (fullscreen.ps1: the frame is gone with VICTORY_BORDERLESS, the size is put right here).
$helper = Join-Path $here 'fullscreen.ps1'
if ($game -and (Test-Path $helper)) {
    $helperArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$helper`"", '-GamePid', $game.Id)
    if ($Lsfg) { $helperArgs += '-Lsfg' }
    Start-Process powershell -WindowStyle Hidden -ArgumentList $helperArgs
}
