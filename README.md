# VIctory for ROG Ally — play build

**Version:** 2026-12-01 night: game runner from source commit `f941854` (local branch `ally/x314`: 30 November's `2c963b9` plus sharp loading screens, the beach's sand and phone callers' voices), launchers for real frames only and Lossless Scaling, the window brought up by itself
**Tested on:** ROG Xbox Ally X — AMD Ryzen AI Z2 Extreme, Radeon 890M, 24 GB (6 GB assigned to the GPU)

VIctory runs your Xbox Series game package natively on Windows. This package is the **play build**: the same code and
settings that ran cleanly in the 40-minute test runs of 30 November, with **logging, crash recording and every measuring
extra switched off**, ready to unzip and start on another ROG Ally.

> **Your game files are not in this package.** Copy your own game package folder to the other Ally yourself.

---

## Contents

- [What is new in this build](#what-is-new-in-this-build)
- [What is in the package](#what-is-in-the-package)
- [Requirements](#requirements)
- [Install](#install)
- [First start](#first-start)
- [Playing](#playing)
- [Lossless Scaling (optional)](#lossless-scaling-optional)
- [Troubleshooting](#troubleshooting)
- [Settings reference](#settings-reference)
- [Performance and known limits](#performance-and-known-limits)
- [How this build was made](#how-this-build-was-made)
- [Privacy](#privacy)

---

## What is new in this build

All numbers are **measured** in unattended 40-minute test runs on the tested Ally (the same save, the same scripted walk
through the city), unless marked otherwise.

| Fix | What it does | Before | After |
|---|---|---|---|
| **Kept memory parts** (`VICTORY_INPLACE_KEEP=1`) | Small pieces of the game's memory that the graphics side opens are kept open instead of being opened again and again in a 1 GB block where every opening costs ~25 ms. | Slow memory checks: 15.9 ms per frame | 2.4 ms per frame |
| **Copies outside the lock** (`VICTORY_LOOKUP_OUTSIDE=1`) | A buffer copy no longer holds up the other translator threads while it is made. | 21.4 long frames per 1,000 | 15.3 per 1,000 |
| **Freezes** | Checked in every run with both fixes on. | — | **0 or 1 freeze** (over 1.8 s) after loading in each of five 40-minute runs |
| **Textures dropped by mistake** (`VICTORY_STALE_TEXTURES=own`) | A rule threw a texture away whenever a newer one was written *next to it* in memory, even with no byte in common. Characters' textures were among those dropped now and then. They are now kept. | Characters' colour and third-map textures dropped: 20 of 606 reads; their other maps: 393 of 16,187 | **0 of 202; 0 of 5,632** |
| | | Empty texture slots (26 saved frames) | 2,608 → **570** |
| **Faster code** | Built for the processor, with link-time optimization and profile-guided optimization (from a 25-minute walk). | Frame cost per unit of work: 2.04 ms | **1.91 ms (−7%)** |
| **32-bit frees** | One way the game frees memory now goes through the same path as the others, so it can never fail silently. | — | — |
| **Sharp loading screens and menus** (`VICTORY_INTERFACE_WHOLE=1`, 1 December) | Pictures the game draws on its menu and loading layer are made at full size. The world's textures keep their 256-pixel cap, which saves graphics memory. | Loading pictures 256 pixels wide, stretched five times: blocky | Full size (x333: 20 pictures made whole, 28 MB in all, none in the world; no change in the world's speed or memory) |
| **The beach's sand** (`VICTORY_MESH_ONE_D=1`, 1 December evening) | Some ground near the player is drawn by draws the game sizes in a way the console reads differently: VIctory ran them empty, so the sand was missing and the sea showed through as a black, shiny hole. They now run as on the console. | Black hole in the sand around the player (and near water) | Sand, footprints and leaves drawn. ~20 such draws a frame at the beach, **none in the city** (x334: no change there). Frame rate unchanged: 18.5–18.8 fps at the beach with this package, 17.4–18.0 before |
| **Phone callers' voices** (`VICTORY_DSP_PASS=1`, 1 December night, from [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) `b69806a3`) | The game plays a caller's voice through a small sound effect (the phone speaker) that VIctory does not compute; it gave silence. Such short effects now let the sound through, louder. | Callers on the phone not heard | Heard (not yet checked by ear in a call: tell us if a voice sounds wrong; `0` turns it off) |

The texture fix is confirmed in the game's own data: in x329 no character texture was dropped. **Whether this was
the cause of the white or black skin is not known, and people have not been checked by eye yet** — that is the first
thing to look at.

---

## What is in the package

| File / folder | What it is |
|---|---|
| `README-kids.md` | **The short, simple version of this guide.** Start there. |
| `Play.cmd` | **The real frames only, the 3D at full size**: sharp, no FSR enlarging (see [Which launcher](#which-launcher)). Starts `Play.ps1`. |
| `Play-FSR.cmd` | The real frames only, the 3D at half size and enlarged by FSR: about a third more frames, softer. (Was `Play-Original.cmd`.) |
| `Problems-log.cmd` | **Only for when something goes wrong**, not for playing: starts like `Play.cmd` and writes `log.txt` (a little slower). |
| `Free-Memory.cmd` | Run before playing: closes background apps the game does not need, so it has more memory (see [Playing](#playing)). Its script is `Free-Memory.ps1`. |
| `Play-FrameGen.cmd` | FSR, with VIctory's own in-between frames. (Was `Play.cmd` before 1 December evening.) |
| `Play-LSFG.cmd` | The same as `Play-FSR.cmd`, with [Lossless Scaling](#lossless-scaling-optional) making the in-between frames. |
| `Play.ps1` | The launcher: finds the game, writes `victory.toml`, sets the tested settings, starts the right exe. |
| `fullscreen.ps1` | Started hidden by `Play.ps1`: once the game draws, brings its window up (Windows starts it minimized with the console) and stretches it over the whole screen, then quits by itself. With `Play-LSFG.cmd` it also switches Lossless Scaling on. |
| `lossless.ps1` | Used by `Play-LSFG.cmd`: finds Lossless Scaling, writes its `VIctory` profile, presses its hotkey. |
| `victory-zen5.exe` | The game runner for **Zen 5** processors (ROG Xbox Ally X). About 3% faster. |
| `victory.exe` | The same runner for **any** ROG Ally (needs AVX2, which every Ally has). |
| `fidelityfx\amd_fidelityfx_upscaler_dx12.dll` | AMD FidelityFX upscaler (FSR), from AMD's FidelityFX SDK 2.4.0 (MIT license). The 3D picture is drawn at half size and upscaled with it. |
| `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll` | Microsoft's Visual C++ runtime (14.51), so nothing has to be downloaded. |
| `lod.txt` | Distance settings (how far detail is kept for three kinds of objects). |
| `README.md` | This file. |
| `FINDINGS.md` | What was measured and found on 30 November, what was fixed, and what comes next. |
| `source-code.zip` | The source code the exes were built from (commit `f941854`; GNU GPL v3, see `LICENSE` in it). `BUILD.md` in it says how to build the exes, `MODIFIED.md` lists every change by date. **Not needed to play.** |

The **shader cache is not included**: each Ally makes its own on the first start (see [First start](#first-start)).
That keeps the package small, and part of the cache (the compiled pipelines) belongs to the graphics driver anyway.

Made on first start, next to `Play.cmd`:

| File | What it is |
|---|---|
| `game-path.txt` | The game folder you chose. Delete it to choose again. |
| `victory.toml` | Written by `Play.ps1` at every start (game folder and cache folder). |
| `memory-warned.txt` | Only on machines with less memory than the tested Ally, after the one-time warning. |

The launcher chooses the exe by itself: **AMD processor family 26 or newer** (Zen 5, such as the Ryzen AI Z2 Extreme)
gets `victory-zen5.exe`; anything else gets `victory.exe`.

---

## Requirements

- **Windows 11**, AMD graphics driver up to date.
- **Your game package folder** (the one with `asusroggame.exe` and `MicrosoftGame.config`), copied to the Ally.
- **Nothing to download.** Everything else the exe loads is part of Windows 11 (Direct3D 12, DXGI, the shader
  compiler, XInput, audio, the C runtime) or is in the package: AMD's upscaler, and Microsoft's Visual C++ runtime
  (`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`, version 14.51, placed beside the exe as Microsoft
  allows). If Windows still says one of them is missing, install the Visual C++ Redistributable from Microsoft:
  <https://aka.ms/vs/17/release/vc_redist.x64.exe>.
- **Memory given to the graphics card: 6 GB**, as on the tested Ally. In Armoury Crate SE this is the GPU memory /
  "UMA frame buffer" setting. Other values are untested.
- About **2 GB of free disk space**: about 100 MB for the package, and about 1.7 GB for the shader cache it makes.
- **Optional:** [Lossless Scaling](#lossless-scaling-optional) from Steam, only for `Play-LSFG.cmd`.

---

## Install

1. **Copy your game package folder** to the Ally (for example `C:\Games\Asus Game`). It is not part of this package.
2. **Copy `VIctory-Ally-1201.zip`** to the Ally and **extract** it to a short path, for example `C:\VIctory-Ally`.
3. **Check the GPU memory setting** (6 GB, see [Requirements](#requirements)).
4. **Double-click `Play.cmd`** (or another launcher: see [Which launcher](#which-launcher)).

That is all. Nothing is installed into Windows; delete the folder to remove it.

---

## First start

1. A folder picker opens: **choose the game package folder** (the one with `asusroggame.exe`). It is remembered in
   `game-path.txt`.
2. A small black window opens minimized; that is VIctory itself. **Leave it open** — closing it closes the game.
3. The game window opens. The first loading takes one to two minutes; short pauses while it loads are normal.
4. At the account picker and the start screen, press **A** on the controller.

### The first session is slow — that is expected

**Measured on the tested Ally, first start of this exe:** the screen stayed black for a few minutes, then the game ran
at 4 fps (272 ms a frame) with the graphics card only 12% busy, then rose to 16–18 fps (57–64 ms) after about seven
minutes. The cause: AMD's graphics driver keeps its own compiled-shader cache **per program**, empty for a program it
has not seen (it wrote 593 MB for `victory-zen5.exe` in those minutes). Later starts use it and are fast.

The package has no shader cache of VIctory's own either. While you play the first time, VIctory translates each of the game's shaders and
makes each graphics pipeline the first time it is needed, and keeps them in `%LOCALAPPDATA%\victory-ally\cache`
(about 1.7 GB when full on the tested Ally). Until the places you visit are in the cache, expect:

- a longer first load,
- stutter and short pauses whenever something new appears (new streets, interiors, effects).

It gets better the more you play; later starts load from the cache. On the tested Ally, filling the cache took tens of
minutes and more. **Do not judge the frame rate by the first session.** A good first session is to let the game
load, then walk and drive through a few areas.

**What is kept, and when it is made again.** Both caches stay on disk: a place or a cutscene seen once is not built
again on that Ally. A place or cutscene seen for the first time builds its new pieces then (a few short stutters,
once). Everything is made again (a slow start, once) after an AMD driver update (the driver drops its cache), a VIctory
build with a changed shader translator, a renamed exe (the driver's cache is per program), or a game update.

To start over with an empty cache, delete `%LOCALAPPDATA%\victory-ally\cache`. (A `cache` folder placed beside
`Play.cmd` is used instead, if you ever copy one over.)

**Saves** are kept in `%LOCALAPPDATA%\victory\data`. This package starts with no save; copy a save folder there
yourself if you want to carry one over.

---

## Playing

- **Before you play:** double-click `Free-Memory.cmd`. It closes Edge's background processes (only while no Edge
  window is open), Widgets, OneDrive (it starts again at the next sign-in) and a few small Windows helpers, and asks
  before closing Steam. It never touches the game, Windows' own parts, or the Ally's own software (the ASUS overlay,
  controller and lights, AMD's drivers, the Xbox parts). Close the other apps you are not using yourself, too:
  memory is tight while the game runs (often under 1 GB free).
- **Start:** double-click one of the four launchers below. None of them writes a log.
- **Stop:** quit from the game's menu, or close the game window. If the game hangs, close the small VIctory window.
- **Start again while it runs:** the launcher asks before closing the running game.
- **Frame rate:** moving through busy streets is the heaviest; standing or driving through quiet places is lighter.

### Which launcher

| Launcher | Frames on screen | How soon you see each real frame | Picture |
|---|---|---|---|
| **`Play.cmd`** | the real ones only, about a quarter fewer than `Play-FSR.cmd` (at the beach 14.2 a second against 18.6) | **at once** | **sharp**: the 3D drawn at the full 1280×720; FSR only smooths edges |
| `Play-FSR.cmd` | the real ones only: about 12–16 a second in busy streets, 20 or more in quiet places | **at once** | softer: the 3D drawn at 640×360 and enlarged by FSR; fine hair and edges can sparkle |
| `Play-FrameGen.cmd` | about twice the real rate of `Play-FSR.cmd` (VIctory makes one frame between each two) | about half a frame later: each real frame waits while the one before it is shown | as `Play-FSR.cmd`, with made-up frames in between; the HUD stays sharp |
| `Play-LSFG.cmd` | aims at 60 ([Lossless Scaling](#lossless-scaling-optional)) | later still: it waits for the next real frame before showing the ones in between; about 8% fewer real frames | as `Play-FSR.cmd`; smears on fast turns and around the HUD |

**The owner's picks (1 December):** the real frames only, played with Steam closed ("the best build so far"); in the
evening, the full-size picture as the main launcher (`Play.cmd`), with the faster FSR one kept as `Play-FSR.cmd`
("For fsr make it Play-FSR and the one with no fsr is Play"). The made-up frames of the last two make motion look
smoother, at the price of seeing each real frame later.

---

## Lossless Scaling (optional)

[Lossless Scaling](https://store.steampowered.com/app/993090/Lossless_Scaling/) is a Steam app that makes frames in
between the game's real ones, like VIctory's own frame making does. **`Play-LSFG.cmd`** starts the game with Lossless
Scaling making them instead. The other launchers stay as they are.

### What `Play-LSFG.cmd` does

1. **Finds Lossless Scaling** in your Steam libraries. If it is not installed, it says so and starts the game the
   normal way.
2. **Adds a profile named `VIctory`** to Lossless Scaling the first time (for `victory-zen5.exe` and `victory.exe`),
   with the settings below. Lossless Scaling saves its settings when it closes, so it is closed for this and started
   again through Steam. After that the profile is left alone: changes you make to it in Lossless Scaling stay.
   Delete the profile in Lossless Scaling to get these settings back.
3. **Starts Lossless Scaling** through Steam if it is not running, and minimizes its window.
4. **Starts the game with VIctory's own frame making off** (`VICTORY_INTERP=0`), so the two never stack.
5. **Turns it on**: once the game covers the screen, `fullscreen.ps1` brings the game to the front and presses
   Lossless Scaling's hotkey once. It never starts on the loading window, which changes after.

**Ctrl+Alt+S** (Lossless Scaling's hotkey) turns it off and on while you play. The Ally has no keyboard: map
Ctrl+Alt+S to a back button in Armoury Crate SE if you want a button for it.

### The settings (profile `VIctory`)

| Setting in Lossless Scaling | Value | Why |
|---|---|---|
| Frame generation | LSFG 3.1 | The newest; it has the adaptive mode. |
| Mode | Adaptive, target 60 | The screen runs at 60 Hz (1280×720 on the tested Ally) and the real frame rate moves between about 10 and 15. A fixed multiplier would land anywhere from 20 to 75; adaptive makes as many frames as it takes to aim at 60, one for each refresh. |
| Flow scale | 100 | At a 1280×720 picture the full resolution is affordable. |
| Performance | Off (quality) | Measured: the real frame rate drops about as much with it on (−7%) as off (−9%), and off looks better. Turn it on if the game feels slower (see below). |
| Capture API | **WGC** | **Required.** With DXGI capture, Lossless Scaling's usual choice, its graphics memory grew 70–77 MB a second with this game and was not given back until it closed. With WGC it stays under about 100 MB. |
| Scaling type | Off | The game's window already covers the screen. |
| Queue target / Max frame latency / Sync mode | 1 / 3 / Default | Lossless Scaling's defaults. |
| Draw FPS | On | Shows the real and the shown frame rate in the corner. Turn it off in the profile if you do not want it. |
| Auto scale | Off | `fullscreen.ps1` switches it on once the game covers the screen. |

The other settings are copied from your `Default` profile.

### Measured on the tested Ally

Run x332 (1 December): the scripted walk through the city, the screen at 1280×720 and 60 Hz, VIctory's own frame
making off. Lossless Scaling was switched on and off every 60 seconds, five times for each setup. *Paired* compares
each minute with it on against the minutes with it off just before and after.

| Setup | Real fps, off → on | Change (paired; range) | Lossless Scaling's GPU use | Its memory |
|---|---|---|---|---|
| **Adaptive 60, flow 100, quality** (the profile) | 12.7 → 11.5 | **−9%** (−2 to −13%) | 13% | 90–104 MB |
| Adaptive 60, flow 75, performance | 12.3 → 11.3 | −7% (−3 to −17%) | 8.5% | 83–98 MB |
| Fixed 2×, flow 75, performance | 12.8 → 12.2 | −7% (−2 to −17%) | 4% | 86–98 MB |

- Every setup cost about **7–9% of the real frames**, about one real frame a second. The differences between the
  setups are within the run's noise: most of the cost comes from Lossless Scaling running at all, not from how hard
  it works.
- With the adaptive setups it aims at **60 frames a second** on screen (its own counter, *Draw FPS*, shows what it
  reaches; the shown rate could not be measured from outside without administrator rights).
- Its memory grew slowly, about 1.5 MB a minute whether on or off, starting again from about 25 MB each time it was
  started.
- For comparison, VIctory's own frame making costs about 1 ms of GPU work per real frame (x329) and shows about
  twice the real rate.

### How it compares

See [Which launcher](#which-launcher). In short: at 11–15 real frames a second Lossless Scaling makes about four of
every five frames you see, far below the 30 or more it is designed for. Motion looks smoother, but expect smears on
fast turns and around the HUD: it blends the HUD, which the game draws as a separate layer that VIctory's own frame
making leaves sharp. If the game feels slower with it, switch **Performance** on and set **Flow scale** to 75 in the
`VIctory` profile.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| Nothing happens, or the game closes at once | Double-click `Problems-log.cmd`. It writes `log.txt` and `log-out.txt`. Send `log.txt`. The log costs a little speed; use it only to find a problem. |
| `VCRUNTIME140.dll` was not found | Install the Visual C++ Redistributable (link in [Requirements](#requirements)). |
| Windows says the app is from an unknown publisher | The exe is not signed. Choose **More info → Run anyway**, only for this package. |
| The game stops in the city on an Ally with 16 GB | The settings are tuned for 24 GB; the launcher warns once on smaller machines. Send `log.txt` from a `Problems-log.cmd` start. |
| The wrong game folder was chosen | Delete `game-path.txt` and start again. |
| Stutter in the first session | Expected: the shader cache is being made (see [First start](#first-start)). |
| Stutter at every start, never gets better | The cache cannot be written. Check free disk space and that `%LOCALAPPDATA%\victory-ally\cache` exists and grows. Keep the package in a folder you own (not `Program Files`). |
| People look wrong (white, black or gray skin or clothes) | This build fixes one cause (characters' textures dropped now and then); it may not be the only one. Note where and when (a photo helps). |

---

## Settings reference

The settings live in `Play.ps1` (the `$settings` list). They are the ones the test runs used; **change them only if
asked**. The most important ones:

| Setting | Value | Meaning |
|---|---|---|
| `VICTORY_LOG` | `off` | No log at all (`Problems-log.cmd` switches warnings on). |
| (full screen) | `fullscreen.ps1` | Takes the window's frame away and stretches it over the screen once the game draws. (`VICTORY_BORDERLESS=1` is left off: it changes the window too early and once left a white window.) |
| `VICTORY_INPLACE_KEEP` | `1` | Keep opened memory parts (the freeze fix). |
| `VICTORY_LOOKUP_OUTSIDE` | `1` | Make buffer copies outside the shared lock. |
| `VICTORY_STALE_TEXTURES` | `own` | Do not throw away a texture for a neighbour it does not overlap (the texture fix). |
| `VICTORY_HEAP` | `mimalloc` | A faster memory allocator for VIctory's own work. |
| `VICTORY_FFX_SCALE` | `0.5` (`1.0` with `Play.cmd`) | Draw the 3D picture at half size and upscale it with FSR. At `1.0` (`Play.ps1 -NoFsr`, with `VICTORY_FFX_PHASES=8`) it is drawn at full size and FSR only smooths edges. |
| `VICTORY_INTERP` | `1` | Show frames made in between the real ones (`0` with `Play.cmd` and `Play-FSR.cmd`: real frames only; and with `Play-LSFG.cmd`: Lossless Scaling makes them then). Only the 3D picture is blended; the game's HUD is a separate layer drawn on top of each frame unchanged. |
| `VICTORY_TEXTURE_BUDGET_MB` | `2400` | Room for textures. |
| `VICTORY_MEMORY_BRAKE_GPU_MB` / `_HARD_MB` | `10600` / `11200` | Where VIctory starts to hold back when the graphics memory fills. Tuned for 24 GB. |
| `VICTORY_SKIP_NAMES` | `MirrorReflection,BreakableGlass` | Mirror reflections and breakable glass are not drawn (they cost a lot). |
| `VICTORY_PEDS` | `shadows` | Characters cast no shadows from street lamps and car lights (sun shadows stay). |
| `VICTORY_TEXBACK_WAIT` | `1` | Keeps the sea and floating boats correct. |
| `VICTORY_TEXTURE_MAX` | `256` | The longest side of a picture the game streams in, to fit the graphics memory. Lower makes characters blocky and saves no speed (tested 11-29). |
| `VICTORY_INTERFACE_WHOLE` | `1` | Pictures drawn on the menu and loading layer are exempt from that cap (at most 256 MB of them at once, `VICTORY_INTERFACE_WHOLE_MB`). |
| `VICTORY_DSP_PASS` | `1` | Short sound convolutions (the phone speaker) let their sound through, 5 times louder, instead of silence: phone callers are heard. `0`: silence, as before. |
| `VICTORY_MESH_ONE_D` | `1` | Mesh draws the game sizes with 0 in their second or third number run their first, as on the console (the beach's sand). `0`: they run empty, as before 1 December. |

---

## Performance and known limits

Measured on the tested Ally in the 30 November runs (the scripted walk through the city, minutes 10 to 40):

| | |
|---|---|
| Real frame rate | about **12 to 15 frames a second** (70 to 82 ms a frame); the shown rate is about twice that |
| Freezes over 1.8 s after loading | 0 or 1 per 40 minutes |
| VIctory's own memory | about 1.7 to 1.8 GB |
| Free memory during play | about 0.6 to 0.8 GB |

**Not there yet:**

- **A stable real 30 frames a second.** The main thread that sends work to the graphics card is the limit. About
  a third of its time goes to waiting for command lists to be translated, and that is the next thing being worked on.
- **Fewer water copy-backs.** A change that copies back only the two water textures the game reads, instead of
  ~18 a frame, is written but **not included**: it must first be checked by eye (the sea drawn, boats floating).
- **Tested on one machine only** (ROG Xbox Ally X, 24 GB). Other Ally models should start (`victory.exe`) but are untested.
- Mirror reflections and breakable glass are not drawn (see [Settings reference](#settings-reference)).

---

## How this build was made

| | `victory-zen5.exe` | `victory.exe` |
|---|---|---|
| Source | commit `f941854` | commit `f941854` |
| Processor target | `znver5` (Zen 5) | `x86-64-v3` (AVX2, any Ally) |
| Profile-guided optimization | yes — profile `pgo1`, a 25-minute walk through the city | yes, the same profile |
| Link-time optimization | thin, one code unit | thin, one code unit |
| Cargo features | `diagnostics,mimalloc` | `diagnostics,mimalloc` |

```text
RUSTFLAGS="-C target-cpu=znver5 -Cprofile-use=pgo1.profdata -Cllvm-args=-no-pgo-warn-mismatch"
CARGO_PROFILE_DIAG_LTO=thin  CARGO_PROFILE_DIAG_CODEGEN_UNITS=1
cargo build --locked --offline --profile diag -p victory --features diagnostics,mimalloc
```

The folder paths the compiler leaves inside the exes (for error messages) name the user folder `Owner`: the
five letters of the build PC's user name were replaced afterwards, in the exes' text data only (192 and 194 places,
no byte of code changed).

The `diagnostics` feature is still compiled in: the faster allocator and some switches are read through it. With the
log off, its remaining cost is small counters. A build without it is planned once it has been tested.

Test suites before packaging: `victory-hle` 171 of 171 on commit `f941854` (with the new test for the phone fix);
`victory-gpu` 540 of 542 on `d5818f8` (`f941854` changes only `victory-hle`). Neither `victory-gpu` failure comes from
the code: a test of the GPU's clock against the PC's fails the same way on the commits before it (which passed all of
them on 30 November; the two clocks have drifted apart since, which only touches timing measurements), and the other
one, known to be flaky, passes when run alone. `victory-zen5.exe` (`f941854`) ran a 4-minute start at the beach save
with no error (18.2 fps there, as before); the build before it (`d5818f8`) also ran the 15-minute city walk (x334).
`victory.exe` of `d5818f8` was started once at the beach save with no error; the one of `f941854` is built the same way.

---

## Privacy

- **No game files and nothing made from them are in this package.** You copy your own game folder; the shader cache
  is made on each Ally from that copy. Keep the cache and your saves on your own devices.
- Nothing is sent anywhere; with the log off, nothing is written except the cache, the saves and `victory.toml`.
