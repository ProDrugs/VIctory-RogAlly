# Findings — VIctory on the ROG Xbox Ally X, 30 November 2026

What was measured, what was found, what was fixed, and what comes next. Written for the owner and for whoever works
on VIctory next. **Measured** means read from a run's own log, a profile or a saved frame listing; **guess** is
written as a guess.

**Machine:** ROG Xbox Ally X — AMD Ryzen AI Z2 Extreme (Zen 5, 8 cores / 16 threads), Radeon 890M, 24 GB with 6 GB
assigned to the GPU (Windows sees 17.6 GB).
**Work:** two Claude sessions (the "main" session, which built and ran everything, and "Fable", which wrote most
of the fixes and read the profiles), with the owner's go-ahead for unattended runs.

---

## Contents

1. [Summary](#1-summary)
2. [How the runs were measured](#2-how-the-runs-were-measured)
3. [Where a frame goes](#3-where-a-frame-goes)
4. [Finding: the 1 GB memory block and its page-table walks](#4-finding-the-1-gb-memory-block-and-its-page-table-walks)
5. [Finding: x324's freezes were the machine, not the code](#5-finding-x324s-freezes-were-the-machine-not-the-code)
6. [Finding: the "stale" rule and wrongly dropped textures](#6-finding-the-stale-rule-and-wrongly-dropped-textures)
7. [Finding: building for speed (CPU target, LTO, PGO)](#7-finding-building-for-speed-cpu-target-lto-pgo)
8. [Finding: the read-back pool](#8-finding-the-read-back-pool)
9. [Finding: the water's copy-backs](#9-finding-the-waters-copy-backs)
10. [Finding: the wait for translation](#10-finding-the-wait-for-translation)
11. [Tried and ruled out](#11-tried-and-ruled-out)
12. [Run log](#12-run-log)
13. [What comes next](#13-what-comes-next)
14. [Glossary](#14-glossary)
15. [1 December: Lossless Scaling, and the test runs' own AppData](#15-1-december-lossless-scaling-and-the-test-runs-own-appdata)
16. [1 December: sharp loading screens](#16-1-december-sharp-loading-screens)
17. [1 December: the black ground at the beach](#17-1-december-the-black-ground-at-the-beach)
18. [1 December evening: Play at full size, Play-FSR the FSR one; the user name out of the exes](#18-1-december-evening-play-at-full-size-play-fsr-the-fsr-one-the-user-name-out-of-the-exes)
19. [1 December night: VIctory-xmem looked at; phone callers' voices](#19-1-december-night-victory-xmem-looked-at-phone-callers-voices)

---

## 1. Summary

| | Before (x323, morning) | Now (x325–x329, evening) |
|---|---|---|
| Freezes over 1.8 s after loading | 0 to 2 per run, plus a run with 200 (the machine, see §5) | **0 or 1 per 40-minute run** |
| Slow memory checks on the frame's own thread | 15.9 ms a frame | **2.4 ms a frame** |
| Characters' colour and third-map textures dropped by mistake (26 saved frames) | 20 of 606 reads, and 393 of 16,187 in the material's second part | **0 of 202, and 0 of 5,632** |
| Empty texture slots in 26 saved frames | 2,608 | **570** |
| Frame cost per unit of work | 2.04 ms per 1,000 list calls | **1.91 ms (−7%)** |
| Real frame rate in the city walk | ~13 fps (77 ms) | **12–15 fps (69–82 ms)** — depends on the route |

**Not reached:** a stable real 30 fps. The limit is one thread (the one that sends work to the graphics card), and
the biggest piece of its time we can now name is **~24 ms a frame waiting on command lists that are not translated
yet** (§10).

---

## 2. How the runs were measured

- **Unattended runs of 40 minutes** on the owner's Ally, each from the same city save, with a scripted walk (mostly
  forward, sprinting, turns; fixed seed). From x325 the walk starts at 300 s, so a slow load cannot change the route.
- **A/B inside one run:** `VICTORY_AB=30,<switches>` turns switches on and off every 30 seconds, so both sides see
  the same streets. The log prints each 30-second phase: frames, median, p90, and frames of 150 ms or more.
- **Whole-run comparisons** for changes whose effect lasts (a switch whose off phases leave state behind, or a
  different build). Frame times then move ±10% with the route, so **work per list call** (route-neutral) is compared too.
- **A sampling profile** at minutes 10–11 of every run (40 threads, every 8 ms), read with the PDB.
- **Saved frames** every 1,200 frames with a listing of every draw and, for the characters' shaders, every texture
  slot they read ("~slot lines").
- **Freezes:** gaps of 1.8 s or more in a line the log writes once a second.
- **Cache warm-up:** a 4-minute launch after a build, so a run does not start with the game's files out of
  Windows' file cache.
- The owner's save was copied aside before each run and put back after it. (Found on 1 December: the test runs
  never reached the owner's own saves at all. They were started from the Claude app, and Windows gives such programs
  a private copy of AppData; see §15.)

---

## 3. Where a frame goes

The title (the game) records command lists; VIctory **translates** them on 8 translator threads and one **sending
thread** submits them to the graphics card in order. The title waits for room in that line, so **the frame is the
sending thread's cycle** (measured: the title waits 24–33 ms a frame for room).

x323 (morning), minutes 10–40, per frame (measured):

| Sending thread | ms |
|---|---|
| Its own work | 56.3 (of that 6.5 waiting for the descriptor heaps' records) |
| Translating lists itself (helping) | 9.2 |
| Standing for lists being translated | 7.5 |
| Waiting for the graphics card | 2.9 |
| **Frame** | **~77 (13 fps)** |

The graphics card was busy about 65% of the frame (~50 ms of GPU work per frame), so even a much faster sending thread
would meet the GPU at around 20 fps before 30. Both sides need work for 30 fps.

---

## 4. Finding: the 1 GB memory block and its page-table walks

**What the profile showed (x323, measured):** the sending thread's biggest single cost was asking Windows which pages
of the title's memory were written since the last submission (`GetWriteWatch`): 18.9% of its running time,
**~9.5 ms a frame**. Across all threads: **74 such asks a frame, 30 ms, finding only 16 written pages**, plus
11.3 ms a frame changing page protections.

**Why (measured by Fable):** the title keeps a 1.1 GB block of memory. Any Windows call that walks that block's page
tables is slow because of the **block's size**, not because of what is in it (a test on a 1 GB block: `VirtualQuery`
12 ms, opening a piece of it as a GPU heap ~24 ms, with no heaps open at all). An ask about 16 pages in that block
cost 0.2–0.33 ms, against 0.04 ms elsewhere: asks **wait behind those walks**.

**What opened pieces of the block again and again:** small title buffers (under 4 KiB) on the same 30 pages, each
copy opening a new GPU heap on them — 4,401 copies of ~26 ms in a 40-minute run.

**The fix (`VICTORY_INPLACE_KEEP=1`, Fable):** keep an opened piece for the next ask in the same pages (up to 1,024,
let go after 5 s unused). Measured:

| | Without | With |
|---|---|---|
| Slow openings (2 ms+) per 1,000 frames | 155.7 | 16.9 (−89%) |
| Their cost per frame | 5.03 ms | 0.52 ms |
| Slow memory checks per frame (whole run, x323 → x325) | 15.9 ms | 2.4 ms |
| One 64 KiB check in the big block | 0.215 ms | 0.043 ms |
| `GetWriteWatch` on the sending thread | 9.3 ms a frame | 2.3 ms a frame |

What still walks the block afterwards is ~0.6% of one thread (measured).

**Also kept:** `VICTORY_LOOKUP_OUTSIDE=1` (a title buffer's copy made outside the buffers' table lock): long frames
21.4 → 15.3 per 1,000 (x322).

---

## 5. Finding: x324's freezes were the machine, not the code

x324 (the first run with the fix by A/B) froze ~200 times for 1–41 s, in both halves. It looked like the fix, but
(measured) the run was **slow from its first seconds, before any of the new code could act**: the first shader was
translated 25 s after start (every other run: ~3 s), and it reached the city 2 minutes late. Windows logged a shadow
copy of drive C: that stood during the run and was aborted at 13:24. The next run with the fix on all the time (x325)
had **0 freezes**. Lesson: check the first-shader time of every run; a slow start means the run is void.

---

## 6. Finding: the "stale" rule and wrongly dropped textures

**Symptom (owner):** white, black or gray skin and clothes on people. **Whether this rule was the cause is not
known.** A character's colour texture was dropped in about 1 of 75 reads and its third map in about 1 of 19, which
could show as a wrong-looking person now and then.

**What the saved frames showed (x328, measured):**
- Of the textures characters' materials name, the **colour was empty in 4 of 303 reads, the third map in 16 of 303,
  and 393 of 16,187 in the material's second part**: made, then dropped as stale.
- (Correction: an earlier reading said every character draw named two small half-float tables that were empty.
  That was a chance match in the frame listing: the words at those places are half floats, 2.0 and 10.0, not
  texture numbers. The tables were real textures dropped the same way, but nothing shows a character reads them.)
- 1,719 of the 1,733 slots marked stale were made stale by a newer texture that **shares no byte with them**:
  1,228 started exactly where the stale one ended.
- Real character textures (128×128 and 256×256 color maps) were made and then taken away the same way, for
  23 to 25,852 frames.

**Cause (code):** a newer texture view made stale every older view whose start was within 4 KiB of its own start —
meant as "the same memory described again", but for textures smaller than 4 KiB it reached into the neighbours.
Of a row of small textures written one after another, only the last survived.

**The fix (`VICTORY_STALE_TEXTURES=own`, Fable):** two views clash only when one starts inside the other's own
first bytes (min(4 KiB, its size)). Measured, x328 → x329:

| | Old rule | Fix |
|---|---|---|
| Characters' colour and third-map textures dropped | 20 of 606 reads | 0 of 202 |
| Characters' other maps (material's second part) dropped | 393 of 16,187 | 0 of 5,632 |
| Small half-float tables (16×N, textures of some other object) made | 0 of 1,268 | 524 of 524 |
| Empty slots (26 saved frames) | 2,608 (1,297 stale) | 570 (1 stale) |
| Slots made stale by a non-overlapping view | ~1,700 | 0 |
| Frame per 1,000 list calls | 1.74 ms | 1.76 ms (no cost) |
| Freezes after loading | 1 | 0 |

**Not checked yet:** whether people look right on screen (needs eyes).

---

## 7. Finding: building for speed (CPU target, LTO, PGO)

The test builds were generic x86-64 (SSE2 only), 16 code units, no link-time optimization. Per list call (measured,
route-neutral):

| Build | Translators | Sending thread | Frame per 1,000 calls |
|---|---|---|---|
| Generic (x325) | 14.63 µs | 1.322 µs | 2.04 ms |
| Zen 5 + thin LTO + 1 unit (x326) | 14.15 µs | 1.288 µs | 1.97 ms |
| + profile-guided (x327) | 13.54 µs | 1.265 µs | 1.91 ms |

The title's audio thread (an Opus decoder in pure Rust) used 6.5% less time on the Zen 5 build. **About 7% in all.**

PGO recipe: build with `-Cprofile-generate` and the `pgo` feature (it writes the counts every 5 minutes, because a
run ends with the process killed), walk 25 minutes, `llvm-profdata merge`, build with `-Cprofile-use` (on LLVM 22 the
mismatch flag is `-no-pgo-warn-mismatch`).

---

## 8. Finding: the read-back pool

`VICTORY_READBACK_POOL=1` reuses the buffers that texture copy-backs land in. Measured (x327 A/B and its profile):
the translators spend 4% less time a call, but that time goes to idle; the **sending thread saves ~2.5 ms a frame**;
free RAM is **~90 MB lower** (678 → 588 MB). Left **off** in the play build for memory headroom; a candidate.

---

## 9. Finding: the water's copy-backs

The sea's height and displacement maps are drawn by the GPU and read by the title's CPU code (boats float on them),
so VIctory copies textures of those kinds back into the title's memory, and the present waits for them
(`VICTORY_TEXBACK_WAIT=1`; without it the sea was not drawn and boats sank, earlier runs).

Measured (x325, x329):
- **15 to 19 copy-backs a frame, of 46 distinct textures** (18.6 in x329's first minutes, 15.1 over its whole run;
  448,375 in x329, 572,288 in x325), 32 KiB to 512 KiB each.
- The present's wait for them costs the sending thread **~6.2 ms a frame**.
- **88% of the copies are of textures in memory the title asked for as write-combined** (36 textures, 16.3 a frame),
  memory a CPU writes but does not normally read. The other 10 textures, 2.3 copies a frame, are in plain memory:
  five pairs of exactly the two kinds the title was seen reading.

**Proposed (written, not in the play build):** `VICTORY_TEXBACK_PLAIN=1` — copy back only textures in plain memory:
2.3 copies a frame instead of 18.6. It must be checked **by eye** first (the sea drawn, boats floating).

---

## 10. Finding: the wait for translation

From x327's profile and log (measured): the sending thread spends **~12 ms a frame idle** waiting on a submission
whose lists are still being translated, and **~12 ms translating pieces itself** — about **24 ms of a 79 ms frame**
bound to lists not yet translated. Meanwhile each translator is idle ~20 ms a frame. A recording is translated by one
thread at a time, so idle translators beside a waiting line fit "fewer lists left than threads" (a reading of the
code, not yet measured at the moment of waiting).

**Next:** a count of, at each moment the line waits, how many recordings are mid-translation, how many wait for a
thread, and how many translators are idle. That says whether more threads help (`VICTORY_THIN_MORE`, +8% from 6 to
8 threads earlier) or a single recording has to be split across threads (days of work).

---

## 11. Tried and ruled out

| Idea | Result (measured) |
|---|---|
| `VICTORY_BUFFER_POOL` (x323) | Neutral once the load was left out: long frames 10.0 vs 10.3 per 1,000; holds 320–450 MB. Off. |
| `VICTORY_LIST_ROOM` (x323) | Neutral (10.08 vs 10.03). Off. |
| `VICTORY_WINDOW_OUTSIDE` (x322) | More long frames (21.6 vs 15.5). Off. |
| More heaps make the big block slow (Fable's test) | Refuted: the block's size alone does it. |
| Busy threads make memory checks slow (Fable's test) | Refuted: 1.4–2.4 µs beside 12 busy threads; only walks of the block slow them. |
| Copy back each texture once per frame | Worth little: under 4% of copies repeat within a frame. |
| Tracking which textures the title reads with page protections | Rejected: it collides with the guard pages on the same memory. |
| The view-shape count passing 32,768 | Not a limit (4.2 million); every run passes it; memory flat. |
| A sending thread alone on a fast core; helpers that spin (earlier runs x289/x290) | No gain. |

---

## 12. Run log

| Run | Time (local) | What it tested | Result |
|---|---|---|---|
| x322 | 10:50–11:37 | A/B: LOOKUP_OUTSIDE, WINDOW_OUTSIDE, READBACK_POOL | LOOKUP_OUTSIDE on (21.4 → 15.3 long frames per 1,000) |
| x323 | 11:40–12:20 | A/B: BUFFER_POOL, LIST_ROOM | Both neutral |
| x324 | 12:40–13:21 | A/B: INPLACE_KEEP | Void (machine slow from the start); KEEP −89% slow openings inside it |
| x325 | 13:57–14:38 | INPLACE_KEEP all run | Clean: 0 freezes; memory checks 15.9 → 2.4 ms a frame |
| x326 | 14:39–15:20 | Same, Zen 5 + LTO build | −3% work per call |
| pgo1 | 15:31–15:57 | PGO profile collection | 19,224 functions counted |
| x327 | 16:12–16:53 | PGO build; A/B READBACK_POOL | −7% vs generic; pool −2.5 ms a frame, −90 MB |
| x328 | 16:54–17:35 | Slot diagnostics | Found the stale rule's neighbour cases |
| x329 | 17:51–18:32 | STALE_TEXTURES=own all run | No texture dropped by a neighbour; 0 freezes; no cost |
| x331 | 12-01 01:17–01:32 | Lossless Scaling on/off (DXGI, then WGC) | DXGI capture: its memory +70–77 MB/s; WGC flat; −10% real fps (2 cycles) |
| x332 | 12-01 01:36–02:13 | Lossless Scaling on/off, three setups, WGC | −7 to −9% real fps in every setup; 4–13% GPU of its own |
| x333 | 12-01 05:37–06:03 | `VICTORY_INTERFACE_WHOLE=1` (105e265) | Loading screens sharp; 20 pictures made whole (28 MB), none in the world; world fps and memory as x332 |
| beach\* | 12-01 16:25–17:46 | Starts at a copy of the owner's beach save (see §17) | Black sand traced to ground draws run empty; fixed by `VICTORY_MESH_ONE_D=1` |
| x334 | 12-01 17:48–18:04 | `VICTORY_MESH_ONE_D=1` (d5818f8) on x333's walk, 15 min | No such draws in the city; 14.5 fps against x333's 13.4; memory 8.8 GB against 8.45; no error |

---

## 13. What comes next

1. **The wait for translation (~24 ms a frame):** count what the translators do at the moment the line waits, then
   more threads or split recordings (§10).
2. **The water's copy-backs:** `VICTORY_TEXBACK_PLAIN=1` in a run with an A/B for speed, then one look at the sea and
   boats by eye (§9).
3. **The read-back pool** in the play build if memory allows (§8).
4. **A build without the measuring code** (`diagnostics` off), after a test run; the allocator must be made to work
   without it first.
5. **The GPU side:** once the sending thread is faster, the card (~50 ms of work a frame) is the next limit.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| Title | The game's own code. |
| Sending thread | VIctory's thread (`victory-submit`) that submits translated work to the graphics card, in order. The frame waits for it. |
| Translators | VIctory's 8 threads (`victory-list-*`) that turn the title's command lists into PC Direct3D 12. |
| List call | One command in a title's command list; used as a route-neutral unit of work. |
| Long frame | A frame of 150 ms or more. |
| Freeze | No frame for 1.8 s or more (a gap in the once-a-second log line). |
| A/B phase | 30 seconds of a run with a given set of switches on. |
| Host copy | VIctory's own copy of a texture or buffer on the PC side. |
| Stale | A texture view VIctory considers replaced by a newer one over the same memory. |
| Copy-back | A texture drawn by the GPU copied back into the title's memory for its CPU code to read. |
| PGO | Profile-guided optimization: the compiler arranges the code by how often each part ran in a recorded session. |

---

## 15. 1 December: Lossless Scaling, and the test runs' own AppData

### Lossless Scaling (run x331)

The question: is [Lossless Scaling](https://store.steampowered.com/app/993090/Lossless_Scaling/)'s frame generation
(LSFG 3.1, version 3.2.2) worth using instead of VIctory's own, and with which settings.

**How it was measured:** one run with the scripted walk and VIctory's own frame making off (`VICTORY_INTERP=0`), the
owner's play settings otherwise. A script switched Lossless Scaling on and off with its hotkey every 60 s, four times
for each setup. VIctory's 5-second frame lines give the real frame rate in both states, and Windows' GPU counters give
Lossless Scaling's own GPU use and memory. The screen was set to 1280×720 at 60 Hz, as the owner uses it.

**Finding 1: DXGI capture makes Lossless Scaling's graphics memory grow without end (measured).** With its default
capture (DXGI desktop duplication), Lossless Scaling's GPU memory grew **70–77 MB a second** while it scaled the
game, with fixed and adaptive modes alike: 4.4 GB after one minute. It kept that memory after it was switched off and
let it go only when it was closed. On this Ally that would fill the 6 GB of graphics memory within minutes. With **WGC
capture** (Windows Graphics Capture) its memory stayed at **63 MB**. The `VIctory` profile therefore uses WGC.

**Finding 2: what it costs (measured, x332, WGC capture, five 60-second on/off cycles per setup):**

| Setup | Real fps, off → on | Change (paired; range) | Lossless Scaling's GPU use | Its memory |
|---|---|---|---|---|
| Adaptive 60, flow 100, quality | 12.7 → 11.5 | −9% (−2 to −13%) | 13% | 90–104 MB |
| Adaptive 60, flow 75, performance | 12.3 → 11.3 | −7% (−3 to −17%) | 8.5% | 83–98 MB |
| Fixed 2×, flow 75, performance | 12.8 → 12.2 | −7% (−2 to −17%) | 4% | 86–98 MB |

Its own GPU use went from 13% to 4% across the setups, but the real frame rate fell by about the same 7–9% in all
three (the differences are within the run's noise). So most of the cost comes from it running at all, not from
making frames. A guess at why: it captures the game's window and puts its own window over it every 1/60 s. The game
was mostly held up by the sending thread (§3), not by the GPU. x331's two cycles of the first setup gave −10%.

**Finding 3: what it cannot do.** It sees only the finished picture. The game draws its HUD as a separate layer
(3840×2160 over the 1280×720 scene), which VIctory's own frame making puts over every frame unchanged; Lossless
Scaling blends it with the 3D picture. At 11–15 real fps it makes about four of every five frames shown, far below
the 30+ it is designed for. Its shown rate could not be measured from outside (PresentMon needs administrator
rights); its own on-screen counter shows it.

**The owner's verdict (1 December, ~05:00, own play):** best of all was **no frame generation at all**: they
started `Play-LSFG.cmd` and closed Steam, which closed Lossless Scaling, leaving VIctory's own frame making off too
(checked on the running game: no `victory-interp` threads, real frames only, 16–22 fps). "It became the best build
so far." So `Play-Original.cmd` (`VICTORY_INTERP=0`, no Lossless Scaling, no log) was added and is now the one the
guides start with. Why it feels best is not measured. Each real frame is shown as soon as it is ready (VIctory's own
frame making holds each one about half a frame, Lossless Scaling about one), and nothing is smeared. Whether closing
Steam added speed is not known: free memory with Steam closed was 0.36 GB, as tight as in the test runs.

**Chosen for `Play-LSFG.cmd`:** adaptive 60, flow 100, quality mode, WGC: the `VIctory` profile it writes. It costs
the same real frames as the performance setup on this Ally and looks better. `Play.cmd` keeps VIctory's own frame
making. Which looks better at this real rate is for the owner's eyes; the test runs had no one watching.

### The test runs' own AppData (found 1 December)

The Claude app is a Microsoft Store app. Windows gives every program it starts (the test runs too) a **private copy
of AppData**. New files go to `%LOCALAPPDATA%\Packages\Claude_…\LocalCache\Local`, and files that already exist are
changed in place. So:

- **Saves:** the test runs' saves, and the "owner's save put back" after each run, went to that private copy. The
  owner's own games, started from Explorer, never saw them and kept their own saves in the real
  `%LOCALAPPDATA%\victory\data`. Nothing of the owner's was overwritten.
- **Cache:** the warm 1.7 GB shader cache of the test runs is in the private copy too. The owner's own first start of
  the play build used the real cache folder, which held only what the owner's own games had made (how much cannot be
  seen from inside the Claude app), not the test runs' cache. The measured cause of that slow start is still AMD's
  per-program driver cache (README, *First start*); the missing test cache may have added to it. **Done 1 December
  02:35, on the tested Ally only:** the package folder's `cache` (until then a link to that real cache folder) is now
  a real folder with a copy of everything the Claude app saw: the test runs' cache and the 61 shader files only the
  owner's games had made (33,565 files, 1.70 GB). `Play.cmd` uses a `cache` folder beside it, so the owner's own
  starts use it from now on. (Of the seven pipeline files both had, only the test runs' versions could be read.)
- **Lossless Scaling** is started by Steam, so it reads its real settings file. The profile written for it landed in
  the real file (checked: Lossless Scaling, started by Steam, listed it).

Since x331, test runs use their own save folder (`VICTORY_DATA_DIR`) in Documents.

---

## 16. 1 December: sharp loading screens

**Symptom (owner, 05:16):** the loading screen "looks bad". A screenshot showed its picture in blocks about five
screen pixels wide.

**Cause (measured):** `VICTORY_TEXTURE_MAX=256` keeps every picture the game streams in at most 256 pixels on its
longest side, to fit the Ally's graphics memory. The loading picture fills a 1280-pixel screen, so it was shown
stretched about five times. (The first guess, the HUD layer being shrunk from 3840×2160 by reading one pixel in nine,
was wrong for this picture.) The cap barely touches the world: on 11-29 a cap of 16 shrank mainly menu pictures, plus
some characters' (blocky faces), so the world keeps 256.

**How the pictures are told apart:** on the Series S profile the game draws its loading screens, menus and HUD on a
plane of its own, 3840×2160, presented as the second plane; its world draws onto 640×360 and smaller (a world frame
of x329: no draw onto a 3840-wide target at all). The intro video and the loading screens are drawn there too.

**The fix (`VICTORY_INTERFACE_WHOLE=1`, commit `105e265`):** a draw onto a target as large as that plane, once the
game has presented two planes, marks the textures its shaders read. A marked texture's copy is made whole, and a copy
the cap had already cut is replaced at its next use (the existing `want_level` path). A world draw costs one size test
of its targets. Marked textures the cap would have cut may hold 256 MB at once (`VICTORY_INTERFACE_WHOLE_MB`); past
that they keep the cap, and a released one gives its room back. Off unless set; `Play.ps1` sets it.

**Measured (x333: the same settings, walk and save as x332, 25 minutes):**

| | |
|---|---|
| Loading screens | sharp: fine lines and small text readable (screenshots `lsfg\x333-shots`, against 05:18's blocky one) |
| Textures marked | 32, all during the start screens and the loading screen; 20 of them were cut by the cap, now whole: **28.2 MB** |
| Marked in 20 minutes of the world | **none** |
| The game's graphics memory, minutes 5–25 | 8.6 GB on average (x332: 9.3 GB, on a heavier route) |
| Real fps by draws a frame (world) | as x332 within the noise (3–4k draws 14.6 against 13.4; 4–5k 13.9 against 14.3; 5–6k 13.3 against 12.9) |
| Errors, freezes after loading, lost device | none |

---

## 17. 1 December: the black ground at the beach

**Symptom (owner, 16:20):** "background becomes dark when I go close to it for sand and for water". On a beach the
sand around the player turned into a black, shiny surface with stair-step edges; leaves and the player's shadow lay on
it, and the sky reflected in it.

**Cause (measured):** that sand was not drawn at all. In a saved frame (`VICTORY_DUMP_TARGETS=1`) the game's colour and
material pictures are empty there, and the depth there equals the water surface's, row by row: a flat plane at sea
level. The sea, which the game lays under the land too, showed through the hole. The game draws that ground with mesh
draws whose size it works out on the graphics chip as three numbers (x, y and z groups). The console reads only the
first; for some of these draws (about 20 a frame at the beach) the game leaves the other two at 0. VIctory checks these
numbers before the PC runs them (so that a garbage number cannot hang the graphics driver), and it kept a 0 there as
0, so on the PC those draws did nothing.

**Ruled out on the way** (each a test start at a copy of the owner's beach save, `start-beach.ps1`): the package's
`lod.txt` (changed while the game ran back to the game's own distances: still black), the game's water and sand-trail
data (both right), the texture cap, the loading-screen change, eleven of VIctory's shortcuts, the check's work budget
(nothing refused), shaders failing to build (none).

**The fix (`VICTORY_MESH_ONE_D=1`, commit `d5818f8`):** such draws run their first number with the other two at 1, as
on the console. The log's "indirect mesh dispatches" line counts them a frame. Off unless set; `Play.ps1` sets it.

**Measured:**

| | before | with the fix |
|---|---|---|
| The beach | black hole in the sand around the player | sand, footprints and leaves |
| Such draws a frame | (run empty) | ~20 at the beach; **0 on the city walk** (x334, 15 minutes) |
| Real fps at the beach, minutes 0.3–3 after the world shows (the same start) | 17.4–18.1 | **18.5–18.8** with this package as shipped (18:10). A first test start right after the long build ran 14.7–14.9; the package's own start did not, so that was the machine, not the fix |
| Real fps on the city walk (x334 against x333) | 13.4 | 14.5 (the same walk and save; nothing changes there, so this is run-to-run noise) |
| The game's graphics memory on the walk, minutes 5–15 | 8.45 GB | 8.8 GB |
| Errors, lost device | | none |

---

## 18. 1 December evening: `Play` at full size, `Play-FSR` the FSR one; the user name out of the exes

**The launchers (owner: "For fsr make it Play-FSR and the one with no fsr is Play"):** `Play.cmd` now starts the real
frames only with the 3D drawn at the full 1280×720 (`Play.ps1 -Original -NoFsr`: `VICTORY_FFX_SCALE=1.0`,
`VICTORY_FFX_PHASES=8`, AMD's jitter count for full size); FSR then only smooths edges. `Play-FSR.cmd` is the former
`Play-Original.cmd` (half size, 640×360, enlarged by FSR). The former `Play.cmd` (VIctory's in-between frames) is
`Play-FrameGen.cmd`; `Problems-log.cmd` starts like `Play.cmd`.

**Measured** (a test start at a copy of the owner's beach save, the same start each time, minutes 0.3–2.5 after the
world shows):

| | `Play-FSR.cmd` | `Play.cmd` |
|---|---|---|
| The 3D drawn at | 640×360 | 1280×720 (the listing's targets) |
| Real fps | 18.6 (53.9 ms) | **14.2 (70.7 ms)**: about a quarter fewer |
| Picture | arm hair and shirt edges sparkle (a grid of bright dots) | clean: fine hair and edges as drawn |
| Errors | none | none |

**The user name:** the folder paths the compiler leaves in the exes named the build PC's user folder. The five letters
were replaced with `Owner` in place (192 places in `victory-zen5.exe`, 194 in `victory.exe`, all in `.rdata`, the
exes' read-only text; no byte of code changed; the same size). Both were started at the beach save afterwards with no
error (`victory-zen5.exe` 18.6 fps; `victory.exe` ran too, its first start on this PC). The zip was searched for the
user name and the owner's e-mail address: neither is in it.

---

## 19. 1 December night: VIctory-xmem looked at; phone callers' voices

**What it is:** [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) (GPL-3.0, changes up to 30 November):
VIctory on **Linux** (Wine, vkd3d-proton) with a patched AMD Vulkan driver (Mesa's RADV, `patches/mesa.patch`, 73 KB).
The driver lets the graphics card use the title's memory directly, and their VIctory drops most of its copying
(`shadow.rs` −186 KB, `host.rs` −158 KB, `watch.rs` −57 KB against the version both started from). Their README: about
44 fps at 1080p on a Ryzen 9 5950X with an RX 9070 XT.

**Why it cannot run on this Ally as it is:** their VIctory needs that driver. Its `um::require()` stops the game with
"unified memory is not there: this needs an AMD card with resizable BAR on and the RADV that setup.sh builds", and it
reaches the driver through a structure of its own (`MEMORY_ALIAS_INFO_RADV`) that only their Mesa knows. AMD's Windows
driver has neither. What Windows' D3D12 does offer for title memory in place was measured the same evening (x336 to
x338): it cuts the sending thread's work but counts against Windows' cap on the card's share of memory, and no setting
of it came out faster. Whether their whole setup would help on this Ally under Linux is not known: they ran it on a
desktop card only, and the Ally's built-in graphics may not pass their check.

**Taken: phone callers' voices** (their `b69806a3`, carried over by hand as commit `f941854`, `VICTORY_DSP_PASS=1`). The
audio DSP's convolutions are not computed (the coprocessor's impulse response layout is not known) and gave silence; a
caller's voice goes through a short one (the phone speaker), so callers were not heard. A convolution whose impulse
response is at most 65,536 floats now passes its input through, 5 times louder, held within ±1; longer ones (reverbs)
stay silent. In a test start at the beach save the title set up 20 such streams: 15 of 40,960 floats now pass, 5 of
145,408 to 196,608 stay silent. No error; 18.2 fps there (18.6 before). Not heard yet in a call: the owner's ears are the
test (`0` turns it off).

**Not taken:** their fixes for tearing faces (for a bounds check their translator added, which ours does not have), the
early depth for one shader of Lucia's cell window (the opening prison scene only), and a filter for neon green and blue
lighting probes (optional; the magenta one is here already, green and blue not seen).
