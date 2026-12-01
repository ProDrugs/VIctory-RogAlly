# How to play on your new ROG Ally (the easy way)

Do these steps in order. One at a time.

**You do not need to download anything.** You only need: the game folder, this zip, and Windows 11 (the Ally already has it).

---

## Step 1 — Copy the game

On your **old** Ally, find the folder called **`Asus Game`**.
It is in your **Downloads** folder (open File Explorer, click **Downloads** on the left).

Copy the **whole folder** to your **new** Ally (USB stick, cable, or network).
Put it somewhere easy, like:

```
C:\Games\Asus Game
```

✅ Done when you see `asusroggame.exe` inside that folder on the new Ally.

---

## Step 2 — Copy the zip

Copy **`VIctory-Ally-1201.zip`** to the new Ally too.

---

## Step 3 — Unzip it

1. **Right-click** the zip.
2. Click **Extract All…**
3. Type this as the place: `C:\VIctory-Ally`
4. Click **Extract**.

✅ Done when you see a folder called `VIctory-Ally` with **`Play.cmd`** inside.

---

## Step 4 — Give the graphics 6 GB (only once)

1. Open **Armoury Crate**.
2. Find the setting for **GPU memory** (it may be called **UMA frame buffer**).
3. Choose **6 GB**.
4. Restart the Ally if it asks.

---

## Step 5 — Play!

1. Open the `VIctory-Ally` folder.
2. **Double-click `Play.cmd`.** (Only the game's real pictures, at full size: sharp.)
3. **The first time only:** a window asks for the game folder.
   Pick the **`Asus Game`** folder from Step 1 and click **OK**.
4. **Wait.** A small black window opens. **Do not close it.** That is the game's helper.
5. The game opens. Press **A** on the start screens.

---

## ⚠️ The first time is slow

The first time you play, the screen may stay **black for a few minutes**,
then the game is **slow (about 4 fps) for a while**.
That is **normal**. The graphics driver and the game are building their files.
Keep it running: after a few minutes it gets fast (on the tested Ally: 4 fps → 16-18 fps).
The next times start fast.

---

## Why is it slow sometimes?

The game makes its graphics files **the first time it needs them**.
They are **kept forever** on that Ally. So:

| When | What happens |
|---|---|
| The very first time you play | Black screen for a few minutes, then slow, then fast. **Once.** |
| The first time you go to a **new place** or see a **new movie scene** | A few small stutters. **Only that one time.** |
| Every time after that, in places you already saw | Smooth. Nothing to make again. |
| After the **graphics driver updates** (AMD), or a **new VIctory version** | Slow once again at the start, like the very first time. Then fast again. |

This is normal. **Just keep playing.** It gets smoother the more you play.

---

## Every next time

Just **double-click `Play.cmd`**. That's it.

**Tip:** before you play, double-click **`Free-Memory.cmd`**. It closes apps the game doesn't need, so the game gets
more memory. It asks you before closing **Steam** (you said the game felt best with Steam closed). Close any other
apps you aren't using, too.

---

## The ways to start

| Double-click | What you get |
|---|---|
| **`Play.cmd`** ⭐ | Only the game's real pictures, **sharp** (full size). Reacts the fastest. A bit slower (about 14 pictures a second at the beach). |
| `Play-FSR.cmd` | Only the game's real pictures, **faster** (about 18 a second at the beach) but **softer**: the picture is made smaller and blown up. |
| `Play-FrameGen.cmd` | Like `Play-FSR.cmd`, and the game adds one extra picture between each two. Looks smoother, reacts a little later. |
| `Play-LSFG.cmd` | Lossless Scaling adds many extra pictures (up to 60). Smoothest, but smeary on fast turns. |

If `Play.cmd` feels too slow, use `Play-FSR.cmd`.

None of them writes a log.

---

## Want to try Lossless Scaling? (you don't have to)

Lossless Scaling is an app you have on Steam. It makes extra pictures between the game's pictures.

1. On the new Ally, install **Lossless Scaling** from your Steam library and open it once.
2. Double-click **`Play-LSFG.cmd`** instead of `Play.cmd`. It sets up Lossless Scaling by itself.

**What changes:**

- ✅ Moving looks smoother (up to **60** pictures a second on the screen).
- ⚠️ The game itself gets a tiny bit slower (about 1 picture a second fewer).
- ⚠️ Fast turns and the writing on screen (map, text) may look a bit smeary.

Try it. If you like it more, keep using `Play-LSFG.cmd`. If not, go back to `Play.cmd`.

| What you want | What to do |
|---|---|
| Turn it off or on while playing | Press **Ctrl + Alt + S** (on a keyboard, or put it on a back button in Armoury Crate) |
| Go back to the normal way | Close the game and use **`Play.cmd`** again |

## To stop

Quit from the game's menu.

---

## Something went wrong?

| What you see | What to do |
|---|---|
| A blue box: **"Windows protected your PC"** | Click **More info**, then **Run anyway**. |
| **"VCRUNTIME140.dll was not found"** (should not happen) | Install this, then try again: <https://aka.ms/vs/17/release/vc_redist.x64.exe> |
| **"VIctory is already running"** | Click **Yes**. |
| I picked the wrong game folder | Delete the file **`game-path.txt`** in the `VIctory-Ally` folder. Play again and pick the right one. |
| Nothing happens, or the game closes | Double-click **`Problems-log.cmd`** (only for problems, not for playing). When it stops, send me the file **`log.txt`** from the `VIctory-Ally` folder. |
| People look wrong (white or black skin) | Take a photo and tell me where you were. |

---

## Don't

- ❌ Don't close the small black window while playing.
- ❌ Don't put the folder in `Program Files`.
- ❌ Don't share the game folder with anyone.

---

Want the full details? Read **`README.md`**. Want to know what we fixed? Read **`FINDINGS.md`**.
