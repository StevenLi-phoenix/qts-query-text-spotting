# REVIEW_GUIDE — hand-labelling the target name in `p2_src.mp4` frames

You review one **chunk**: 20-36 frames of a War Thunder recording (1280x720, H.264 at 608 kbps, so small text is soft).
The result is the ground truth a new text-spotting model is scored against, so it has to be **trustworthy and
independent of the old detector**.  Everything you decide comes from *looking at the images*.

**Target string (exactly):** `大汉奸陈睿开拍 现招募大汉三名` — a player name, 14 inked characters, one space in the middle.

## 0. Quick start

```
cd /home/lishuyu/Codes/yolo-ocr && source .venv/bin/activate
D=data/eval/case_p2/review
cat $D/chunks/<chunk>/chunk.md                      # per frame: image files + candidate list
cp  $D/chunks/<chunk>/result_skeleton.json $D/results/<chunk>.json      # then fill it in (section 6)
python -m tools.label.review validate $D/results/<chunk>.json           # format check, fix until 0 errors
python -m tools.label.review refine   $D/results/<chunk>.json           # snaps boxes, writes echo sheets: view them
```
Use the Read tool on the PNGs (it shows images).  Chunk directory = `$D/chunks/<chunk>/` with `images/` (per frame),
`strips/` (time strips, only in the hard windows), `chunk.md`, `chunk.json`, `result_skeleton.json`.
Budget: a chunk has 60-95 images; plan for about 2.3 images per frame, and write your results frame by frame.

## 1. What counts as an occurrence

The target is a **contiguous substring of one visual line**, characters exactly equal (the space has no glyph).
It appears in these places (the `kind`):

| kind | what it looks like |
|---|---|
| `card` | kill card at the top centre ("已被击毁，攻击者为:"), white ~17 px high name next to a pilot portrait |
| `killfeed` | bottom right, 11-13 px coloured rows `名字 (载具) ➡ 名字 (载具)`; the name is red/orange/blue/white |
| `nameplate` | 3D marker above an aircraft: dark red (enemy) or blue 12 px name behind a small filled marker dot, vehicle name on a second line, distance below; follows the plane, overlaps other plates |
| `chat` | bottom-left chat panel / system messages (also the chat box of the lobby/respawn screen) |
| `scoreboard` | results / lobby / table screens (name inside a table row or list) |
| `other` | anything else that really reads as the target |

Rules (from the design spec):
* **Wrong character = not an occurrence.**  A line that differs from the target by a legible character (or is another
  player's name) is a *reject*, even if it looks similar.  Only one player has this name.
* **Truncated** by the UI with an ellipsis `…`: label the visible prefix; **occluded** (another plate / the aircraft /
  a window covers part of it): label the visible characters.  Put the visible fraction of the 14 inked characters in
  `coverage` (default 1.0).  `coverage >= 0.6` counts as a positive, 0.3-0.6 is "ignore", below 0.3 do not label.
* **Wrapped killfeed rows**: the game sometimes breaks the name over two rows (`大汉奸陈睿开拍` / next row
  `现招募大汉三名 (载具)`).  Label each piece as its own instance with `"wrapped": true` and `coverage` about 0.5 (the
  merge tool puts wrapped pieces into "ignore").
* The 3D plate has a **second line** (vehicle name) and a marker dot in front; never include them in the box.

## 2. Certainty (`certainty`)

* `sure` — you can read the name in the zoom tile: at least about 10 of the 14 characters legible, none contradicting
  the target.  Soft or blurry but legible is `sure`.
* `unsure` — too blurred / overlapped / dark to read, but everything else says it is the target: same wide dark-red line
  with a vehicle line under it at the place where the neighbouring frames of the time strip show the target (follow the
  motion), shape and length match, no contradicting characters.  Say why in `note`.
* **Legible only after brightness stretch** (fade-to-black frames, near-black screens) is `unsure`; legible in the 1:1
  image without help is `sure`.
* **Same object as a legible neighbour = `sure`.**  When the line is clearly present with at least about half of its
  characters visible, and it is the same moving object that reads as the target in a nearby frame of your chunk (follow
  it through the frames / time strips), mark it `sure` even if other plates or markers overlap its middle.  These
  overlapped-but-present plates are exactly the cases the model must be scored on; `unsure` removes them from the score.
  Keep `unsure` for lines that are fading out / nearly invisible, motion-smeared beyond reading, or whose identity you
  cannot tie to a legible frame.
* The source video is **not** redacted: nothing in it has been mosaicked.  A faint band where a plate was is the game
  fading the plate out (label it `unsure` while a trace is visible), not a mosaic.
* Nothing supports it (a red smear, another name, no line there) — do **not** label it.
Never mark `sure` because a candidate's `text=` or `src` says so: those are machine guesses and are often wrong.

## 3. Procedure for every frame

1. Open `_a_full.png` (1:1, ruler ticks on the borders in frame pixels; coloured outlines with numbers are the
   candidates).  Note every place that could hold a long line: card, red/blue plates around the plane, killfeed, chat,
   banners, tables.  Dark red plates are **not readable at 1:1**; that is what the zoom tiles are for.
2. Open the zoom sheet `_b_zoom*.png`: magnified 2-4x tiles with brightness stretched, rulers in **frame pixels** (x along
   the top of each tile, y on its left).  `#n` tiles are candidates (outlined); `killfeed corner` / `chat corner` show
   the corner with its candidates; `scan R*` / `scan T*` tiles show red / OCR text lines no candidate covers.  Read the
   characters one by one; write what you read into `text_read` (`?` for an unreadable character).
   A frame without a zoom sheet has no text of interest besides what you see in the full image.
3. **Independent scan** (the point of the whole exercise): look again at the full image and ask "is there any other
   line that could be the name?" — plates the detectors missed, the kill-camera centre, overlapping plates, rows in the
   killfeed/chat, table rows.  Anything you find that is not a candidate goes into `extra`.  A frame with no
   occurrence is fine and common (lobby/map screens, menus, other players' plates): reject all candidates, leave `extra`
   empty, still set `scan: "done"`.
4. Hard-window frames (3:24-3:32 and 4:32-4:38): open the **time strips** in `strips/` listed at the top of `chunk.md`
   (the same plate cropped from 5 consecutive frames, top to bottom, crop follows the plate, ruler per row).  Use them to
   decide whether a blurred plate is the same object as a readable one, and to place `unsure` labels consistently.
5. Fill the frame's block in the result file (section 6) right away; do not keep results in your head.

## 4. Boxes

* `box = [x, y, w, h]` in **frame pixels**, top-left origin, axis-aligned.  Covers the **ink of the name only**
  (14 characters + the space): not the `(载具)`, not icons (✶, ➡, gamepad), not the plate's marker dot or second
  line, not the portrait.
* Sanity numbers for this video (the UI fonts are fixed): the full name is about **170 x 12-14 px on a 3D plate**,
  **172 x 13 in the kill feed**, **228 x 17 on the kill card**.  A full-name box far from these is wrong or the name is
  truncated / occluded.
* Read the edges off the rulers of the zoom tiles; +-3 px is excellent.  `refine` snaps the box onto the ink inside it
  (vertical extent exact; horizontally it may grow at most 8 px through ink that continues and drops the plate's marker
  dot) — it can neither add a missing half of the name nor remove a bracketed vehicle, so the **extent along the line
  must be about right**.
* A candidate box is only a starting point.  `confirm` keeps it; use `adjust` + `box` when it covers more or less than
  the name.  Template-matcher plate boxes are often 8-10 px too high/low or 50 px too short; `LOOSE-BOX` candidates (the
  old mosaic rectangles, 30+ px tall, often over *other* players' names) always need your own box or a reject.
* If `refine` snapped wrongly, put the correct box in the file and add `"snap": false` to keep it exactly.

## 5. Candidates, verdicts

Every candidate id of a frame needs one entry: `confirm` (it is a target occurrence as drawn), `adjust` (it is, but with
your `box`), `reject` (it is not; say why in `note`: "other player", "different text", "not text", "duplicate of #2", ...).
If one candidate covers two occurrences, use it for one and add the other under `extra`.

## 6. Result file

```json
{"chunk": "chunk_03", "reviewer": "your-id", "schema": 1, "frames": [
 {"frame": 6169, "scan": "done", "note": "",
  "candidates": [
    {"id": 1, "verdict": "reject", "note": "other player's name", "kind": null, "certainty": null, "box": null, "text_read": ""},
    {"id": 2, "verdict": "confirm", "kind": "card", "certainty": "sure", "box": null,
     "text_read": "大汉奸陈睿开拍 现招募大汉三名", "note": "", "track": "card"},
    {"id": 3, "verdict": "adjust", "kind": "nameplate", "certainty": "unsure", "box": [569, 326, 170, 13],
     "text_read": "大汉?陈?开?? ?招?大汉三?", "note": "blurred, same plate as the readable one at f6163", "track": "plate"}],
  "extra": [
    {"box": [1024, 646, 172, 13], "kind": "killfeed", "certainty": "sure",
     "text_read": "大汉奸陈睿开拍 现招募大汉三名", "note": "name only, vehicle excluded", "track": "feed"}]}]}
```
Fields: `verdict` confirm|adjust|reject; `kind` one of `nameplate killfeed chat card scoreboard other`; `certainty`
`sure|unsure`; `text_read` required for every instance.  Optional: `coverage` (0-1], `wrapped` (bool), `snap` (false =
keep the box), `track` (a short label you reuse for the same object in consecutive frames of a hard window, also across a
camera cut; labels are scoped to your chunk).  For rejects only `id`, `verdict`, `note` matter.  `scan` must be
`"done"` for every frame.

## 7. Check the boxes (mandatory)

`validate` must report 0 errors.  `refine` writes `<result>.refined.json` and `<result>.echo/echo_NN.png`: every
instance whose box moved by more than 4 px (marked `CHECK`) plus a sample of the others, cropped 3.5x with your raw box
(yellow) and the snapped box (green).  Look at **all** echo sheets; if a green box misses part of the name, includes the
marker dot / vehicle, or sits on the wrong row, correct `box` (add `"snap": false` if the snap keeps spoiling it) and run
`refine` again.

## 8. Things that go wrong

* Do not trust the OCR text in `chunk.md`; do not treat the candidate list as complete or correct.
* Several plates overlap in dogfights; the target's plate is wide (about 170 px) with a vehicle line below.  Other players'
  names there (`THEREAPER90490`, `Spent Lamp`, `WSDA1234`, ...) are rejects even when the old pipeline mosaicked them.
* Killfeed rows are 18 px apart and scroll up when a new row arrives: check the row, and exclude `(载具)`.
* After a kill the screen switches to the respawn / lobby map (chat box with other players' names): usually nothing to label.
* Do not edit anything except your result file.  Do not run git.

## 9. Rules added after the pilot run (chunk_03, 3:24-3:28)

The pilot (33 frames) showed: dark red plates cannot be read at 1:1 (tiles are brightness-stretched since the pilot);
fade-to-black frames exist (rule "legible only after stretch = unsure"); template-matcher plate boxes are 8-10 px off or
too short and snapping must drop the marker dot and may grow only a few pixels (box sanity numbers, `snap: false`,
mandatory echo check); the kill-feed row moves when a row is added; reviewer `track` labels keep one plate on one id
across a camera cut; loose legacy rectangles must get an own box or a reject.
