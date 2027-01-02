# Research log

Daily notes from the research advisor. The dev routine reads the roadmap tasks tagged
`[research YYYY-MM-DD]`; this file holds the reasoning and sources behind them.

## 2027-01-02

**Summary.** Three pull requests are open; I started from the newest, #123 (dev routine, Jan 1), which contains #121 and #122. Eleven tasks wait (41-48, 50, 51, 53), so I add **no new task**. I looked for
new detectors, metres models and small-data methods and found nothing worth switching to. Then I re-checked the plan for **task 42** (robot filming) against the camera software's own code and a small test.
**The plan had a limit the robot's camera cannot reach, and a blur check that misses medium smears. Task 42 is corrected.**

### Recommendations

**1. Correct the plan for task 42 before it is built.**
- Fault 1, a shutter limit that does nothing below 18 ms. The plan capped the shutter time at 16 ms and said "lower = sharper". The cap works by limiting the time per frame, and that cannot go below the camera's
  own minimum. For the camera in `hardware/README.md` (Camera Module 3 Wide), calculated from its driver: 17.85 ms in the half-size mode I expect to be used, 69.7 ms in the full-size mode. Smaller values are raised
  silently. So 16 would have become 17.85 (harmless), but 8 would too, and in the full-size mode there would be almost no cap. Now: 18 by default, and the log says which limit is really in use.
- Still worth doing: without a cap the camera's normal programme may use up to 66.7 ms, about 4 times longer.
- Fault 2, one fixed blur cut-off misses medium smears. On 24 drawn scenes with added grain (share of photos kept as "sharp"):

  | Sideways smear in the saved 960 px photo | Today (full-size check) | Plan (256 px check): busy / medium / plain scene |
  | --- | --- | --- |
  | none | 100% | 100% / 100% / 88% |
  | about 7 px | 100% | 100% / 100% / 25% |
  | about 20 px | 100% | 100% / 50% / 12% |
  | about 40 px | 100% | 100% / 38% / 0% |

- This also corrects my note of 12-18, that the robot "will probably throw away nearly all of its photos". Without grain that holds (these scenes score 5-55, limit 60). With grain, as in a dim room, the opposite
  happens: grain alone passes the check and every smeared photo is kept. Either way the check is broken.
- Fix: take 3 shots per second and save the sharpest, as phone videos already do (task 29i). Comparing shots of the same scene needs no cut-off. In a simulated hand-carried walk (120 moments per row):

  | Average smear in the saved photo | One shot | Sharpest of 3 | Best possible |
  | --- | --- | --- | --- |
  | no cap (66.7 ms) | 12.3 px | 6.8 px | 6.8 px |
  | cap 17.85 ms, twice the grain | 3.2 px | 1.8 px | 1.6 px |

- Fault 3, a side effect: `pi/recognise.py` uses the same camera function and expects only a picture. The plan would have changed what it returns and broken live recognition. Now kept separate.
- Fault 4, a test that could fail for no reason: "blur of strength 8 is rejected" was untrue in 3 of 8 busy scenes. Strength 16 was rejected in all 16 I tried.
- Expected gain: clearly less smear in robot photos, so better boxes and fingerprints later. No accuracy number promised. Effort: ~70 lines + tests (was 40). Risk: low. Licence: own code; picamera2 is BSD-2-Clause, already used.
- Limits: drawn scenes; walking speed, grain and the three shots being independent are my guesses. Nothing ran on a real Pi or camera. I read the driver's 6.12 version; which mode the camera picks is an expectation, which is why the log must say it.
- When: only matters once the robot films, so 51, 47, 48 and 53 stay more useful first.
- How: see task 42.

### Considered but not recommended
- **Switching on autofocus for the robot camera:** the scripts never ask for it, so focus stays fixed (the camera's settings file lists 1 metre as its default). By a rough lens calculation that is sharp enough from about 35 cm to
  the far wall at the size we save. Only worth it if the robot must see things closer than that.
- **The camera's fastest mode (8.3 ms limit):** less smear, but it uses only the middle part of the picture and would waste the wide lens.
- **DINOv3 for recognising things:** in a study of near-identical statues it wrongly accepted unknown ones 7.7% of the time against DINOv2's 19.6%, when 90% of known ones must pass. Interesting, but it has Meta's own licence. It does
  show what task 40 does not measure: how often a **stranger** is taken for a known thing. Check that before any switch of fingerprint.
- **H2-DETR (Dec 2026):** a fast detector said to help with small objects. I could not confirm code or licence. Watch.
- **RF-DETR 1.14.3 (30 Dec):** still the newest; no licence change in the notes I read.
- **RePDepth (tiny metres model, MIT code):** still no downloadable weights on its page. No other new small metres model with a clear permissive licence turned up.

### For Alex to decide
- Nothing new. Still open: 53 before the next grow run, drop DEIMv2 (01-01); 51 first, then 47 and 48 (12-30, 12-23, 12-24), then 50 (12-26); more gold photos, wider grow limits and task 44 sooner (12-31); task 46 sooner (12-22);
  licence of the metres model before selling (12-26); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13) and as a third column in the task 40 report (12-16); a newer Qwen in the comparison (12-20); stricter promotion rule after
  task 44 (12-19).

### Sources
- Repo (#123 branch at 68bc041): `pi/record.py`, `pi/recognise.py`, `claudeknows/frames.py` (`blur_score`, `BEST_OF`), `hardware/README.md`.
- Camera software, code read: https://github.com/raspberrypi/libcamera (`src/ipa/rpi/common/ipa_base.cpp` `applyFrameDurations`, `src/libcamera/control_ids_core.yaml`, `src/ipa/rpi/pisp/data/imx708_wide.json`,
  `src/ipa/rpi/controller/rpi/af.cpp`); https://github.com/raspberrypi/picamera2 (`picamera2/picamera2.py`); camera driver: https://github.com/raspberrypi/linux/blob/rpi-6.12.y/drivers/media/i2c/imx708.c
- arxiv.org could not be opened from this session; papers are judged from search results, not read in full.
- Statues, unknown ones: https://arxiv.org/abs/2611.27490 ; H2-DETR: https://arxiv.org/abs/2612.14489
- RF-DETR releases (page partly read): https://github.com/roboflow/rf-detr/releases ; RePDepth page read: https://github.com/Kai-Yin-UoA/RePDepth

## 2027-01-01

**Summary.** PR #121 (research 12-31) is open, so I started from it; `main` has nothing newer. I checked how `grow.py` uses the original practice photos, which task 52 makes available for the first time.
**Three faults: two reproduced with the real code, one read from it.** Small unlabelled bottles and shoes are taught as "nothing here", a new thing's strict cut-off never goes away, and named things visible in
the old photos are taught as background. One new task (**53**) fixes all three. It also corrects my own note of 12-14. No new detector or metres model worth switching to was found.

### Recommendations

**1. Use the original practice photos correctly (new task 53).**
- Fault A, lost ignore list (reproduced): task 29s lists small or grouped bottles and shoes that have no box, so they can be painted over. `pick_replay` passes on only the boxes. In a made-up saved set, 16 ignore boxes on
  8 photos went in and 0 came out, and the same photo was trained on differently from the main recipe with painting on. By 29s's count, 47% of the shoe photos have such small shoes. An older saved
  set without the list is also never given one here; only the learning loop does that.
- How much A matters: probably little by itself. Painting is off by default in the main recipe, so the current detector may have learned from the same unpainted shoes. This is not an explanation for the keys drop of 12-30
  (that run had no practice photos at all, and the lists are for bottles and shoes).
- Fault B, the strict cut-off sticks (reproduced): a new thing that scores under 30% on its held-back day is only reported at 90% certainty or more. I ran the real `grow` three times with set scores of 10%, 90% and 90%: the cut-off
  stayed 0.9 each time, and the log kept saying "not reliable yet". So a thing that starts badly and is then learned well would stay nearly invisible, also on the Pi (`export_pi` copies the cut-offs).
- Fault C, named things in old photos (from reading the code, size unknown): the original photos have boxes for bottle, keys and shoes only. On 12-14 I wrote that they "hold no new things, so nothing is mislabelled".
  **That was wrong:** the set includes Alex's own videos, filmed in the same rooms as his named things. The new photos say "this is a lamp", the old ones "nothing here". The paper on Augmented Box Replay (ICCV 2023) describes exactly
  this and calls it "foreground shift". It would hurt the new things, not keys.
- How common is C? In Open Images' validation list, only 2% of bottle photos (207) and 3% of footwear photos (1,907) have a box for any of 15 household things I picked (mug, lamp, chair, table...). That is a lower bound, because
  Open Images does not box everything visible. Alex's own videos are likely worse, and keys photos lean on them, but I cannot see those. The new log line will count it.
- Why paint and not label: OWLv2 finds "a lamp", not "Alex's lamp". A wrong painted patch costs little; a wrong label teaches a mistake.
- Expected gain: B is certain when it applies; A and C are modest, and no accuracy number is promised. Effort: ~90 lines + tests. Risk: low (the gold check is unchanged). Cost: one OWLv2 pass over 100-600 photos, likely minutes on a
  Colab GPU, not measured. Licence: own code; OWLv2 is Apache-2.0 and already used.
- Limits: tiny generated photos and set scores, no real training. I did not measure how much accuracy A or C costs. The fix is not built.
- How: see task 53.

### Considered but not recommended
- **Storing only cut-out objects instead of whole old photos (Augmented Box Replay):** avoids fault C by pasting old objects into new photos. Whole photos keep the real surroundings, and we have room for them. I did not find its licence.
- **Practising only the last, naming part of the detector (arXiv 2502.05540, 2025):** reports that in this type of detector (Faster R-CNN) forgetting sits mostly in the part that names the object, not the part that places the box. Worth a small
  experiment if keys still drop with real practice photos; not before.
- **Order of learning (arXiv 2612.37957, Dec 2026):** a search summary says the order in which a detector sees new places can matter as much as the method. Alex names things as they come, so nothing to change.
- **Small metres models:** nothing new since RePDepth (12-27), which still shows no downloadable weights.
- **RF-DETR 1.14.3 (30 Dec):** still the newest; nothing to change.
- **DEIMv2, licence warning:** its page says "DEIMv2 License" and asks commercial users to get in touch, and one overview says commercial use is not allowed. Earlier notes listed it as an open option; treat it as **not** cleared for commercial use. I could not
  open the licence text itself.

### For Alex to decide
- **Do 53 before the next grow run?** I would: it is small. Without an answer the dev routine keeps the roadmap order.
- **Drop DEIMv2 from the list of possible future detectors?** I would, because of its licence. RF-DETR (Nano to Large) and D-FINE remain.
- Still open: 51 first, then 47 and 48 (12-30, 12-23, 12-24), then 50 (12-26); more gold photos, wider grow limits and task 44 sooner (12-31); task 46 sooner (12-22); licence of the metres model before selling (12-26); Sparrow for the Pi
  (12-24); SigLIP 2 for naming (12-13) and as a third column in task 40 (12-16); a newer Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#121 branch, code as in `main` at 304c1e6): `claudeknows/grow.py` (`pick_replay`, `original_photos`, `det_samples`, `grow`), `claudeknows/loop.py` (`ensure_ignore_boxes`), `claudeknows/detection_data.py` (`paint_mask`), `claudeknows/owlquery.py` (`owl_forward`).
- Open Images validation boxes: https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv
- arxiv.org could not be opened from this session; papers are judged from search results, not read in full.
- Augmented Box Replay: https://arxiv.org/abs/2307.12427 ; where forgetting sits: https://arxiv.org/abs/2502.05540 ; order of learning: https://arxiv.org/abs/2612.37957
- RePDepth page read again: https://github.com/Kai-Yin-UoA/RePDepth
- RF-DETR releases (page partly read): https://github.com/roboflow/rf-detr/releases
- DEIMv2 page read: https://github.com/Intellindust-AI-Lab/DEIMv2 ; licence overview (search result): https://robotinaction.tech/model-licenses.html

## 2026-12-31

**Summary.** No pull requests are open, so I started from `main` (everything up to #120 is merged). Yesterday brought the first real grow result: the new model was refused because
keys fell from 36.7% to 31.4% on the gold set. Task 52 fixes one likely cause (no original photos to practise on). I checked the other half: **can a gold set of 31 photos tell a 5-point
drop from luck? No.** In simulation, a new model that is exactly as good as the old one is refused about half to two thirds of the time. The check does catch large forgetting.
I also found that small losses can add up unnoticed over several grow runs. **Task 44 gets one extra part (report only).** No new detector or metres model worth switching to was found.

### Recommendations

**1. Say how sure the gold check is, and watch for a slow slide (extra part (d2) in task 44, report only).**
- Finding 1, the limits are smaller than the luck. I made pairs of made-up models and ran the real `average_precision` and `should_promote` on them. 31 photos in groups of 5 look-alikes, scores tuned
  to be near the real keys score (keys about 41%; bottle 70% and shoes 59% are guesses). "Refused" is today's rule (3 points overall, 5 per object); the range covers three assumptions about how alike the two models' mistakes are:

  | True change in keys | Refused, 31 photos | Refused, about 60 photos |
  | --- | --- | --- |
  | none (equally good) | 45-68% | 28-60% |
  | 5 points worse | 66-77% | 61-73% |
  | 11 points worse | 85-86% | 89-92% |
  | 16 points worse | 92-97% | 97-99% |

  With 120 photos (middle assumption only) equally good models were still refused 30% of the time. For keys alone, a drop of 5.2 points or more appeared in 18-29% of the equally good pairs.
- What this means for yesterday: the drop may be real (there were 0 practice photos, a known cause of forgetting) or luck; the score alone cannot say. And if the next run, with task 52, is refused by a
  few points, that does **not** prove task 52 failed.
- Finding 2, slow slide: a new version is compared only with the version before it. Six runs that each lose 4.5 points on keys all pass the real `should_promote`: 36.7% -> 9.7%. Compared with
  the first model, the second run would already be refused. Nothing has slid yet: no grow version has been accepted.
- Finding 3, from reading the code: once `my_things.pt` exists, grow always continues from it, so later improvements of `detector.pt` by the learning loop never reach it. The new report line would show this.
- How: see task 44, part (d2). It uses functions that already exist (`paired_differences`, `verdict`). The learning loop's own check (`decide`) already uses ranges and is not touched.
- Evidence outside our code: 2026 detection papers use the same method, resampling whole clips instead of single photos because neighbouring photos are nearly identical, and warn that this does not include
  luck in the training itself.
- Expected gain: none in accuracy; it avoids wrong conclusions from a single number. Effort: ~50 lines + tests on top of task 44. Risk: very low. Licence: own code. Cost: one or two extra passes over 31 photos.
- Limits: made-up models, not Alex's. I do not know how many keys are in the gold photos or how many videos they come from; with fewer videos the luck is larger. The range itself is rough with so few videos.
  I tested the faults, not the new report, which is not built.

### Considered but not recommended
- **Wider limits (tested, see "For Alex to decide"):** they refuse fewer good models but let more forgetting through. More gold photos improve both.
- **Blending old and new weights (WiSE-OD, WACV 2026):** mixes the model before and after training; reported to make detectors, Faster R-CNN included, hold up better on unusual pictures. A cheap idea against
  forgetting, but its code page shows no licence and says the code is not out yet. The averaging itself is simple to write ourselves, except for the new objects' rows. Wait for a grow run with real practice photos first.
- **DuET (2025):** merges models that learned different objects without old photos. Built for YOLO11 (AGPL) and RT-DETR; we have the old photos, so practising on them is simpler.
- **Practice photos on small devices (indoor drones, Feb 2026):** methods became about equal once a quarter to half of the old photos were replayed. We replay 100-600, so if keys still drop with task 52, a larger share is the first thing to try.
- **"Silent failures" in a small continual detector (Apr 2026, revised 26 Dec):** the authors traced much of their problem to three code faults and an unfair test, not to forgetting. A useful warning for reading our own scores.
- **RF-DETR 1.14.3 (30 Dec):** bug fixes only. **easydetect 0.8.7 (6 Dec):** a wrapper around D-FINE, not a new model.
- **Metres models:** still no new small one with a clear permissive licence. MonoManiac (Dec 2026) turned up; I did not check its size or licence.

### For Alex to decide
- **Should grow's limits be wider?** Same simulation, 31 photos: at 5 points overall / 10 per object, equally good models are refused 13-43% of the time (now 45-68%), but a real 16-point loss on keys is caught
  78-80% of the time (now 92-96%). I would leave the limits alone for now and add gold photos when convenient: about 5 more short videos in new places, checked as a second batch next to the first, which stays
  unchanged. That needs a small new task; say yes and I will plan it.
- **Do task 44 sooner?** Useful before judging the next grow runs. I would still do 51, 47 and 48 first, as already suggested.
- Still open: 51 first, then 47 and 48 (12-30, 12-23, 12-24), then 50 (12-26); task 46 sooner (12-22); licence of the metres model before selling (12-26); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13) and
  as a third column in task 40 (12-16); a newer Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19). "Wait with grow until 49" is settled: 49 is done.

### Sources
- Repo (`main` at 304c1e6): `claudeknows/grow.py` (`grow`, `should_promote`, `score`), `claudeknows/detector.py` (`average_precision`, `paired_differences`), `claudeknows/retrain.py` (`decide`), PR #120 (the real keys scores).
- arxiv.org could not be opened from this session; papers are judged from search results, not read in full.
- Resampling whole clips: https://arxiv.org/abs/2612.03070 ; paired ranges on a small detection test: https://arxiv.org/abs/2609.29663 ; training luck is separate: https://arxiv.org/abs/2607.19535
- WiSE-OD: https://arxiv.org/abs/2507.18925 ; code page read: https://github.com/heitorrapela/wiseod ; DuET: https://arxiv.org/abs/2506.21260
- Indoor drones: https://arxiv.org/abs/2602.13440 ; silent failures: https://arxiv.org/abs/2604.09576 ; MonoManiac: https://arxiv.org/abs/2612.11021
- RF-DETR releases (page partly read): https://github.com/roboflow/rf-detr/releases ; easydetect: https://pypi.org/project/easydetect/0.8.7/

## 2026-12-30

**Summary.** Fifteen pull requests are open. I started from #116 (research 12-29), which contains all the others. I re-checked **task 41** (link sightings in
neighbouring photos) and found that its main assumption is wrong: "an object barely moves between neighbouring photos". Our photos are half a second to a second apart,
and when the *phone* moves, everything in the picture moves. **The same assumption is already in the finished learning loop** (`selflabel.steady`, task 26, and the
question grouping, task 29c). In a simulated walk the loop therefore throws away most correct labels. One new task (**51**) fixes it, and **task 41 is corrected** to
use the same fix. No new detector or metres model worth switching to was found.

### Recommendations

**1. Allow for camera movement in the learning loop (new task 51).**
- What: before comparing boxes in two photos, work out how the whole picture shifted (match small details, "ORB features", between them; fit one transformation) and move the box along.
  Trackers call this camera motion compensation; BoT-SORT made it popular.
- Test: I drew a simple 3D room (furniture, 25 objects) and "walked" a phone camera through it at 2 photos per second, then ran the **real** `label_walk` code with two nearly perfect
  labellers. 3 walks of 25 seconds per row:

  | Camera | Photos used for training, today | With the fix | Correct-looking boxes kept, today -> fix |
  | --- | --- | --- | --- |
  | almost still | 39% | 81% | 266 -> 407 |
  | walking round, aimed at an object | 5% | 56% | 184 -> 632 |
  | turning slowly (about 10 degrees/s) | 1% | 49% | 42 -> 468 |
  | turning normally (about 20 degrees/s) | 3% | 39% | 15 -> 363 |

  With added blur and noise: 0-5% -> 39-56% for the three moving cases. With bare walls as well: 0-8% -> 21-56% (still: 30% -> 62%).
- Small (far) objects suffer most. In a separate run of `steady` alone, 2-8% of correct small boxes passed while moving, 78-93% with the fix. So today's rule favours big objects filmed standing still, the
  opposite of "near or far, any angle".
- Does it still stop mistakes? False boxes appearing in one photo only passed 0-2% of the time with the fix (0% today). **But** a mistake both labellers repeat at the same spot was often
  removed by accident while moving, and will now pass, as it already does when the camera is still. The two-labeller rule, the 3 spot checks per walk and the gold set remain the guards.
- At very fast turning (about 40 degrees/s) only 47% of correct boxes passed; the best possible was 58%, because objects leave the picture.
- Expected gain: many more usable training photos from the same walks, and more varied ones; fewer pointless questions. No accuracy number promised. Effort: ~150 lines + tests. Cost: ~0.1 s per
  photo on a CPU. Risk: low to medium. Licence: OpenCV Apache-2.0, already installed; own code, nothing copied from BoT-SORT.
- Limits: a drawn room, not real footage; labellers more reliable than real ones; nothing moves in the room but the camera. The numbers on Alex's walks will differ. I tried a throwaway version; the task is
  not built. The new log line shows the true effect.
- How: see task 51.

**2. Correct the plan for task 41.**
- Same room, 1 photo per second, as the open-world notebook does. Share of true "same object in the next photo" pairs found by position (IoU >= 0.2), before the look-alike check:

  | Camera | Old plan | With movement |
  | --- | --- | --- |
  | almost still | 40% | 100% |
  | walking round an object | 27-30% | 97% |
  | turning slowly / normally / fast | 8% / 2-3% / 2% | 98% / 91-93% / 73% |

  While moving, 38-93% of the old plan's position matches were with the wrong object (0-4% with movement). The look-alike check would stop many of those, but not two similar things side by side.
- Effect on grouping, with made-up fingerprints that change with the viewing angle, 112 real objects: today 127-136 groups, old plan 121-128, corrected plan 116-123. No wrong merges in any. So a modest gain,
  which is why 51 comes first.
- How: see task 41. It now needs 51's `motion.py`. The leftover mention of `_id_vec` (dropped on 12-29) is removed.

### Considered but not recommended
- **Low-frame-rate trackers (SORT-LFR, Jan 2026; StableTrack; Ultralytics Tracker, Dec 2026):** they confirm that plain overlap fails when photos are far apart in time. Full trackers are more than we need; Ultralytics' code is usually AGPL-3.0, so check before any use.
- **Taking more photos per second instead:** overlap would improve, but OWLv2 would run many times more often on free Colab.
- **RF-DETR 1.14.2 (28 Dec):** still the newest; nothing to change.
- **NTIRE 2026 few-shot detection challenge:** the search summary describes teams adding generated pictures and repeated self-labelling. Generated pictures need large models; self-labelling is what 51 repairs.
- **FARM (robot memory, updated 28 Dec 2026):** stores several cut-outs from different angles per object, not one average. Supports keeping varied views (task 41). Judged from a search summary only.
- **Werea-2-Depth (indoor metres model):** CC BY-NC 4.0, non-commercial.
- **Small metres models:** still nothing new with a clear permissive licence.

### For Alex to decide
- **Do task 51 first, before 39?** I would: it affects every walk the learning loop uses. Then 47 and 48 (distance fixes). Without an answer the dev routine keeps the roadmap order.
- Still open: 47 and 48 before 39 (12-23, 12-24), then 50 (12-26); wait with the first real grow run until 49 (12-25), and preferably 39; task 46 sooner (12-22); licence of the metres model
  before selling (12-26); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13) and as a third column in task 40 (12-16); a newer Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#116 branch): `claudeknows/selflabel.py` (`steady`, `link_tracks`, `label_walk`), `claudeknows/discover.py` (`group_sightings`), `claudeknows/walks.py` (`drop_near_duplicates`),
  `claudeknows/loop.py` (`run_loop`), `notebooks/daily_discovery.ipynb`.
- Papers are judged from search results, not read in full.
- Camera motion compensation, BoT-SORT: https://arxiv.org/abs/2206.14651 ; overlap fails at low sampling rates, UCMCTrack: https://arxiv.org/abs/2312.08952
- Low frame rate: https://ieeexplore.ieee.org/document/11329201/ ; https://arxiv.org/abs/2511.20418 ; https://arxiv.org/abs/2612.14102
- Self-training a detector from video with a tracker: https://arxiv.org/abs/1904.07305 ; separating camera from object movement for pseudo-labels, MoDA: https://arxiv.org/abs/2309.11711
- NTIRE 2026: https://arxiv.org/abs/2604.11998 ; FARM: https://arxiv.org/abs/2606.15476 ; Werea-2-Depth: https://huggingface.co/GoktugD/Werea-2-Depth
- RF-DETR releases (page partly read): https://github.com/roboflow/rf-detr/releases

## 2026-12-29

**Summary.** Fourteen pull requests are open. I started from #115 (dev routine, 12-28), which contains all the others. Task 38 is done there; 39 is next and
40-50 wait, so I add **no new task**. I re-checked 38 (12-27) and 39 (12-28) earlier; today it was **task 40** (does a second "same thing" fingerprint
recognise Alex's things better?). Its comparison would have been unfair to the current model, and it stored data we do not need. **Task 40 is corrected**
and becomes simpler. No new detector or metres model worth switching to was found.

### Recommendations

**1. Correct the plan for task 40 before it is built.**
- Fault 1, an unfair test. The plan scored only things Alex answered in the quiz. But the quiz leaves out what SigLIP (today's fingerprint) recognises with
  confidence, so SigLIP would be judged mostly on its hard cases. I ran the real `process_objects` and `answer` code on made-up fingerprints where the new model
  is **exactly as good** as SigLIP (30 named things, 10 junk things, 40 repeats per row):

  | Made-up case, both equally good | Old plan: new model "wins" by 5+ points | Old plan: SigLIP "wins" by 5+ | New plan, sign test: new model / SigLIP called better |
  | --- | --- | --- | --- |
  | look-alike things, 12 walks, steady views | 55% | 3% | 0% / 5% |
  | look-alike things, 12 walks, changing views | 63% | 5% | 3% / 3% |
  | look-alike things, 6 walks, steady views | 33% | 0% | 0% / 0% |
  | easier to tell apart, 12 walks, steady views | 0% | 0% | 0% / 0% |

  So with look-alike things, the 12-16 rule "switch at 5+ points" could have recommended a pointless switch in 33-63% of these runs. Three milder cases gave 0-38%.
- Fault 2, too small a sample for that rule: with 50 answers, 5 points is 2 or 3 answers. The new plan uses a sign test on the cases where only one of the two is right.
- Fault 3, stored data that is not needed. My 12-16 note said nothing could be measured later. That was wrong: `memory.json` keeps up to 8 photos and boxes per named
  thing per walk. Both fingerprints can be computed from those, so there is no waiting period and `memory.py` (also changed by tasks 39 and 50) stays untouched.
- What really is lost today: which photos belonged to something Alex ignored. The new plan keeps that link in `answers.jsonl`.
- Also: the old plan counted all ignored things as one "owner", so two different bits of junk matching each other counted as right. The new one scores named things only.
- What I expected but did not find: things answered only once are not the main cause (0-33% of answers in these tests, and they lower both scores equally).
- Can the new test see a real difference? When the new model was made clearly better (97-98% right against 88%), it said so in 50-80% of runs with about 96 usable items,
  and in 53% with about 40 (98% against 83%; the real report stays silent below 50). Otherwise it says "too close to call", which is the safe answer. A small real gain can go unnoticed.
- Remaining limits: photos counted without asking can carry a wrong name (7-8% in the look-alike tests), which slightly favours SigLIP; ignored things are not scored; real
  fingerprints behave differently from made-up ones. The new counting method was simulated, the full plan was not built.
- Why DINOv2 is still worth comparing: published results disagree by kind of object. Statues (Nov 2026): DINOv3 94.4%, DINOv2 93.1%, CLIP 82.9%. Industrial parts (CVPR 2026 workshop): SigLIP 2 97.7,
  DINOv3 97.6, DINOv2 96.7, nearly equal. Wine labels: SigLIP 2 far ahead (12-16).
- Expected gain: none directly; it gives an honest answer before any switch. Effort: ~120 lines + tests. Risk: low (report only). Cost: one small extra model on a free Colab GPU. Licence: DINOv2
  small, code and weights Apache-2.0.
- How: see task 40.

### Considered but not recommended
- **Depth Pro 2 (Apple, arXiv 2611.26603):** gives metres, comes in a small size (24M parameters) and can estimate the lens from the picture. **Weights are for non-commercial research only**, so not for this project.
- **DepthART (Jul 2026):** very small depth models with good reported scores. I could not find an official code page or licence, and only relative (near/far) weights showed up. Watch.
- **Everyday-object re-identification, "HyperReID" (Dec 2026):** the paper I could not read yesterday. From search results only: even its trained SigLIP 2 model puts the right object first in just 42.5% of cases on its own hard
  benchmark (300 things, 21 kinds). I found no code or licence. It supports keeping Alex's checks (task 39).
- **Object size in the picture matters more than sharpness when matching (Oct 2026, arXiv 2610.11489):** mostly solved here, because we compare cut-outs, not whole photos.
- **DINOv3:** slightly ahead of DINOv2 on statues, but under Meta's own licence with extra terms, not a standard open one. DINOv2 first.
- **RF-DETR 1.14.2 (28 Dec):** bug fixes, including continuing an interrupted training run. No reason to change Alex's detector.
- **Metres models:** still no small one with a clear permissive licence and better published results than ours.

### For Alex to decide
- Nothing new. Still open: do 47 and 48 before 39 (12-23, 12-24; the dev routine asks the same in #115), then 50 (12-26); wait with the first real grow run until 49 (12-25), and preferably 39;
  task 46 sooner (12-22); licence of the metres model before selling (12-26); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13) and as a third column in task 40 (12-16); a newer Qwen in the
  comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#115 branch at 21a95a4): `claudeknows/daily.py` (`process_objects`, `answer`, `_keep_frames`), `claudeknows/memory.py`, `claudeknows/discover.py`, `notebooks/daily_discovery.ipynb`.
- arxiv.org could not be opened from this session; papers are judged from search results, not read in full.
- Statues: https://arxiv.org/abs/2611.27490 ; industrial parts: https://openaccess.thecvf.com/content/CVPR2026W/FGVC13/papers/Liu_Efficient_Fine-grained_Image_Retrieval_with_Vision_Foundation_Models_for_Industrial_CVPRW_2026_paper.pdf
- HyperReID: https://arxiv.org/abs/2612.09282 ; object size in the picture: https://arxiv.org/abs/2610.11489
- Depth Pro 2 (README read): https://github.com/apple-aiml-research/ml-depth-pro-2 ; https://arxiv.org/abs/2611.26603 ; DepthART: https://arxiv.org/abs/2607.17099
- DINOv3 licence: https://ai.meta.com/resources/models-and-libraries/dinov3-license ; RF-DETR releases (page partly read): https://github.com/roboflow/rf-detr/releases

## 2026-12-28

**Summary.** Twelve pull requests are open. I started from #111 (research 12-27), which contains #102 to #108. The other four (#109, #110, #112, #113: chat pages
and language-model notebooks) are separate and not included. Tasks 38-50 are still waiting, so I add **no new task**. Yesterday I
re-checked task 38; today I tested the next one, **task 39** (when may the quiz count a thing without asking?), against the real code. The main
idea holds, but its safety check would almost never have worked. **Task 39 is corrected.** No new detector or metres model worth switching to was found.

### Recommendations

**1. Correct the plan for task 39 before it is built.**
- Fault 1, the check comes too late. The plan asked about 1 in 10 automatic sightings and blocked a thing only after 5 checks. But a walk gives up to 8 photos per
  thing, so a named thing reaches the 30 photos needed for training after **4 walks**: one answered and 3 automatic. Five checks are impossible by then.

  | Calculated or simulated, one automatic sighting per walk | Old plan | New plan |
  | --- | --- | --- |
  | things that reach training with no check at all | 73% | 0% (held back until 2 checks) |
  | walks until 5 checks (middle case) | 47 | not needed |
  | at least one mistake caught, if 30% of automatic sightings are wrong | 9% | 52% |
  | same, if 50% are wrong | 14% | 77% |
  | extra questions per thing before training | 0.3 | about 2.6 |

  The 30% and 50% are examples, not measurements of Alex's things. The new column assumes there is room in the quiz for each check.
- Fault 2, counted twice: the plan stored the sighting first and asked afterwards. A "yes" goes through the normal `answer()`, which stores it again: 8 photos became 16.
  The new plan stores nothing until Alex answers, so nothing has to be undone after a "no" either.
- Fault 3, a missed "no": tapping "It's cup" on "Is this your mug?" is sent as kind `yes` with the name cup. The old plan listed only a typed name as a "no".
- Fault 4, ignoring has no such rule. After one "not a thing" on something that looks like the mug, **24%** of later mug views were dropped without a question
  in a made-up test (views about 0.90 similar to each other). With "ask when the mug is nearly as close" it was 0 of 500, and the ignored thing itself was still skipped 500 of 500 times.
- Fault 5, two names for one thing ("mug", "coffee mug"): the clear-winner rule would then ask **every** time (1000 of 1000). The new plan lets Alex say they are the same.
- Also found: `guess_accuracy` gives the guesser credit for "Is this your mug?" questions, where the memory put the name first. In a test the guesser said "cup",
  the answer was "mug", and it counted as right. The printed "first guess was right" figure is therefore too high whenever such questions were answered.
- Evidence outside our code: comparing the best match with the best match of a *different* thing is an established open-set method (nearest neighbour
  distance ratio). I found no 2026 study comparing it with a plain cut-off for household objects. ATLAS (NeurIPS 2026) supports spending human checks where uncertainty and influence are
  largest rather than evenly; my rule is a much simpler version, not their method.
- Expected gain: fewer wrong photos in training for Alex's own things. No accuracy number promised. Cost: about 2 extra questions per new thing, at most 5 per walk. Effort: ~120 lines
  + tests, no new dependency. Risk: low to medium. The 0.04 margin is my choice and may ask too often; `sim` and `margin` are now logged so it can be tuned. Licence: own code.
- Limits: made-up fingerprints; real SigLIP ones behave differently. I tried the "store after the answer" and "ignore must win clearly" parts in a throwaway script; the full plan is not built.
- How: see task 39.

### Considered but not recommended
- **RF-DETR 1.14 (23 and 26 Dec):** faster training options, non-square photos, and test-time averaging over three views, much like our task 23g. No licence change in the release notes I read; its smallest and largest sizes are under a separate
  paid-use licence. Not a reason to change Alex's detector.
- **Sparrow 1.3.0 (Apache-2.0):** its page now has desktop CPU and phone timings, but still none for a Raspberry Pi. Same conclusion as 12-24.
- **Everyday-object re-identification in video (Dec 2026, arXiv 2612.09282):** exactly our "is this the same mug?" question, but I could see only its reference list. Worth another look.
- **object-reid-64 (MIT code):** combines DINO and SigLIP 2 fingerprints into 64 bytes. Our memory is small already, but it supports trying the *average* of two fingerprints, which task 40 measures.
- **Kitchen object re-identification (May 2026):** best score 0.46 mAP by combining several large models. A reminder that "same object" is hard, so asking Alex stays important.
- **Metres models:** still no small one with a clear permissive licence. Depth Anything 3 Metric remains Large only.

### For Alex to decide
- Nothing new. Still open: do 47 and 48 sooner (12-23, 12-24), then 50 (12-26); wait with the first real grow run until 49 (12-25), and preferably 39; task 46 sooner (12-22);
  licence of the metres model before selling (12-26); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13); a newer Qwen in the comparison
  (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#111 branch at e67d609): `claudeknows/daily.py` (`process_objects`, `answer`, `guess_accuracy`), `claudeknows/memory.py` (`recognise`, `add`, `ignore`),
  `claudeknows/grow.py` (`ready_objects`), `notebooks/daily_discovery.ipynb`, `web/quiz.html`.
- arxiv.org could not be opened from this session; papers are judged from search results, not read in full.
- Nearest neighbour distance ratio for open sets: https://typeset.io/pdf/nearest-neighbors-distance-ratio-open-set-classifier-3rhpog13zq.pdf
- ATLAS: https://neurips.cc/virtual/2026/172192 ; https://arxiv.org/abs/2610.33262
- RF-DETR releases (page partly read): https://github.com/roboflow/rf-detr/releases ; Sparrow (page read): https://github.com/Solenvo/sparrow
- Everyday-object re-identification: https://arxiv.org/abs/2612.09282 ; kitchen study: https://arxiv.org/abs/2605.26383
- object-reid-64 (page read): https://github.com/priyamdalwadi/object-reid-64
- Depth benchmark: https://arxiv.org/abs/2610.27199

## 2026-12-27

**Summary.** Nine pull requests are open. I started from #108 (research 12-26), which contains #102 to #107. The two newer ones, #109 (chat page) and
#110 (look inside Qwen), are separate and only add new files. Thirteen tasks (38-50) wait for the dev routine, so I add **no new
task** and instead re-checked the next one in line, **task 38** (teach new things with the main training recipe), against the code as it
is after task 37. My 12-15 plan had four faults, one of them my own bad advice about testing. **Task 38 is corrected.** No new detector or
metres model worth switching to was found.

### Recommendations

**1. Correct the plan for task 38 before it is built.**
- Fault 1, the test would flatter itself: I had said to use the new things' held-back day to choose the best training round. The same photos then
  give the score shown to Alex, and that score decides whether a new thing gets a strict cut-off. Simulated with our real `average_precision`,
  12 rounds of identical true quality:

  | Held-back photos | Score of one round | Score of the "best of 12" |
  | --- | --- | --- |
  | 8 | 0.56 | 0.82 |
  | 16 | 0.55 | 0.75 |

  This is the worst case (every round's luck independent). Real rounds resemble each other, so the real effect is smaller.
- Fault 2, last week's run comes back: the plan keeps the resume file after a finished run. The file's settings do not say which photos or objects it
  was made with. I ran `train_detector` twice with different photos of the same number: the second run trained **zero rounds** and returned exactly
  the first run's model. With a different number of photos it would start fresh, so this would strike only sometimes.
- Fault 3, crash and blind spot: `predict_samples` has no class list. With a fourth object it stops with `IndexError`, and `mean_ap` averages only
  the three originals (a perfect "mug" finder scores "None"). Both reproduced.
- Fault 4, written before task 37: the plan did not mention the painted-over "unsure" spots, so following it literally would drop them.
- Smaller point, from arithmetic: 30 new + 100 original photos in batches of 4 is ~33 steps per round, ~400 in 12 rounds. The main recipe's 200
  warm-up steps would be half the training. The task now says at most 10%.
- The new plan: no validation photos, a fixed number of rounds with the learning rate falling to near zero, keep the last round. The held-back day stays a
  pure test; the gold set still guards bottles, keys and shoes. Why not hold back a third group? With ~30 photos on 2 days, one day is already the
  test, and the other day's photos look too alike to judge by.
- What this gives up: early stopping, so a run always takes all its rounds and could overfit slightly. Today's code has the same limit. Revisit when things have 3+ days.
- Evidence outside our code: a 2026 paper reviewing a gesture-recognition study makes the same point about picking the best round on test photos. For forgetting,
  an ICML 2025 paper on our detector type (Faster R-CNN) finds it sits mostly in the final naming layer, not the box-drawing part. That supports task 37's
  replay of real labelled photos; it does not call for more work now.
- Expected gain: honest scores for Alex's own things and no silent repeat of an old model. No accuracy gain promised. Effort: about the same as before.
  Risk: low. Licence: own code. I tested the faults, not the new plan, which is not built yet.
- How: see task 38. Task 49 is still best done before the first real grow run.

### Considered but not recommended
- **NSGP-RePRE (ICML 2025, code public):** stores "typical" features per object against forgetting. No licence stated on its page, and it needs old versions of
  PyTorch and MMDetection.
- **NoIn-Det / COVD (NeurIPS 2026):** adds new concepts to an open-vocabulary detector without replaying old photos. Close to our
  idea, but I could not confirm public code or a licence, and it is far heavier than our detector.
- **RePDepth (Dec 2026, MIT code):** a metres model with only 2-6.5M parameters. Trained on NYUv2 (indoor) and KITTI (driving); I could not
  confirm released weights, and those datasets' own terms need checking. Interesting for the Pi later.
- **ECAD (Aug 2026):** finding "things" beyond typical objects. I found no code or licence.
- **New detectors:** no December release of RF-DETR, D-FINE or DEIM turned up in the searches.

### For Alex to decide
- Nothing new. Still open: do 47 and 48 sooner (12-23, 12-24), then 50 (12-26); wait with the first real grow run until 49 (12-25); task 46 sooner (12-22);
  licence of the metres model before selling (12-26); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13); a newer Qwen in the comparison
  (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#108 branch at 318c61b): `claudeknows/grow.py` (`grow`, `train`, `split_frames`, `score`), `claudeknows/detector.py` (`train_detector`,
  `predict_samples`, `mean_ap`, `detect`), `claudeknows/detection_data.py` (`DetectionDataset`, `paint_mask`).
- arxiv.org could not be opened from this session; papers are judged from search results, not read in full.
- Choosing the best round on test photos: https://arxiv.org/abs/2604.14161
- Where forgetting sits in Faster R-CNN: https://arxiv.org/abs/2502.05540 ; code (page read): https://github.com/fanrena/NSGP-RePRE
- COVD: https://arxiv.org/abs/2605.27116 ; ECAD: https://arxiv.org/abs/2608.06841
- RePDepth: https://arxiv.org/abs/2612.10082 ; repo page read: https://github.com/Kai-Yin-UoA/RePDepth

## 2026-12-26

**Summary.** Six pull requests are open. The newest, #107 (dev 12-25, task 37), already contains #102 to #106, so I started from it.
Tasks 38-49 still wait for the dev routine, so today is **one small task (50)**. I looked at how the object memory decides what to keep,
and found that **it forgets things Alex has already answered**: only the newest 60 "not a thing / don't care" answers are kept, for
everything together. At up to 40 questions per run that limit can be reached in two sessions, and then the quiz starts asking
the same things again. No new permissively licensed detector or small metres model was found. One more source says the exact depth
model we use for metres is **non-commercial**; see "For Alex to decide".

### Recommendations

**1. Never forget Alex's answers (new task 50).**
- Fault 1, ignored things: `memory._add_vecs` keeps `MAX_VIEWS = 60` fingerprints per owner, dropping the oldest. That is sensible for one
  mug, but all ignored things share the single owner `#ignore`, and each is stored once. The 61st ignored thing deletes the first.
- Fault 2, named things: every automatic "that is your mug" sighting also adds a fingerprint. After enough of them, the views Alex
  confirmed are pushed out by near-copies of one view, so the mug seen from another side becomes a question again.
- Measured with the real `process_objects`, `answer` and `ObjectMemory` on made-up fingerprints, and with a throwaway version of the fix:

  | Case | Today | With the fix |
  | --- | --- | --- |
  | the same 100 junk things in view every day, all answered "not a thing": questions on days 1-6 | 40, 40, 40, 40, 40, 40 | 40, 40, 20, 0, 0, 0 |
  | 5 different confirmed views of a mug, then 80 automatic sightings of one of them: confirmed views still recognised | 1 of 5 | 5 of 5 |

- Limits: the first row is a hard case (the same things always in view, made-up fingerprints that are never confused). In real walks the
  repeats will be fewer. I cannot see Alex's memory folder, so I do not know whether 60 has been passed yet; task 50 prints it.
- Evidence outside our code: this is the "sliding window or growing window" choice in systems that update a stored fingerprint by
  themselves (biometrics). Work there warns that automatic updates can pull the reference away from the real owner, and proposes
  keeping the original confirmed part separately (Giot and Rosenberger, 2012). DualMem (May 2026) reports that a memory of
  background-like things removed 45-66% of false "unknown object" finds, which supports keeping the ignore list whole.
- Expected gain: fewer repeat questions, which saves Alex's time directly; steadier recognition of named things. No accuracy number promised.
- Effort: ~50 lines + tests, no new dependency. Licence: own code. Risk: low to medium. A longer ignore list can also hide something new
  that happens to look like an old ignored thing (skipped at 0.85 similarity, without a question). That risk exists today; the task
  counts these close calls so the cut-off can be judged later.
- Fingerprints already dropped cannot be recovered: the answers log does not store them. Those things are asked about one more time.
- How: see task 50. It does not depend on 38-49. If 39 or 40 is built first, the new columns must be trimmed together.

### Considered but not recommended
- **Choosing the most varied 60 views instead of the newest (herding, k-center):** a small public comparison on image classification finds "typical"
  examples beat random ones, but keeping confirmed views first is simpler and solves the fault we can reproduce.
- **A separate, stricter cut-off for ignoring:** plausible, but there is no data yet; task 50 collects it.
- **Copying DualMem itself:** it adds a memory of future-task objects and needs calibration data we do not have. Same conclusion as 12-22.
- **"Fine-Tuning Matters" (CVPR 2026, few-shot detection):** slow, plateau-aware fine-tuning of a strong pretrained detector did well without heavy
  augmentation. Already covered on 11-27 (task 29l, cool-down).
- **Replay for indoor drones (Feb 2026):** picking replay photos by how much the model has forgotten them beat random picking at a 5% replay
  budget. Interesting after the first real grow run; task 37 has just added replay.
- **DEIMv2 (small detectors on DINOv3 features):** strong scores, but some sizes build on DINOv3, which has Meta's own licence. No reason to
  change Alex's detector.

### For Alex to decide
- **Do task 50 early?** It saves your own quiz time and is small. I would do 47 and 48 first (distance, your main priority), then 50.
- **Metres model licence, update to 12-24 and 12-25.** A third source (the DepthCore toolkit) lists the exact model we use for metres,
  Depth-Anything-V2-Metric-Indoor-Small, as **CC-BY-NC-4.0, meaning no commercial use**. LightlyTrain's documentation was reported by a search to call
  a small indoor metres model Apache-2.0. I could not open the official page, so this is unsettled. Fine for a personal project; treat it
  as **not cleared for selling** until the makers confirm. The near/far model is clearly Apache-2.0, and the size estimate is our own code.
- Still open: do 47 and 48 sooner (12-23, 12-24); wait with the first real grow run until 49 (12-25); task 46 sooner (12-22); Sparrow for the
  Pi (12-24); SigLIP 2 for naming (12-13); a newer Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#107 branch at 1644c66): `claudeknows/memory.py` (`MAX_VIEWS`, `_add_vecs`, `ignore`, `recognise`), `claudeknows/daily.py`
  (`process_objects`, `answer`, `QUESTIONS_PER_DAY`), `notebooks/daily_discovery.ipynb`.
- arxiv.org and docs.lightly.ai could not be opened from this session; papers and the LightlyTrain page are judged from search results.
- Hybrid Template Update (Giot, Rosenberger, 2012): https://arxiv.org/abs/1207.0783 ; Performance Evaluation of Biometric Template Update:
  https://arxiv.org/abs/1203.1502
- DualMem: https://arxiv.org/abs/2605.23634
- Replay selection comparison: https://github.com/barnil/continual-learning-replay ; indoor drones: https://arxiv.org/html/2602.13440v1
- Fine-Tuning Matters: https://arxiv.org/abs/2603.28182 ; DEIMv2: https://github.com/Intellindust-AI-Lab/DEIMv2
- Depth licence: https://github.com/waybe123/DepthCore (read directly) ; https://docs.lightly.ai/train/stable/depth_estimation.html

## 2026-12-25

**Summary.** Four pull requests are open. The newest, #105 (research 12-24), already contains #102, #103 and #104, so I started from it.
Tasks 37-48 still wait for the dev routine, so today is **one small task (49)**. Research on teaching a detector new objects step by step
keeps naming one cause of trouble: photos that show several learned objects but have a box for only some of them. I checked whether
our "grow" step makes such photos, by running the real code on made-up walks. **It does, and a second look at a walk is also counted as new
photos.** Both faults are fixable from information the finder already has. No new permissively licensed detector or small metres model
was found. There is one useful update on the depth licence question from yesterday.

### Recommendations

**1. Box every named thing in the photos `grow.py` trains on, and count each photo once (new task 49).**
- Fault 1, missing boxes: `daily._keep_frames` keeps only the 8 best photos **per object**. When a mug and a lamp are both in a photo that was
  kept for the lamp, the mug's box is thrown away, although the finder had found and grouped it. `grow.build_frames` then trains on
  that photo with the lamp boxed and the mug as "nothing here". `add_replay` does not repair this: it only adds bottle, keys and shoes.
- Fault 2, repeats: "look again at a walk" recognises the named things and stores the same photos and boxes a second time, under a new day. So
  one walk can pass the "30 photos on 2+ days" test with only 8 different photos. The same boxes also go into training more than once.
- Measured with the real `process_objects`, `build_frames` and `split_frames` (three named things, all visible in all 20 photos of a walk,
  random finder scores), and with a throwaway version of the fix:

  | Case | Today | With the fix |
  | --- | --- | --- |
  | 4 different walks: things that have a box | 96 of 174 | 174 of 174 |
  | same, average over 100 random runs | 51% | 100% |
  | 1 walk looked at 4 times: photos counted per thing | 32, "4 days" | 8, 1 day |
  | same: boxes used in training (18 photos) | 96 (24 different) | 54, all different |

- Limits: these are made-up walks where everything is always in view, so this shows the bookkeeping, not model accuracy. In real walks
  things overlap less and the missing share will be smaller; task 49 logs the real number. Things the finder missed stay without a box.
- Why it matters: the detector is told that a mug is background in some photos and a mug in others. The published size of the
  damage varies: one study lost only about 5% mAP with 30% of boxes missing on a big, clean dataset. We have ~30 photos per
  thing, so I expect it to matter more, but that is a guess. RCLPOD (published 2026) treats missing boxes as the main weakness of replay methods and fills them
  in, which is the same idea.
- Expected gain: better scores on Alex's own things, a fairer held-back test (an unboxed but correctly found mug now counts as a false alarm), and
  no training on too few different photos. Effort: ~50 lines + tests, no new dependency. Risk: low; the gold-set gate does not change. Licence: own code.
- How: see task 49. It is independent of 37 and 38, but should be in place before the first real grow run.

### Considered but not recommended
- **Removing small boxes that sit inside bigger ones** (a bottle's lid as its own "object"): I checked, and today's duplicate removal does keep
  both. But a mug on a tray looks exactly the same to such a rule, so it would delete real things. "Not a thing" in the quiz handles it.
- **Letting the current model add boxes for Alex's own things by itself:** would also cover things the finder missed, but it trains the model on its own
  unchecked guesses, which the 10-12 rules warn about.
- **YOLO LwF (self-distillation against forgetting, 2025):** reports +2 to 3 mAP over earlier methods, but it is built for YOLO. Task 37 comes first.
- **Metric Video Depth Anything Small (28.4M parameters):** see below. For videos, trained on synthetic driving and indoor scenes
  (Virtual KITTI and IRS); no evidence it beats our model on single indoor photos.
- **LibreYOLO (MIT code):** a trainer that wraps RF-DETR, D-FINE and others. The weights keep their own licences and most
  families are marked experimental; no reason to change detector.

### For Alex to decide
- **Depth licence, update to 12-24.** Sources still disagree about our exact metres model: one review says its page states no licence,
  others list it as Apache-2.0. A possible fallback turned up: the makers' README puts **Video-Depth-Anything-Small** under Apache-2.0, and the
  metres version's page is reported to carry an Apache-2.0 tag. The 11-19 entry said the official metres version was built only on the
  Large model; the README now lists its own Small version. It would need testing on your tape-measured photos. Nothing to do now.
- Still open: do task 47 sooner, then 48 (12-23, 12-24); task 46 sooner (12-22); Sparrow for the Pi (12-24); SigLIP 2 for naming (12-13); a
  newer Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#105 branch at b216e03): `claudeknows/daily.py` (`_keep_frames`, `process_objects`, `look_again`), `claudeknows/memory.py` (`add`,
  `counts`), `claudeknows/grow.py` (`ready_objects`, `build_frames`, `split_frames`, `add_replay`), `notebooks/daily_discovery.ipynb`.
- arxiv.org, huggingface.co and proceedings.mlr.press could not be used directly; papers and model pages are judged from search listings.
- RCLPOD (PMLR 330, 2026): https://proceedings.mlr.press/v330/monte26b.html ; https://arxiv.org/abs/2409.05650
- Modeling Missing Annotations for Incremental Learning in Object Detection (2022): https://arxiv.org/abs/2204.08766
- Soft Sampling for Robust Object Detection (30% missing boxes, about 5% drop on PASCAL VOC): https://arxiv.org/abs/1806.06986
- YOLO LwF: https://arxiv.org/abs/2503.04688 ; LibreYOLO licences: https://www.libreyolo.com/docs/licensing
- Video Depth Anything (README read directly): https://github.com/DepthAnything/Video-Depth-Anything ; metres version, Small:
  https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small
- Licence review of the V2 metres models (read directly): https://github.com/zspacelabs/bunsen/pull/1524

## 2026-12-24

**Summary.** Three pull requests are open. The newest, #104 (dev 12-23, task 29s), already contains #103 and #102, so I started from
it. Tasks 37-47 still wait for the dev routine, so today is **one small task (48)** about the main priority, "how far away". I
looked at what happens to the metres when an object is **cut off by the edge of the photo**, ran our own code on made-up
examples, and found the size estimate then says "too far", and can also spoil the metres of the *other* objects in the same photo.
Two things to know, no change made: **Sparrow**, a very small new Apache-2.0 detector that could suit the Raspberry Pi, and an
**unclear licence** on the exact depth model that gives us metres.

### Recommendations

**1. Do not use the size estimate for objects cut off by the photo's edge (new task 48).**
- What: when a detected box touches the edge of the photo, skip the "known real size" estimate for that object, use the depth model
  alone, and leave the object out of the per-photo scale correction.
- Why here: `size_prior_metres` assumes the box shows the whole object. If only half of a bottle is in the photo, the box is half as
  long and the estimate doubles. Training clips boxes at the edge (`ClampBoundingBoxes`), so the detector learns to box only the visible
  part. Alex asked for objects "at the edge of the frame", and tasks 21 and 23l did not cover this case.
- Measured with the real `estimate_distances`, a fake depth model that is exactly right, and everything at 1.0 m:

  | Photo | Shown today | With the rule |
  | --- | --- | --- |
  | bottle 40% cut off | 1.29 m | 1.0 m |
  | bottle 50% cut off | 1.41 m | 1.0 m |
  | bottle and shoe both 50% cut off, plus whole keys | bottle 2.0, shoe 2.0, keys 1.41 m | all 1.0 m |
  | bottle 50% cut off, plus whole shoe and keys | bottle 1.73, shoe 1.22, keys 1.22 m | all 1.0 m |

  The last two rows are the worse fault: with 2+ sized objects in a photo the code computes one scale from them and applies it to
  everything, so a cut-off bottle also moves the whole shoe and the keys. In the last row the shoe is even marked "ok".
- Expected gain: removes an error of up to about 2x on objects at the edge. Only photos with lens information are affected (phone
  photos; video frames have no size estimate). Near/far order does not change. How often it happens in Alex's photos is unknown.
- Limits: these numbers show the arithmetic, not real-photo accuracy, because the fake depth model is perfect. The 1% edge margin is my choice, not a published
  value. A whole object that just touches the edge loses a good size estimate and falls back to the depth model.
- Evidence outside our code: a pinhole-distance project (mono-nav-perception) states accuracy drops when objects are "cut off at the
  frame border", without a fix. I found no paper that tests this exact rule; it follows from the geometry.
- Effort: ~25 lines + tests, no new dependency. Risk: low. Licence: own code.
- How: see task 48. It touches the same functions as task 47, so it is easiest to do straight after it.

### Considered but not recommended
- **Sparrow (Solenvo, 1.x, Apache-2.0 code and weights):** 2.72M parameters, box AP 40.4 on COCO by its own tests, about level with
  YOLO26n but without the AGPL licence. It also draws outlines (masks), fine-tunes on custom data and exports to ONNX. Very interesting
  for the Pi, but it is new, all numbers are the authors' own, I found no Raspberry Pi timing, and changing detector is Alex's choice.
- **Using the size estimate as a "no farther than" limit** (a cut-off, half-hidden or foreshortened object only ever looks smaller, so the
  estimate errs to the far side): sound idea, also for shoes pointing at the camera, but real sizes vary. Wait for tape-measured results
  after task 47.
- **Learned per-object distance networks (Masked Object Modeling / DistFormer; MonoPRIO, 2026):** made for driving data and need many
  measured distances to train. We have a handful, for testing only.
- **easydetect 0.8.4 (3 Dec 2026, Apache-2.0):** update of the D-FINE-style wrapper noted on 12-14; no reason to change detector.
- **Depth:** no new small, permissively licensed metric model found. Depth Anything 3's metric model is still Large only.

### For Alex to decide
- **Licence of the metres model, before any commercial use.** The Depth Anything V2 README puts "Depth-Anything-V2-Small" under
  Apache-2.0, but does not mention the separate metric (metres) versions. One developer who reviewed their Hugging Face pages reports
  that they state no licence, except Outdoor-Large. That differs from the 10-16 entry, which said "labelled Apache-2.0". I could not
  open Hugging Face to check. The model was also trained on Hypersim, whose data licence is CC BY-SA 3.0. Nothing needs to change while
  this is a personal project. Before selling anything, ask the authors to confirm. The near/far model is clearly Apache-2.0.
- **Sparrow as the Pi detector, later?** If task 43 shows the current model is too slow or inaccurate on the Pi, a side-by-side test with Sparrow would
  be a good next step. Say so if you want it planned.
- Still open: do task 47 sooner (12-23; task 48 would fit right after it); task 46 sooner (12-22); SigLIP 2 for naming (12-13); a newer
  Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (#104 branch at 69c9c3a): `claudeknows/distance.py` (`size_prior_metres`, `estimate_distances`, `check_distances`),
  `claudeknows/detector.py` (`ClampBoundingBoxes` in the training transform).
- arxiv.org and huggingface.co could not be opened from this session; papers are judged from search listings.
- mono-nav-perception: https://github.com/kzz0101/mono-nav-perception
- Masked Object Modeling (2401.03191): https://arxiv.org/html/2401.03191v2 ; MonoPRIO: https://arxiv.org/pdf/2605.14781
- Sparrow: https://github.com/Solenvo/sparrow (README and MODEL_CARD.md read directly)
- easydetect: https://pypi.org/project/easydetect/0.8.4/
- Depth Anything V2 licence section: https://github.com/DepthAnything/Depth-Anything-V2#license ; metric models:
  https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth ; review of the metric pages' licences:
  https://github.com/zspacelabs/bunsen/pull/1524 ; Hypersim data licence: https://github.com/apple/ml-hypersim

## 2026-12-23

**Summary.** One pull request is open, #102 (research 12-22), so I started from it. Tasks 29s and 37-46 still wait for the dev routine.
Several papers from the last two months look at why "metres from one photo" goes wrong, and agree it is mostly **scale**: the shape
is right but everything is too near or too far, because the model does not know the camera's lens. That made me re-check how
`distance.py` uses the lens information, and I found **two faults in our own code by running it**: (1) the distance check throws the
lens information away on import, so it has never been able to score the object-size estimate or the blend; (2) for an iPhone HEIC
photo taken upright the size estimate comes out 25% too short. **New task 47** fixes both and measures, without switching it on, a
lens correction for the depth model. No new permissively licensed detector or small metric depth model was found.

### Recommendations

**1. Use the camera's lens information correctly (new task 47).**
- Fault 1, measured: `import_distance` re-saves each tape-measured photo through `objects._open_photo`, which drops the EXIF data.
  I imported a JPG and a HEIC that both carried a 26 mm lens tag; `open_photo` on the imported copies gave `focal = None` for both.
  So `distance check` scores only the depth model. The "object-size estimate" and "best blend" lines (tasks 21, 23l) can never
  appear, and `BLEND_W` can never be chosen from Alex's photos. The upload cells are not affected: they open the original file.
- Fault 2, measured: `focal_px_from_exif` uses `image.size[0]` as the long side. That holds for a JPG that is stored sideways with a
  "turn me" tag, but `pillow-heif` turns HEIC photos upright while opening, so `size[0]` is then the short side. Same 4032x3024
  picture, 26 mm: focal 2912 px as JPG, **2184 px as upright HEIC**. A JPG saved already upright has the same problem. In the
  default 50/50 blend the shown metres are then about 13% too short. The test file was made with `pillow-heif` 1.9.0 (rotation
  marker in the file plus EXIF orientation 6), not taken with a real iPhone.
- Smaller point: "35 mm equivalent" is normally defined on the **diagonal** (43.27 mm; CIPA DCG-001), not the 36 mm width. For a 4:3
  phone photo the current formula is 4% low. `f35 / 43.27 * hypot(w, h)` fixes this and fault 2 together, because the diagonal is
  the same whichever way up the photo is. The EXIF standard itself does not say which definition a phone must use.
- Lens correction for the depth model (report only): "Zoom In, Scale Out" (Nov 2026) finds Depth Anything V2 reads a zoomed photo
  almost entirely as "moved closer" (0.95 on a scale where 1 is entirely). So its metres should be multiplied by
  (real lens) / (lens it was trained with). The indoor model was trained on Hypersim, focal 886.81 px for 1024x768, or 1.155 x the
  short side. By that arithmetic a 26 mm phone photo needs x0.87, 24 mm x0.80, and a 2x zoom x1.74.
- Why only a report: this correction is **my inference** from those papers, not a published result for this model. "Zoom Breaks Metric
  Depth" (Dec 2026) says geometric corrections are not a general fix and that this indoor model is already off without zoom.
  Alex's tape-measured photos can settle it.
- Expected gain: a distance check that finally tests all of the estimates; about 13% (upright HEIC) and 2% (other phone photos) of bias removed
  from the shown metres. Near/far order does not change. Effort: ~60 lines + tests, no new dependency. Risk: low. Licence: own code;
  Depth Anything V2 Small stays (Apache-2.0).
- How: see task 47. The lens value goes in `distances.json`, not in the image file, so saved photos and gold-set hashes stay the same.

### Considered but not recommended
- **Depth Anything 3 Metric-Large (Apache-2.0):** most accurate single-photo model in an October 2026 Jetson benchmark, but 0.35B
  parameters and Alex chose V2 Small. Fix our own scale first.
- **Training-free open-world detection (CAVE, NeurIPS 2026):** detects unknown things and learns new ones without training, close to
  our discovery idea. I found no public code or licence, and could not read the results.
- **Correcting digital zoom from EXIF:** phones disagree. Pixels are reported to store the unzoomed lens, iPhones may store the zoomed
  one. Task 47 only counts zoomed photos.
- **YOLO27 / YOLO27-Depth:** no weights or licence announced in what I found. **RF-DETR 1.13 (4 Dec):** Nano-Large stay Apache-2.0; no reason to change
  Alex's detector.

### For Alex to decide
- **Do task 47 sooner?** It is last in the list, behind eleven others, but it is about your main priority (how far away) and is
  small. If you agree, tell the dev routine to do it next. (The 12-22 question about task 46 is the same kind of choice.)
- Still open from earlier: SigLIP 2 for naming (12-13); a newer Qwen in the comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (branch of #102): `claudeknows/distance.py` (`open_photo`, `focal_px_from_exif`, `check_distances`),
  `claudeknows/detection_data.py` (`import_distance`), `claudeknows/objects.py` (`_open_photo`).
- arXiv could not be opened from this session; paper details come from search listings, not from reading the full papers.
- What the Averages Hide (Nov 2026; after a scale correction 98.3% of images no longer fail): https://arxiv.org/abs/2611.20518
- Zoom In, Scale Out (Nov 2026): https://arxiv.org/abs/2611.17903
- Zoom Breaks Metric Depth (Dec 2026; 7-32% of 5,000 phone photos zoomed): https://arxiv.org/abs/2612.32398
- Jetson depth benchmark (Oct 2026): https://arxiv.org/abs/2610.27199
- Hypersim camera values in the Depth Anything V2 training code:
  https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/dataset/hypersim.py
- 35 mm equivalent and CIPA DCG-001: https://en.wikipedia.org/wiki/35_mm_equivalent_focal_length ; EXIF gives no directive:
  https://exiftool.org/forum/index.php?msg=72512
- pillow-heif orientation: https://pillow-heif.readthedocs.io/en/latest/workaround-orientation.html
- CAVE: https://neurips.cc/virtual/2026/poster/153266 ; YOLO27: https://roboflow.com/blog/what-is-yolo27 ;
  RF-DETR: https://roboflow.com/blog/computer-vision-python-packages

## 2026-12-22

**Summary.** No pull requests are open: everything up to #101 is in `main`, so I started from `main`. Tasks 29s and 37-45 still wait
for the dev routine. Two things changed since 12-20. (1) **#101 made task 45 partly out of date.** After the first answers (guesser
right 9 of 19, Qwen 6 of 18) Alex chose to keep the guesser's name first and let Qwen only write the question, so I **simplified
task 45**. (2) Those answers are the first real measurement of the **guesser**, and it is right about half the time, so today I
looked at how it names things. Two concrete weak spots in our own code: names Alex types are never added to the list it guesses
from, and the "closest internet photos" vote hardly cares how close a photo is. **New task 46** fixes the first and measures the second on the
answers Alex has already given. The searches found no new permissively licensed detector or metric depth model.

### Recommendations

**1. Better names from the guesser, measured on Alex's answers (new task 46).**
- What: (a) add the names in the object memory to the guesser's name list. (b) An optional `sharpness` for `library.photo_match`, off by
  default. (c) A replay report that re-runs the guesser on the fingerprints Alex has already named: first name right, right name in
  the first 3, and true name not in the list at all, for today's setting and the sharper ones.
- Why here: `photo_match` adds up raw similarities of the 10 nearest photos. Similarities sit close together, so ten so-so photos
  beat two excellent ones. I ran the real function on made-up numbers: two "mug" photos at 0.90 and 0.88 got 27.1%, three "vase"
  photos at about 0.61 got 27.9%, so it said vase. With the exponential weight at sharpness 10, mug gets 82%. It also means the photo side
  gives small, flat percentages, so in the 50/50 mix a confident name match nearly always wins. Tip-Adapter (ECCV 2022) uses this
  weight, `exp(-beta * (1 - similarity))`, to mix labelled photos with name matching, with no training.
- Expected gain: unknown until the replay runs; that is why (b) is off by default. For scale: Tip-Adapter gained 1.7 points on ImageNet with 16
  photos per class (60.3% to 62.0%). The "not in the list" count may matter more: no setting can fix a missing name.
- Effort: ~80 lines + tests, no new dependency. Risk: low; only the longer name list changes what Alex sees. Licence: own code from a
  published formula. Do not copy the Tip-Adapter repo; I could not confirm its licence.
- How: see task 46. The replay must use the list **without** Alex's typed names, otherwise it is given the answers.

**2. Simpler task 45 (refinement of an unchecked task).**
- Asking every model twice made sense when Qwen's pick reached the quiz. Now it is only recorded, so the order check runs only if
  Qwen is allowed to choose again. The planned `shown` field is dropped, because `guesses[0]` in the answers log already holds it.
- The paired report stays, because 9/19 against 6/18 is too little to conclude that Qwen is worse. If the two disagreed only 3 times
  and the guesser won all 3, chance alone would do that 1 time in 4 (exact sign test, p = 0.25); with more disagreements it is even
  less clear. Keeping the simpler setup is still the sensible default. The totals also differ (19 and 18): `pick_accuracy` leaves out
  questions where a model gave no usable pick, so the new report counts those.

### Considered but not recommended
- **More prompt wordings averaged together for the names:** no evidence found that it helps SigLIP on home objects; the replay
  report can test it later.
- **Padding crops to a square instead of squashing them (SigLIP's default is to squash):** could help long thin objects, but I found no
  measurement, and it would change every stored fingerprint, so memory and library would need rebuilding.
- **DualMem (May 2026, SigLIP memory for telling unknown objects apart):** close to our object memory, but it needs a labelled
  calibration set we do not have. Task 39's margin rule is the simpler first step.
- **Accepting near-synonyms ("cup" for "mug") as right:** papers agree exact matching is too strict, but softer scoring can also
  mislead. Showing "right name in the first 3" is the simple version.
- **New detectors / depth models:** RF-DETR Nano-Large and D-FINE stay the Apache-2.0 options (RF-DETR XL/2XL have their own licence); Apple
  Depth Pro 2 is research-only.

### For Alex to decide
- **Move task 46 up the list?** It is last, behind ten others. If better morning-quiz guesses matter most to you now, tell the dev
  routine to do it next.
- Still open from earlier: SigLIP 2 for naming (12-13; task 46's report would give a fair way to test it); a newer Qwen in the
  comparison (12-20); stricter promotion rule after task 44 (12-19).

### Sources
- Repo (`main` at 9f6d91b): `claudeknows/library.py` (`photo_match`, `combine`), `claudeknows/discover.py` (`vocabulary`,
  `guess_names`), `claudeknows/daily.py` (`pick_accuracy`, `answer`), `claudeknows/language.py` (`CHOOSE`, `ask`), commit ab4eccc.
- arXiv could not be opened from this session; paper details below come from search listings, not from reading the full papers.
- Tip-Adapter (ECCV 2022): https://arxiv.org/abs/2207.09519 ; https://github.com/gaopengcuhk/Tip-Adapter
- DualMem (2026): https://arxiv.org/abs/2605.23634
- SigLIP on photos from real homes (Dollar Street, about 50-52% wrong with names only, so half right is not unusual; different
  photos and names from ours): https://openaccess.thecvf.com/content/CVPR2026F/supplemental/Wang_Scaling_Pre-training_to_CVPRF_2026_supplemental.pdf
- SigLIP squash preprocessing: https://mintlify.com/mlfoundations/open_clip/usage/image-preprocessing
- Exact matching is too strict for open-ended names: https://arxiv.org/html/2504.05457v1
- Detectors: https://rfdetr.roboflow.com/latest/ ; https://blog.jetbrains.com/pycharm/2026/07/best-object-detection-models-for-machine-learning-in-2026/
- Depth: https://huggingface.co/apple/DepthPro2-S ; https://huggingface.co/depth-anything/Depth-Anything-V2-Small

## 2026-12-20

**Summary.** Eight pull requests are open. The newest, #97 (research 12-19), already contains #96 and the earlier ones; main also
got #98 (the **Qwen helper** for the morning quiz) after #97 was made, so I started from #97 and merged main into it. Tasks 29r,
29s and 37-44 still wait for the dev routine, so today is again **one task (45)**. Fresh searches found **no new permissively
licensed detector or depth model** (RF-DETR, D-FINE, RTMDet stay the Apache-2.0 detectors per Roboflow's November 2026 guide).
Today I looked at the newest code no research entry has covered: `claudeknows/language.py`. A small language model (Qwen2.5-1.5B,
Alex's abliterated copy and the original) reads the guesser's top 5 names, with the guesser's percentages, in the guesser's order,
and picks one. Research on multiple-choice questions shows language models often **pick an option because of where it sits in
the list**, not what it says, and the standard fix is to **ask again with the options in another order and only trust answers
that stay the same** ("cyclic permutation" / PriDe, ICLR 2024; a 2026 study of small local models found this one of the few
fixes that reliably helps). Here that risk is sharper: the first name is also the one with the biggest percentage, so a 1.5B
model can look helpful while mostly copying the guesser. And the current comparison (`daily.pick_accuracy`) only counts overall
right/answered, so the many questions where all models agree hide any real difference. Task 45 adds a cheap order check and a
fair "when it changed the guess, who was right" report.

### Recommendations

**1. Order check for the Qwen pick + a fair comparison report (task 45).**
- What: (a) run each question twice, list normal and reversed; a model's pick counts only if both runs name the same thing,
  otherwise the question keeps the guesser's own first guess and the usual wording (exactly what happens today for an unusable
  reply). Log how often each model flips. (b) `daily.pick_report`: per model, how often its pick differs from the guesser's, and
  on those questions who was right (model / guesser / neither); store which name the question showed (`shown`) in the answers log.
  (c) CPU tests with fake models.
- Why here: Alex is comparing his abliterated model with the original Qwen. Only the questions where a model **changes** the
  guess can show whether it adds anything; counting them separately is the same idea as the paired, box-by-box comparisons used
  for the detector (`paired_differences`, task 44). The order check removes the "copied the first name" answers that would
  otherwise inflate the agreement and make the two Qwen models look alike. Storing `shown` lets a later check see whether answers
  lean toward the name the question happened to ask about (people tend to say "yes" to the name shown).
- Expected gain: fewer wrong Qwen picks reaching the quiz (picks that flip with the order are the unreliable ones), and in ~2-3
  weeks of answers a trustworthy answer to "does Qwen help, and which one". Effort: ~50 lines + tests, no new dependency.
  Risk: low; cost is 2x a few seconds of generation; if a model flips a lot, more questions simply fall back to today's wording.
  Licence: own code; Qwen2.5-1.5B-Instruct is Apache-2.0.
- How: see ROADMAP task 45 for names, defaults (`ORDER_CHECK = True`) and acceptance tests. Do not hide the percentages or change
  `CANDIDATES`; that would change Alex's design and the report should first show whether it matters.

### Considered but not recommended
- **Scoring each name by its probability instead of letting Qwen write an answer (log-likelihood / "cloze" scoring):** no
  unreadable replies and a real confidence per name, but it needs a second code path (and a second call for the question wording);
  try it only if task 45 shows many unusable or flipping replies.
- **Forcing valid JSON with constrained decoding (Outlines, XGrammar, lm-format-enforcer):** `parse_reply` already falls back
  safely; one more dependency for a problem nobody has measured yet. The "could not be used" log line will show whether it matters.
- **Full permutation averaging (all 5! orders, or PriDe's prior estimate):** two orders catch most position effects for ~2x cost;
  more orders cost more than the ~20 questions a day can justify.
- **New detectors / depth models:** nothing new and permissive since 12-19.

### For Alex to decide
- **A newer Qwen in the comparison:** Qwen3-1.7B and Qwen3-4B-Instruct-2507 are **Apache-2.0** (commercial use fine) and newer than
  Qwen2.5-1.5B; the 4B one in float16 fits a free T4 for ~20 short questions. Adding one as a third model to the comparison is a
  model choice, so it is yours. (Careful: some Qwen2.5 sizes, such as 3B, use a different, more restrictive Qwen licence; 1.5B is
  Apache-2.0.)
- **The abliterated model:** "abliteration" removes a model's habit of refusing requests. Naming household objects never triggers
  refusals, so it is not expected to help here, and studies show it can cost a little general ability (one study found the Qwen
  family loses more than others; a 2026 Qwen2.5 study found changes mostly within noise). Your comparison will settle it; task 45
  makes that comparison fair. It is a derivative of an Apache-2.0 model, so keep the licence notice if you ever ship it.
- **Letting the helper see the photo:** Qwen3-VL-2B (Apache-2.0, noted 11-19 as a labeller) could look at the crop instead of only
  reading names. Bigger step; worth it only after the text-only comparison has a few weeks of answers.
- Still open from earlier days: stricter promotion rule after task 44 (12-19); task 43 Pi-size drop (12-18); SigLIP 2 (12-16).

### Sources
- Repo (#97 branch + main at 3dc0acb): `claudeknows/language.py` (`CANDIDATES = 5`, `messages`, `parse_reply`, `ask`),
  `claudeknows/daily.py` (`process_objects(qwen=...)`, `answer`, `pick_accuracy`), `notebooks/daily_discovery.ipynb`.
- Large Language Models Are Not Robust Multiple Choice Selectors (PriDe, ICLR 2024): https://arxiv.org/pdf/2309.03882
- LLMs' sensitivity to the order of options: https://arxiv.org/pdf/2308.11483 ; permutation bias metric (2025):
  https://arxiv.org/abs/2511.21709v1
- Bits or permutations? (small local models, option-order averaging, 2026): https://arxiv.org/pdf/2611.14413 (arXiv was not
  reachable from this session; details from search listings)
- Few random orders suffice for most models (EMNLP 2026 Findings): https://aclanthology.org/2026.findings-emnlp.1444.pdf
- Anchoring on numbers in prompts: https://aclanthology.org/2026.acl-short.16/ ; https://arxiv.org/pdf/2511.05766
- Candidate log-likelihood scoring vs generation: https://arxiv.org/pdf/2608.03854 ; https://arxiv.org/pdf/2607.03801
- Abliteration costs: https://arxiv.org/html/2512.13655v1 ; https://arxiv.org/pdf/2612.06691 ; https://arxiv.org/pdf/2503.17365
- Qwen3 licence (Apache-2.0): https://qwenlm.github.io/blog/qwen3/ ; https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Detector licences: https://roboflow.com/blog/best-commercially-usable-object-detection-models

## 2026-12-19

**Summary.** Seven pull requests are open. The newest, #96 (dev 12-18, task 29q), already contains #95, #94, #93, #92, #90 and
#89, so I started from #96. Tasks 29r, 29s and 37-43 still wait for the dev routine, so the queue is long and I kept today to
**one small, report-only task (44)**. Fresh searches again found **no new permissively licensed detector or depth model**: a
November 2026 Roboflow guide confirms RF-DETR Nano-Large stay Apache-2.0 (other sizes under a different licence); Depth Pro 2 is
research-only; MetricAnything and UniDepthV2 still have no confirmed licence or small weights. The new idea today comes from a 2026
paper, **"Differences in Detection: Explainability Where it Matters" (DnD, arXiv 2606.07503)**. It compares two detectors **box by
box** instead of by two summary scores: which ground-truth objects both find, which only one finds, and which both miss. The
same idea for classifiers is the "negative flip" (Positive-Congruent Training, CVPR 2021): things the old model got right and
the new one gets wrong. This matters here because claudeknows **retrains itself** and promotes a new version on mAP alone. A
version can gain on some far keys and silently stop finding others; the per-object margin only catches it if the net mAP drops.
Forgetting is the main risk of the self-training loop (tasks 37 and 41 are about it), and today nothing shows it object by object.

### Recommendations

**1. Say which gold objects a new model version lost (task 44, report only).**
- What: `detector.box_flips(results_a, results_b)` on the two `predict_samples` results the retrain gate already computes on the
  gold set (`retrain.py`, `cur_res`/`cand_res`). Each gold box falls in one of 4 buckets: both found, only the old one found
  (**lost**), only the new one found (gained), both missed, at each model's own saved cut-off, with the same greedy matching as
  `_match`. Lost boxes are also counted per size bin (near/middle/far) and listed by photo name in the Colab output only (never
  committed). One plain line per object in the loop summary, in `detector compare` and in the grow summary, e.g. "keys (40 gold
  boxes): both found 25, new one also finds 6, new one LOST 3 (2 far), both miss 6".
- Why here: Alex's design rule is that a new version replaces the old one only if it beats it and no object gets worse. mAP can
  rise while specific objects are forgotten (gains and losses cancel). Box-by-box counts show the forgetting directly, and the list
  of lost photos is something Alex can look at in the gold set. It also gives tasks 37 (grow forgetting) and 41 a concrete
  measure. DnD reports that this kind of comparison shows shared and individual mistakes that mAP and TIDE cannot; it is meant to
  sit next to them, like 29r's TIDE-style breakdown.
- Expected gain: no accuracy gain by itself; it makes regressions visible and gives evidence for a future, stricter gate (see "For
  Alex to decide"). Effort: ~60 lines + tests, no new dependency, no extra predictions in the retrain gate (two small gold passes in
  grow). Risk: very low (report only; `_match` refactor guarded by a same-counts test). Licence: own code, nothing new.

### Considered but not recommended
- **Training to avoid negative flips (Positive-Congruent Training, ELODI ensemble distillation):** designed for classifiers, needs
  the old model as a teacher in every training step (more Colab time) and changes the recipe; wait until task 44 shows lost
  boxes are actually a problem.
- **Averaging old and new weights (BCWI weight interpolation, 2023):** cheap way to cut regressions when data changes, but it is a
  new training/promotion step and grow models have extra classes, so old and new heads do not line up. Revisit after task 44.
- **New detectors / depth models:** nothing new and permissive since 12-18 (RF-DETR N-L Apache-2.0; Depth Pro 2 research-only;
  MetricAnything / UniDepthV2 licences unconfirmed).
- **A faster or newer TIDE:** none found; task 29r's breakdown stays the plan.

### For Alex to decide
- **After task 44 has run a few times:** whether a new version should also be refused when it loses more than a few gold boxes the
  current one found (for example more than 5% of an object's found boxes, or any "near" box). That changes your promotion rule, so
  it is your call; task 44 only reports.
- Still open: what to do if task 43 shows a big drop at the Pi size (12-18); SigLIP 2 for the fingerprint/naming (12-16, 12-13);
  "use the credits file" for the frozen photo set (dev 12-18).

### Sources
- Repo (#96 branch at c00da32): `claudeknows/retrain.py` (`decide`, `OBJECT_MARGIN = 0.02`, gate uses `paired_differences` on
  `cur_res`/`cand_res`), `claudeknows/grow.py` (`should_promote` on gold mAP only), `claudeknows/detector.py` (`_match`,
  `predict_samples`, `size_bin`).
- Differences in Detection: Explainability Where it Matters (Theodoridis, Maucher, Schilling, 2026): https://arxiv.org/abs/2606.07503
  (arXiv itself was not reachable from this session; details from the abstract and listings:
  https://www.researchgate.net/publication/406351321_Differences_in_Detection_Explainability_Where_it_Matters ,
  https://bytez.com/docs/arxiv/2606.07503/paper)
- Positive-Congruent Training (negative flips), CVPR 2021:
  https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf ;
  ELODI: https://arxiv.org/abs/2205.06265 ; BCWI weight interpolation: https://arxiv.org/abs/2301.10546
- TIDE: https://arxiv.org/abs/2008.08115 ; https://github.com/dbolya/tide
- Licences: https://roboflow.com/blog/best-commercially-usable-object-detection-models ;
  https://huggingface.co/apple/DepthPro2-L ; MetricAnything: https://arxiv.org/abs/2601.22054

## 2026-12-18

**Summary.** Five pull requests are open. The newest, #94 (research 12-17), already contains #93 (dev 12-16), #92, #90 and
#89, so I started from #94. Tasks 29q-29s and 37-41 still wait for the dev routine. Fresh searches again found **no new
permissively licensed detector or depth model** (RF-DETR, D-FINE/DEIM, RT-DETR stay the Apache-2.0 detectors; Depth Anything V2
Small and its metric-indoor Small stay the Apache-2.0 depth models; Apple Depth Pro 2 S is research-only, see 12-17). Today I
looked at the one part of the project no research entry has covered yet: **the Raspberry Pi code** (`pi/record.py`,
`pi/recognise.py`, `claudeknows/export_pi.py`, tasks 34-35). Alex added robot wiring diagrams on 12-14, so the robot is coming.
I found two problems. **(1) The Pi filming script will probably throw away nearly all of its photos.** It measures sharpness
on the full 1920x1080 camera picture with the threshold 60. The rest of the project measures it on a 256 px copy (task 29i), because
a bigger picture of the same scene scores much lower. I checked this: one synthetic test scene scored 27 at 1920 px (below 60, so
"blurry"), 182 at 960 px and 1,413 at 256 px. The camera also lets auto-exposure use long shutter times in a dim room, which smears
photos once the robot (or Alex carrying the Pi) moves. **(2) The Pi model is never checked at the size it runs at.** The detector is
trained on 640x960 photos, but the Pi export runs it at 320x480. Objects are then half as big as in training, and studies on
train/test scale differences (SNIP, "fixing the train-test resolution discrepancy") report clear drops when they differ, worst for
small objects. Today nothing measures that drop. The per-object cut-offs saved for the Pi were also chosen at full size. Torchvision's
own low-resolution version of this exact model (`fasterrcnn_mobilenet_v3_large_320_fpn`, same weights layout) also keeps only 150
candidate boxes instead of 1,000, which saves a lot of the second stage's work. The export keeps all 1,000. **Two roadmap changes:
tasks 42 and 43.**

### Recommendations

**1. Pi filming: judge sharpness like the rest of the project, cap the shutter time, log what the camera did (task 42).**
- What: `record.sharpness` scores a copy shrunk to 256 px (long side, `INTER_AREA`), as `frames.blur_score` does (threshold 60
  unchanged; `record.py` stays standalone, so copy the constant). A new `--max-exposure-ms` (default 16, about 1/60 s; 0 = the
  camera's own choice) sets libcamera's `FrameDurationLimits` maximum after `cam.start()`. libcamera documents that this maximum
  caps the shutter time auto-exposure may choose, and auto-exposure raises gain instead. Each photo's `ExposureTime`,
  `AnalogueGain` and sharpness (from `capture_request()` metadata) go into `footage/<date>/log.csv`. The end-of-run line says how
  many photos were kept, how many were dropped as blurry and how many as repeats, plus the median shutter time and gain.
- Why here: phase 5 (robot films daily) feeds the whole discovery loop. If almost every photo fails the sharpness check, the
  daily notebook gets nothing and nobody can tell why. Capping the shutter time attacks motion blur at the source. The 29e "phone
  camera" augmentation only teaches the detector to cope with blur. It does not make the robot's photos sharper.
- Expected gain: in the synthetic test above, the current check rejects a sharp 1080p scene. After the fix the same check means
  the same thing as for phone walks. The shutter cap trades blur for some noise in dim rooms; the log shows which way to tune it.
  Effort: ~40 lines + tests. Risk: low. If `set_controls` fails on some camera, log it and carry on. Licence: no new code
  (picamera2 is BSD-2-Clause and already used).

**2. Pi export: fewer candidate boxes, and a check of accuracy and speed at the Pi size (task 43, report only).**
- What: `export_pi.export(..., proposals=150)` sets the region-proposal "testing" limits (`model.rpn._pre_nms_top_n["testing"]`,
  `_post_nms_top_n["testing"]`) to 150, as torchvision's 320 model does, and records it in the json. New `export_pi.check(...)`
  scores the same photos (the gold set in the grow notebook) twice. First at the checkpoint's own size with 1,000 candidates, then
  with the Pi settings. It prints AP@0.5 and recall at the saved cut-offs per object and per size bin (near/middle/far). It also
  checks that the ONNX file gives the same boxes as PyTorch (within 2 px for scores > 0.5) and times the ONNX model on CPU with 4
  threads (the Pi 5 has 4 cores). The result is saved under `"check"` in the json and printed as plain lines, e.g. "At the Pi size
  the model finds 81% of what it finds at full size (far objects: 52%)".
- Why here: phase 6 (live on the Pi) only makes sense if we know how much the smaller size costs, and today the json's cut-offs and
  the README promise ("a few frames per second") are untested. This tells Alex whether the Pi version is good enough or needs its own
  training at the Pi size (see "For Alex to decide").
- Expected gain: fewer candidate boxes should make the second stage several times cheaper (it runs once per candidate), at little
  accuracy cost. The check says whether that holds. No benchmark of this exact model on a Pi 5 was found, and published Pi 5 numbers
  for other CNNs differ about 3x between sources, so the check measures speed instead of guessing. Effort: ~70 lines + tests. Risk:
  low (report only; if 150 candidates lose more than 1 point of overall AP, it says so and keeps 1,000). Licence: torchvision
  BSD-3-Clause, onnxruntime MIT.

### Considered but not recommended
- **INT8 quantisation of the Pi model (onnxruntime static QDQ):** a Pi 5 write-up shows static INT8 helps CNNs, while dynamic
  quantisation barely does. But a two-stage Faster R-CNN with RoIAlign is awkward to quantise, and we do not yet know the
  speed at float32. Revisit once task 43 reports the time per photo.
- **Switching the Pi to a one-stage detector (YOLO26 / Arm-optimised RT-DETR):** YOLO26 is AGPL-3.0. Arm's RT-DETR-L Pi package
  needs a new training pipeline. That would change Alex's detector choice, so it is not for me to add.
- **Training the main model at several sizes (multi-scale) so it also works at 320 px:** may be the right fix, but only if task 43
  shows a big drop. Listed under "For Alex to decide".
- **New detectors / depth models:** nothing new and permissive since 12-17.

### For Alex to decide
- **If task 43 shows a big drop at the Pi size** (say, under 80% of full-size AP, or far objects under 50%): whether to train a
  separate Pi version at 320x480 (or train with random sizes 320-640). That would be a second model to keep, so it is your call.
- Still open: SigLIP 2 as a third column in the task 40 report and the fingerprint switch (12-16, 12-13); hard photos in the gold
  set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo (#94 branch at d4deaf3): `pi/record.py` (`BLUR_MIN = 60` on the full 1920x1080 picture, `create_still_configuration`, no
  exposure limit), `pi/recognise.py`, `claudeknows/export_pi.py` (`PI_SIZE = (320, 480)`, cut-offs copied from the checkpoint),
  `claudeknows/frames.py` (`BLUR_SIDE = 256`, task 29i), `claudeknows/detector.py` (`IMAGE_SIZE = (640, 960)`),
  `notebooks/grow_detector.ipynb` (export step).
- Own check (OpenCV 4, synthetic scene, variance of the Laplacian): sharp 27.4 / 182.1 / 1412.7 and 15 px motion blur
  14.2 / 95.8 / 953.8 at 1920 / 960 / 256 px.
- torchvision `faster_rcnn.py` (320 variant: `min_size` 320, `max_size` 640, `rpn_pre/post_nms_top_n_test` 150; COCO box mAP
  22.8 at 0.72 GFLOPs vs 32.8 at 4.49 GFLOPs): https://github.com/pytorch/vision/blob/main/torchvision/models/detection/faster_rcnn.py
- SNIP, scale differences between training and testing: https://arxiv.org/abs/1711.08189 ; Fixing the train-test resolution
  discrepancy: https://arxiv.org/abs/1906.06423 ; small-object annotation and test-time upscaling: https://arxiv.org/abs/2412.05611
- libcamera `FrameDurationLimits` caps the auto-exposure shutter: https://patchwork.libcamera.org/series/1537/mbox ;
  https://lists.libcamera.org/pipermail/libcamera-devel/2021-January/016209.html ; libcamera AE design:
  https://docs.libcamera.org/master/design/ae.html ; picamera2 manual:
  https://pip-assets.raspberrypi.com/categories/786-raspberry-pi-camera-module-3/documents/RP-008156-DS-2-picamera2-manual.pdf
- ONNX Runtime INT8 on Pi 5 (static vs dynamic): https://zenn.dev/ux_xu/articles/ort-int8-ptq-cnn ; other Pi 5 numbers:
  https://dev.to/tildalice/raspberry-pi-5-vs-jetson-nano-mobilenet-inference-38ms-gap-1hb5 ; Arm RT-DETR on Pi 5:
  https://huggingface.co/Arm/rtdetr-l-onnx-raspberry
- Licences: https://roboflow.com/blog/best-commercially-usable-object-detection-models ;
  https://huggingface.co/depth-anything/Depth-Anything-V2-Small ; https://huggingface.co/apple/DepthPro2-S

## 2026-12-17

**Summary.** Four pull requests are open: #93 (dev 12-16, task 29o), which already contains #92 (research 12-16), #90 (research
12-15) and #89 (wiring diagrams). I started from #93, the newest. Tasks 29q-29s and 37-40 are still waiting for the dev routine, so
the queue is already long. Fresh searches again found **no new permissively licensed detector or depth model**: RF-DETR N-L and
D-FINE/DEIM stay the Apache-2.0 detectors, YOLO26 is AGPL-3.0, Depth Anything V2 Small (and its metric-indoor Small) and Depth
Anything 3 Small stay Apache-2.0, and Apple's Depth Pro 2 S is research-only. Today I looked at a gap in the open-world code that no
earlier entry covered: **how `discover.group_sightings` decides that boxes in different photos are the same thing.** It uses only the
SigLIP fingerprint. But walk and robot photos are a *time-ordered* sequence (one per second), and an object barely moves between
neighbouring photos. When Alex walks past a bottle, its look changes with the angle, so its fingerprint can drop below 0.88 and one
bottle becomes two or three "objects". That means duplicate quiz questions, and each copy gets fewer varied views (the views that teach
"any angle"). Video work handles this in the same way: link detections in neighbouring frames into short tracks first, then compare
tracks. Track-consistency clustering (ODCT), must-link rules in video face clustering, and the 2026 EPIC-Kitchens zero-shot object
re-identification study all do this. That study's pipeline adds an overlap (IoU) term to appearance similarity as one of four
stages, together lifting mAP from 45.3% to 52.8%. The project already uses this idea for learning-loop questions (29c), but not in the
open-world grouping. **One roadmap change: task 41.**

### Recommendation (added to ROADMAP.md as task 41)

**1. Link sightings in neighbouring photos into short tracks before grouping by fingerprint.**
- What: `discover.link_tracks` joins a box to a track whose last box is 1-2 photos earlier, overlaps it (IoU >= 0.2) and still looks
  fairly alike (cosine >= 0.75, looser than the 0.88 used between far-apart photos). One box per photo per track, max 8 photos per
  track. `group_sightings` then merges *tracks* by their average fingerprint with today's 0.88 rule and today's "never two boxes of one
  photo" rule. `link=0` gives exactly today's result. Full spec in task 41.
- Why here: Alex's third goal is "any angle". A track carries the object through the angle change, so the averaged fingerprint and the
  saved views cover more angles. Fewer duplicate objects also means fewer wasted places among the 40 daily questions, and fewer chances
  that the same bottle is answered twice under two names.
- Expected gain: not measurable from papers for this setting. The ODCT and face-clustering results and the EPIC-Kitchens IoU stage
  show position/time clues help, but each paper uses a different setup. The new log line ("N objects, M without linking") will show
  the effect on Alex's own walks. Effort: ~70 lines + tests, no new model, no extra Colab time. Risk: low-medium. A track could drift
  from an object onto a neighbour (keys next to a wallet). The 0.75 appearance check against the *last* box, the IoU check and the
  8-photo cap limit this, and the merge step between tracks stays as strict as today. Licence: no new code or weights.
- Order: after 37-40. It touches the same `discover.py`/`daily.py` code as 39 and 40, and those two are already specified.

### Considered but not recommended
- **k-reciprocal re-ranking (EPIC-Kitchens ReID stage 4):** helps big galleries. Alex's object memory is small (a few names, <= 60
  views each), and task 39's margin rule already guards against near ties. Not worth it yet.
- **Fusing SAM 3 + DINOv2 + CLIP fingerprints (same study):** three models per crop is heavy for free Colab. Task 40 already measures
  DINOv2 against SigLIP on Alex's answers, so wait for that report. SAM 3's licence was discussed 11-07.
- **Learned association models (MASA, CVPR 2024; SAM2-OV, AAAI 2026; GOVTrack, CVPR 2026):** built for dense video at 25-30 fps.
  Our photos are one per second and thinned, so simple box overlap plus fingerprint is enough. MASA's licence could not be confirmed
  from search results.
- **Generalizable everyday-object re-ID (arXiv 2612.09282, Dec 2026) and REMIND indoor re-ID for robots (arXiv 2607.09267):**
  relevant to the robot phase, but I could only see reference lists, not methods or licences. Recheck when arxiv.org is reachable.
- **New detectors/depth:** nothing new and permissive (see summary).

### For Alex to decide
- Nothing new. Still open: SigLIP 2 as a third column in the task 40 report and the fingerprint switch (12-16, 12-13); hard photos in
  the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo (#93 branch at cc9a22e): `claudeknows/discover.py` (`group_sightings`, `SAME_OBJECT = 0.88`, `photo_list` sorted + thinned to
  200), `claudeknows/frames.py` (`<video>__f0001.jpg` in time order), `pi/record.py` (`HHMMSS_micro.jpg`),
  `notebooks/daily_discovery.ipynb` (1 photo/s per walk, `discover` per walk), task 29c (question tracks, research 11-16).
- Zero-shot object re-identification in egocentric kitchen videos (May 2026; 45.3% -> 52.8% mAP with background suppression, fusion,
  IoU-augmented similarity, re-ranking): https://arxiv.org/abs/2605.26383 ; https://chatpaper.com/paper/286860
- ODCT, online deep clustering with video track consistency: https://arxiv.org/abs/2206.03086
- Video face clustering with must-link / cannot-link: https://arxiv.org/abs/1903.01000
- VVitCutLER (temporal consistency for unsupervised video object discovery, 2026): https://arxiv.org/abs/2605.17584
- MASA: https://github.com/siyuanliii/masa ; SAM2-OV: https://ojs.aaai.org/index.php/AAAI/article/view/37301 ;
  GOVTrack: https://openaccess.thecvf.com/content/CVPR2026F/papers/Qian_GOVTrack_Towards_Generative_Open-Vocabulary_Multi-Object_Tracking_CVPRF_2026_paper.pdf
- Everyday-object re-ID: https://arxiv.org/abs/2612.09282 ; REMIND: https://arxiv.org/abs/2607.09267
- Licences: https://roboflow.com/blog/best-commercially-usable-object-detection-models ; https://huggingface.co/apple/DepthPro2-S ;
  https://huggingface.co/depth-anything/da3-small ; https://huggingface.co/depth-anything/Depth-Anything-V2-Small
- Note: arxiv.org could not be opened from this session (network setting), so paper details come from search summaries.

## 2026-12-16

**Summary.** Two pull requests are open: #90 (research 12-15, adds tasks 37-39) and #89 (robot wiring diagrams, no code). I
started from #90, the newest. No code has changed since 12-15, so tasks 37-39 are still waiting for the dev routine. Fresh searches
again found **no new permissively licensed detector or depth model**: Depth Anything V2 Small and Depth Anything 3 Small stay the
Apache-2.0 depth options (DA3 Small gives relative depth, not metres), and RF-DETR / D-FINE stay the Apache-2.0 detectors. So I
went back to the one saved idea not yet on the roadmap: the **"same physical thing" fingerprint** (12-13 rec 2). Two new results
sharpen it. A September 2026 one-shot wine-label benchmark found **SigLIP 2 far ahead of DINO** (94.7% vs ~34-36% top-1), the
opposite of the Doppeldwarf statues result (DINOv2 93.1%, CLIP ~83%). Printed text on labels suits text-trained models, while plain
shapes suit DINOv2. Alex's household things (bottles with logos, plain keys, trainers) sit in between, so **neither paper can decide
it; only Alex's answers can.** The same wine study found that cutting background away from the crop raised DINOv2 from 35.9% to
47.3% but barely moved SigLIP 2 (93.2% to 93.5%), so a DINOv2 fingerprint should use a **tight crop**. The comparison needs about
two weeks of answers, so the vectors must start being recorded *now*: today `answers.jsonl` keeps neither fingerprint, and a question
(with its `vec`) is deleted once answered, so nothing can be measured later. **One roadmap change: task 40 (record + report only).**

### Recommendation (added to ROADMAP.md as task 40)

**1. Record a DINOv2 fingerprint next to SigLIP on every object, question, memory view and answer, plus a report (no decisions change).**
- What: `discover.dino_model()` with `facebook/dinov2-small` (ViT-S/14, 22M parameters, Apache-2.0 code and weights), CLS token,
  L2-normalised, on a tight crop (`pad=0.0`). Each object gets `_id_vec` (mean of its sightings). It is stored as `id_vec` in questions,
  in a row-aligned `id_vecs.npz` in object memory, and in `answers.jsonl` together with `vec` and the final owner.
  `daily.fingerprint_report` does leave-one-out nearest-neighbour matching over answered rows for SigLIP, DINOv2 and their average.
  It reports top-1 owner accuracy and the wrong-match rate at an equal auto-count share. Below 50 answered rows (3+ owners) it says
  "not enough answers yet". Full spec in task 40.
- Why here: every phase 3-4 decision ("is this the same thing I saw before?", auto-count, grow's training boxes) rests on this
  fingerprint. Published evidence points both ways (Doppeldwarf for DINOv2, wine labels and CVPR 2025 ILIAS for SigLIP-family models),
  so it has to be measured on Alex's objects. Recording costs nothing in decisions, and the answers Alex gives anyway become the test.
  Task 39 also logs `sim`/`margin`, so the two together will show whether a switch would make auto-counting safer.
- Expected gain: none directly. It gives a fair answer within ~2 weeks of normal use. If DINOv2 (or the average) wins by 5+ points
  top-1, a later switch would cut wrong auto-counts and wrong groupings. Cost: one extra small model pass per crop (seconds per walk
  on a T4), ~90 MB download in Colab, ~1.5 KB more per stored view. Effort: ~80 lines + tests. Risk: low (report only; loading failure
  is logged and skipped). Licence: DINOv2 Apache-2.0 (Meta relicensed it from CC-BY-NC in 2023; download the official
  `facebook/dinov2-small`, not an old re-host). **Not DINOv3** (Meta's own licence, see 12-13).

### Considered but not recommended
- **Patch-wise matching ("Patchify", WACV 2026):** comparing many small windows instead of one whole-crop fingerprint beats global
  fingerprints for instance retrieval. Our crops are already tight object boxes from OWLv2, so most of its gain (finding the object
  inside a big photo) is already ours, and it multiplies storage and compute. Revisit if task 40 shows both fingerprints struggling.
- **View synthesis for one-shot enrolment (wine-label paper):** making extra rotated views of a single photo helped DINO a lot. Alex's
  walks already give several real views per object, so not needed.
- **Personal-object memory systems (Bring My Cup / VAP, Dec 2025-Jan 2026; VisualMem, NeurIPS 2026; VOPID, Nov 2026):** they confirm
  the project's design (a few reference views as a non-parametric memory plus open-vocabulary detection plus embedding matching). VOPID
  also notes that look-alike items of the same kind are still the main failure, which is what tasks 39 and 40 target. Nothing new to
  copy; the VLM-based ones (e.g. a 27B model) are far too big for free Colab.
- **New detectors / depth:** nothing new and permissive since 12-15. A December 2026 paper on keeping open-vocabulary meaning in
  one-stage detectors (arXiv 2612.16873) has no released weights/licence I could confirm.

### For Alex to decide
- **Whether to add SigLIP 2 as a third column in the task 40 report.** It would show, on your own answers, whether SigLIP 2
  (`google/siglip2-base-patch16-224`, Apache-2.0) recognises your things better than today's SigLIP, without changing anything. It
  is your model choice, so I did not add it. If yes, it needs `max_length=64` set explicitly (see 12-13).
- **Switching fingerprints** once the task 40 report has 50+ answers (suggested rule: switch only if top-1 improves by 5+ points).
- Still open: SigLIP 2 for naming (12-13); moving 29q/29s before 29o (12-09); hard photos in the gold set (11-26); RF-DETR / DEIMv2
  (10-16); Depth Anything V3 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo (#90 branch at f53e583): `claudeknows/discover.py` (`siglip_model`, `crop(pad=0.1)`, `group_sightings`, `_vec`),
  `claudeknows/memory.py` (`vecs.npz`, `recognise`, `MAX_VIEWS = 60`), `claudeknows/daily.py` (`process_objects`, `answer` writes
  `answers.jsonl` without vectors and removes the question).
- Wine-label one-shot benchmark (Sep 2026; SigLIP 2-B 94.74% top-1 vs DINO ViT-S/16 34.09%, DINOv2-S 35.9% -> 47.3% with a tight SAM
  crop): https://arxiv.org/abs/2609.33359 ; summary https://deeplearn.org/arxiv/885522/when-does-geometric-view-synthesis-help-wine-label-retrieval
- Doppeldwarf near-identical retrieval (DINOv2 93.1%): https://arxiv.org/abs/2611.27490
- ILIAS (CVPR 2025): https://vrg.fel.cvut.cz/ilias/
- Patchify (WACV 2026): https://arxiv.org/abs/2512.12610 ; https://wacv.thecvf.com/virtual/2026/poster/737
- Swiss DINO (one-shot personal object search on DINOv2): https://arxiv.org/abs/2407.07541
- Bring My Cup / VAP: https://arxiv.org/abs/2512.20014 ; VisualMem: https://neurips.cc/virtual/2026/poster/154605 ;
  VOPID: https://arxiv.org/abs/2611.39315
- DINOv2 licence: https://huggingface.co/facebook/dinov2-small ;
  https://ai.facebook.com/blog/dinov2-facet-computer-vision-fairness-evaluation/
- Depth: https://huggingface.co/depth-anything/da3-small ; https://roboflow.com/model-licenses/depth-anything-v2
- Note: arxiv.org could not be opened from this session (network setting), so arXiv numbers come from search summaries and mirrors.

## 2026-12-15

**Summary.** The blocker from the last two runs is gone: #83 (open-world discovery, tasks 30-35) and #84/#86 are now in `main`,
and only #89 (robot wiring diagrams, no code) is open. I started from #89's branch, as the routine requires. I checked the code again:
none of the four recommendations from 12-13 and 12-14 has been built yet. `grow.py` still uses a fixed `REPLAY_SCORE = 0.7`, replays
only the current model's confident boxes and trains with its own simple loop. `daily.process_objects` still auto-counts on one
nearest view >= 0.92. The quiz cap went from 15 to 40 questions per run (6a4d50d), and a phone quiz page was added (e5fbcaf).
Fresh searches found **no new permissively licensed detector or depth model** since 12-14. RF-DETR N-L (Apache-2.0) and D-FINE/DEIM
(Apache-2.0) are still the options; YOLO26 is AGPL-3.0 (do not use); Depth Anything 3 Small is Apache-2.0 (already noted 10-19);
DepthART (~6M parameters, ACM MM 2026) still has no confirmed weights or licence. So today's work is to **turn three of the saved
recommendations into roadmap tasks 37-39**. Reasoning, gains and sources are in the 12-13 and 12-14 entries below; only what changed is
written here.

### Recommendations (added to ROADMAP.md as tasks 37-39)

**1. Task 37: grow runs replay the real labelled original photos and use per-object replay cut-offs** (12-14 rec 1).
- Change from 12-14: the "ignore box" part no longer depends on 29s, which is not built yet. The unsure boxes are simply painted
  with the photo's mean colour inside `grow.py`, the same idea as 29s(c), so task 37 can be done on its own.
- Why first: it removes the main cause of forgetting ("background shift"). Without it, `my_things.pt` will probably keep failing the
  gold-set gate, so Alex's named things never reach the detector. Effort ~50 lines + tests; risk low (the gate is unchanged).

**2. Task 38: grow runs use `train_detector`, the main recipe** (12-14 rec 2).
- Change from 12-14: written so the dev routine adds a `classes` argument to `train_detector` with a byte-identical default. It also
  converts grow's `(path, boxes)` tuples to `DetSample`, because `train_detector` takes `DetSample`s.
- Why: mixed precision, warm-up + cosine, early stopping and resume after a Colab disconnect, with one training loop to maintain
  instead of two. Effort ~60 lines; risk low.

**3. Task 39: auto-count a sighting only with a clear margin over the runner-up, plus spot-check audits** (12-13 rec 1).
- Change from 12-13: the cap is now 40 questions, so the audit allows up to 3 per day (was 2 of 15). Audits appear on the new
  phone quiz page like any other question. A typed *different* name also counts as an audit "no".
- Why: auto-counted sightings go straight into grow's training data. The margin rule cut false acceptances ~3x in the near-identical
  objects study cited on 12-13.

### Considered but not recommended
- **DINOv2 "identity" fingerprint (12-13 rec 2):** still worth measuring, but it was left out today to stay within the 3-change limit.
  Task 39's logged `sim`/`margin` values will also make that measurement fairer later. Next research run.
- **Smarter choice of which 40 questions to ask (open-set active learning, e.g. "Revisiting Unknowns", arXiv 2603.07898; ALOE,
  2411.06353):** these papers pick moderately uncertain, diverse samples. "Most-seen first" is a sensible start for a home with a few
  hundred objects. Revisit once Alex's answer log shows many skipped or "don't care" questions.
- **Question fatigue with 40 questions:** studies disagree (Hata et al. CSCW 2017: accuracy on yes/no crowd tasks is stable over time;
  Liao et al. 2025: more mistakes at the start and end of long shifts, measured over hours). 40 yes/no taps take a few minutes, well
  below where fatigue was seen. No change. Task 39's audits will show it if answers get sloppy.
- **YOLO26:** AGPL-3.0, so not allowed for possible commercial use.

### For Alex to decide
- Nothing new. Still open from earlier entries: SigLIP 2 and the fingerprint switch (12-13); moving 29q/29s before 29o (12-09); hard
  photos in the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo (`main` at 8555311 + #89): `claudeknows/grow.py` (`REPLAY_SCORE`, `add_replay`, `train`), `claudeknows/daily.py`
  (`QUESTIONS_PER_DAY = 40`, `SURE = 0.92`), `claudeknows/memory.py` (`recognise`), `claudeknows/detector.py` (`train_detector`).
- Licences: https://roboflow.com/blog/best-commercially-usable-object-detection-models ; YOLO26 (AGPL):
  https://learnopencv.com/yolov26-real-time-deployment/ ; Depth Anything 3 Small: https://huggingface.co/depth-anything/da3-small ;
  DepthART report: https://finance.sina.cn/stock/jdts/2026-10-07/detail-iniuksym4764240.d.html
- Open-set active learning: https://arxiv.org/abs/2603.07898 ; https://arxiv.org/abs/2411.06353 ; https://arxiv.org/abs/2502.19691
- Annotator fatigue: Hata et al. https://arxiv.org/abs/1609.04855 ; Liao et al. https://arxiv.org/abs/2504.09341
- Earlier entries for tasks 37-39: 2026-12-14 (PseDet, RCLPOD, One-Shot Replay) and 2026-12-13 (margin rule, audits).

## 2026-12-14

**Summary.** Nothing has been merged since 12-13. The same 28 pull requests are open, and #82 and #83 still conflict. I started
from #84 (research 12-13), which contains #82. No new permissively licensed detector or depth model came out (RF-DETR N-L and D-FINE
stay the Apache-2.0 options; Apple's Depth Pro 2 is research-only). So today I studied the second part of #83 that runs without
Alex watching: **`grow.py`, which adds Alex's named things as new classes in `my_things.pt`**. In research this is called
*class-incremental object detection*: teaching a detector new objects without forgetting old ones. Its known traps match what
`grow.py` does today. (1) It trains **only on walk frames that contain a newly named thing**. The original bottle/keys/shoes
training photos (internet + Alex's footage, frozen in Drive by 29d) are not shown again. The old objects are kept only as
"replay" boxes where the current model already finds them at score >= 0.7. (2) Every original object the current model finds at a
**lower** score (a far bottle, half-hidden keys) is left unlabelled in those frames. The detector then learns it as **background**.
Research calls this "background shift" and names it the main cause of forgetting. (3) The replay cut-off is **one fixed 0.7 for
every object**. ICLR 2025's PseDet shows results swing a lot with this cut-off, and that one cut-off cannot suit objects with
different score ranges. (4) `grow.train` is a second, simpler training loop: no mixed precision, no warm-up, no validation, no early
stopping, no resume and no augmentation besides mirroring. The gold-set gate does protect `my_things.pt`, so nothing bad gets in.
The likely result is a model that **keeps failing the gate** (keys and far objects drop by more than 5 points), so it never gets
promoted. **No roadmap change today.** These tasks belong next to tasks 30-35, which exist only in #83 (same reason as 12-13). The
recommendations below are ready to be added by the first research run after #83 is merged. Or Alex can pass them to his project
thread now.

### Recommendations (to add as tasks once #83 is in `main`, after the two from 12-13)

**1. Mix the frozen original training photos back into every grow run, and use each object's own cut-off for replay boxes (small effort, low risk).**
- What: in `grow.grow`, after `add_replay`, add a seeded random sample of the 29d snapshot photos (`loop.prepare_training_photos`
  restores them; `detection_data` samples with their real boxes) equal to **1x the number of new-thing frames** (at least 100,
  at most 600). Keys photos are picked first, so the rarest object is not squeezed out (as in 29b). These photos keep their real
  bottle/keys/shoes labels. They hold no new things, so nothing is mislabelled. For replay boxes in walk frames, replace the fixed
  `REPLAY_SCORE = 0.7` with each object's saved cut-off from `base.thresholds` (23m; fall back to 0.7 when none is saved). Original-
  object detections between 0.3 and that cut-off become **ignore boxes**, not background. Do this the way 29s does: they are left out
  of the targets, and the area is painted with the photo's mean colour (grown 10%) when painting is on. Log one line, e.g. "replay:
  412 original photos (keys 140), 61 replay boxes, 23 unsure boxes ignored".
- Why here: replaying real labelled old data is the standard first defence against forgetting. Pseudo-labels on new photos alone
  leave every missed old object as background (background shift). The RCLPOD study (continual detection on VOC/COCO, 2024-25) shows
  that the replay memory's own missing labels also cause interference. Here that risk is nil, because the snapshot photos are fully
  labelled for the old classes, and Alex's personal things do not occur in internet photos. PseDet (ICLR 2025) shows that one
  fixed pseudo-label cut-off is fragile, and the project already has tuned per-object cut-offs. One-Shot Replay (AAAI 2023) shows
  that even very small replay sets help. Image replay costs only disk space we already have in Drive.
- Expected gain: the gold-set gate passes more often, with fewer drops on keys and far objects. Cost: about 2x photos per grow
  epoch. Effort: ~50 lines + tests. Licence: own code.
- Tests (CPU, tiny generated data): with a fake snapshot, the grow training list contains the requested number of snapshot
  samples, keys first, with their real boxes, and is identical for the same seed. A replay detection at 0.6 with a saved cut-off of
  0.55 becomes a label, and one at 0.4 becomes an ignore box (not in targets). With no snapshot, behaviour is exactly as today plus one log line.

**2. Train grow runs with the main recipe (`detector.train_detector`), not a second loop (small-medium effort, low risk).**
- What: make `grow.train` a thin wrapper that calls `train_detector(..., init_state=<expanded state>, val_samples=<held-back day>,
  resume_path=<Drive claudeknows_models/my_things/resume.pt>, keep_resume=True)` with the class list from `class_list`. This needs
  `train_detector` to accept `classes` (default `OBJECT_NAMES`), passed on to `build_detector(len(classes))`. The grow run then gets
  mixed precision, warm-up + cosine, early stopping on validation, resume after a Colab disconnect, and the same box-aware
  augmentation (rotation, zoom crop, phone-camera effects if on). Keep `grow.train`'s signature so the notebook does not change.
- Why here: grow runs will grow (30 photos per object, then more), on the same free T4 that disconnects. The main recipe already
  solved those problems (23n resume, 29l, 29p). A second loop will drift from it, and every later fix would have to be made twice.
  Validation on the held-back day also stops wasted epochs. Today's fixed 12 epochs at a full learning rate of 0.005 from a trained
  model is the setting most likely to forget.
- Expected gain: faster and steadier grow runs that survive disconnects, and fewer gate failures. Effort: ~60 lines, mostly tests
  (one tiny 4-class run). Risk: low, because the gold-set gate is unchanged.

### Considered but not recommended
- **Freeze everything but the classifier (the "stability-plasticity asymmetry" finding, arXiv 2504.10214):** box-finding parts barely
  need retraining, so freezing them cuts forgetting. It is shown for DETR-type detectors with big pretraining. Freezing our
  small MobileNet's RPN/box head would likely hurt finding Alex's new things. Worth one ablation later, not now.
- **Distillation from the old model (ERD and similar):** a well-known anti-forgetting tool, but it needs the old model kept in
  memory during training (T4 memory and code complexity). Recommendation 1 gets most of the benefit with real labels.
- **Generative replay (SDDGR, Stable Diffusion pictures of old objects):** heavy for free Colab, and the model licences need
  checking. We already have real photos.
- **New detectors / depth:** nothing new and permissive since 12-13 (RF-DETR N-L and D-FINE Apache-2.0; easydetect, a D-FINE
  wrapper, is also Apache-2.0 but young; Depth Pro 2 is research-only; DepthART and ZipDepth still have no confirmed weights or licence).

### For Alex to decide
- **Before or after merging #83:** you can paste the two recommendations above (and the two from 12-13) into your project thread
  and ask it to add them to #83 now. Otherwise the first research run after #83 is merged will add them as tasks.
- Still open: how to merge #82/#84/this PR and #83 (12-13: merge this one, then ask your project thread to "update PR #83 with main
  and fix the conflicts"); SigLIP 2 (12-13); fingerprint switch (12-13); moving 29q/29s before 29o (12-09); hard photos in the gold
  set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo: PR #83 branch `claude/project-thread-epgupl`: `claudeknows/grow.py` (`REPLAY_SCORE = 0.7`, `build_frames` uses only memory
  sightings, `train` = plain SGD + cosine, 12 epochs, mirror only, no AMP/validation/resume; `should_promote` gold gate).
  This branch: `claudeknows/loop.py` (`prepare_training_photos`, 29d snapshot), `claudeknows/detector.py` (`train_detector`,
  `model.thresholds`).
- PseDet, pseudo-labelling for incremental detection (ICLR 2025; threshold sensitivity, score drift between steps):
  https://iclr.cc/virtual/2025/poster/30145 ; https://proceedings.iclr.cc/paper_files/paper/2025/file/3c40417b8dca30c08cc361df5b33ad7e-Paper-Conference.pdf
- De Monte et al., Replay Consolidation with Label Propagation for Continual Object Detection (RCLPOD): https://arxiv.org/abs/2409.05650
- Yang et al., One-Shot Replay: Boosting Incremental Object Detection via Retrospecting One Object (AAAI 2023):
  https://ojs.aaai.org/index.php/AAAI/article/view/25417
- Quality-guided matcher for incremental detection (Mar 2026; background shift as the core issue): https://arxiv.org/abs/2603.01524
- Exploiting Stability-Plasticity Asymmetry in Pretrained Detectors for Incremental Object Detection: https://arxiv.org/abs/2504.10214
- SDDGR, diffusion-based generative replay (CVPR 2024):
  https://openaccess.thecvf.com/content/CVPR2024/papers/Kim_SDDGR_Stable_Diffusion-based_Deep_Generative_Replay_for_Class_Incremental_Object_CVPR_2024_paper.pdf
- Detector licences: https://github.com/roboflow/rf-detr ; https://pypi.org/project/easydetect/0.8.7/ ; Depth Pro 2 S:
  https://huggingface.co/apple/DepthPro2-S
- Note: arxiv.org pages could not be opened from this session (network policy), so paper details come from search summaries.

## 2026-12-13

**Summary.** Twenty-eight pull requests are open. Two of them are the newest, and they are separate lines of work. **#82** (dev,
12-11) contains every earlier dev and research PR. **#83** (Alex's project thread, 12-12) adds the new north star, "open-world
discovery": `discover.py`, `library.py`, `memory.py`, `daily.py`, `grow.py` and the Pi scripts. #83 is built on `main` and does
**not** contain #82. I tried merging the two: they **conflict** in `ROADMAP.md` and `tests/test_notebook.py`. A merge with code
conflicts is not something a research run should do, so I started from #82. Nothing new or permissive came out in detectors or depth
models since 12-09. So today I studied the part of #83 that works without Alex watching: deciding **"this is the same thing I saw
before"** from a picture fingerprint. Today `daily.process_objects` counts a sighting as a known object, without asking, when its SigLIP
fingerprint is at least 0.92 similar to one stored view (`memory.recognise` takes the single nearest view). That sighting is then
added to memory and later becomes a **training box** in `grow.py` (30+ confirmed photos). It is the same self-labelling risk the 10-12
design rules guard against, but with no second labeller and no audit. Two findings matter. (1) A November 2026 study of near-identical
objects found that comparing the **two best candidates** (a margin), instead of a fixed cut-off on the best one, cut false acceptances
of unknown objects from 21.6% to 7.7%. (2) Studies of "is it the same physical object?" search find that **self-supervised
fingerprints (DINOv2)** are stronger than text-trained ones (CLIP/SigLIP) for near-identical items. SigLIP learns "what kind of
thing", which is right for naming but blurs "my bottle" vs "another bottle". **No roadmap change today.** The tasks these findings
lead to belong next to tasks 30-35, which exist only in #83. Adding them here would add a third conflict. They are written below,
ready to be added by the first research run after #83 is merged.

### Recommendations (to add as tasks once #83 is in `main`)

**1. Auto-count a sighting only when the best match clearly beats the runner-up, and audit a few auto-counts (small effort, low risk).**
- What: `memory.recognise(vec)` returns the best owner, its similarity, and `margin` = best similarity minus the best similarity of any
  *other* owner (the IGNORE owner counts as an owner). `daily.process_objects` counts a sighting without asking only if
  `sim >= SURE (0.92)` **and** `margin >= SURE_MARGIN` (start 0.04). Otherwise it becomes an "Is this your X?" question as today. Also,
  one in ten auto-counted sightings (seeded, at most 2 per day, inside the 15-question cap) is asked anyway as an **audit question**,
  marked `"audit": true`. A "no" removes that sighting and its stored fingerprint, and the morning summary shows "auto-count checks:
  N right of M". `grow.py` uses only owners whose audit "no" rate is at most 20% once they have 5 or more audits. Log every decision's
  `sim` and `margin` in the question/sighting record so the cut-offs can be tuned later from Alex's answers.
- Why here: auto-counted sightings skip Alex and go straight into training photos for `my_things.pt`. A single nearest-view cut-off
  has two known failure modes. Two similar objects (two bottles, two pairs of trainers) both clear 0.92. And each wrong auto-count adds
  its fingerprint to memory, so the next wrong match becomes easier (drift). The margin rule is the standard fix in instance retrieval
  (it is Lowe's ratio-test idea applied to whole objects). The audit is the 10-12 rule "a fixed check that the loop cannot change",
  applied to the new loop.
- Expected gain: far fewer wrong objects in `grow.py`'s training data. The Doppeldwarf study saw false acceptances fall about 3x. Cost:
  a few more questions per day (still capped at 15). Effort: ~40 lines + tests. Licence: own code.
- Tests: two stored owners at 0.93 and 0.92 -> asked (margin 0.01); one at 0.95 and the next at 0.80 -> auto-counted; the IGNORE owner
  as the runner-up blocks an auto-count; the audit sample is reproducible with a seed and respects the cap; an audit "no" removes the
  stored fingerprint.

**2. Measure whether a DINOv2 "identity" fingerprint groups and recognises Alex's objects better than SigLIP (measure first, medium effort).**
- What: keep SigLIP for **naming** and the internet photo library (text matching needs it). Add `facebook/dinov2-small` (ViT-S/14, 22M
  parameters, Apache-2.0, ~90 MB, CLS token, L2-normalised, crops resized to 224) as a second fingerprint, stored next to the SigLIP
  one in memory and in questions. Do not change any decision yet. After about two weeks of answers, a report cell in
  `daily_discovery.ipynb` uses Alex's answers as ground truth ("yes"/typed name = same owner, "not a thing"/different name = not).
  For each fingerprint, and for their average, it reports: how often the nearest stored view has the right owner (top-1), and the
  share of wrong auto-counts at the cut-off that gives the same number of auto-counts. Switch `recognise` and `group_sightings` to the
  better fingerprint only if top-1 improves by at least 5 points on 50+ answered objects (Alex's choice; see below).
- Why here: everything in phases 3-4 depends on "same physical object" decisions. The evidence says self-supervised fingerprints
  are better at exactly this. In the Doppeldwarf study, frozen DINOv2 got 93.1% top-1 on near-identical statues, against ~83% for CLIP,
  and lost less accuracy as the pool of candidates grew. The 2026 EPIC-Kitchens object re-identification study used household objects
  filmed by a moving camera, like Alex's walks; its best pipeline combined DINOv2 with CLIP fingerprints. But CVPR 2025's ILIAS
  benchmark found SigLIP *better* than DINOv2 overall on many kinds of objects. So the answer depends on the data, and Alex's own
  answers are the only fair judge.
- Cost: one extra small model pass per crop (seconds per walk on a T4). Risk: none to decisions until the switch. Licence: DINOv2 code
  and weights Apache-2.0. Do **not** use DINOv3 (see below).

### Considered but not recommended
- **DINOv3 fingerprints:** a little better than DINOv2 in the studies, but released under Meta's own "DINOv3 License", not Apache.
  Commercial use is allowed, but it has trade-control and military-use limits, an indemnity, termination with forced deletion, and
  pass-on duties. Not worth the legal question for a small gain.
- **SAM 3 masks + feature fusion + re-ranking (the EPIC-Kitchens pipeline):** +7.5 mAP there, but it is a heavy pipeline (SAM 3 under
  its own licence, several models per crop) for the free Colab tier. Revisit only if recommendation 2 shows fingerprints are the
  bottleneck.
- **Keypoint re-checking (LightGlue/LoFTR) of the best candidates:** +3-4 points top-1 in Doppeldwarf, but it adds a model and
  complexity. The margin rule gets most of the safety for free.
- **New detectors / depth:** nothing new and permissive since 12-09. RF-DETR N-L stays the Apache-2.0 option. Ultralytics' YOLO26
  (and its new depth variants) are AGPL-3.0, which is not OK for closed commercial use.

### For Alex to decide
- **The two newest PRs conflict.** #82 (all the dev and research work since 11-19) and #83 (discover anything) both change
  `ROADMAP.md` and `tests/test_notebook.py`, so after you merge one, GitHub will say the other "has conflicts". Easiest path:
  merge this PR (it includes #82), then ask Claude in your project thread to "update PR #83 with main and fix the conflicts"; after
  that, #83 can be merged normally.
- **SigLIP 2 instead of SigLIP** for naming and the internet library (`google/siglip2-base-patch16-224`, Apache-2.0, same size). The
  SigLIP 2 paper reports better zero-shot naming and retrieval than SigLIP across the board, with the biggest gains at this B/16 size.
  It is a model choice made in your thread, so it is your call. If yes: it must be given `max_length=64` explicitly (its tokenizer
  does not set it, and without it text matching silently breaks), and the internet library must be rebuilt once (fingerprints from
  different models cannot be mixed).
- **Switching fingerprints** (recommendation 2), once the comparison has numbers.
- Still open from earlier: moving 29q/29s before 29o (12-09); hard photos in the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth
  Anything V3 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo: PR #83 branch `claude/project-thread-epgupl`: `claudeknows/memory.py` (`RECOGNISE = 0.85`, `recognise` = single nearest
  view), `claudeknows/daily.py` (`SURE = 0.92`, auto-counted sightings added to memory), `claudeknows/discover.py` (`SAME_OBJECT = 0.88`,
  `SIGLIP_MODEL = google/siglip-base-patch16-224`), `claudeknows/grow.py`. Merge test of #82 + #83: conflicts in `ROADMAP.md`,
  `tests/test_notebook.py`.
- Kargin, Which Dwarf Is This? Doppeldwarf-306 and Near-Identical Instance Retrieval (Nov 2026; DINOv2 93.1% top-1, margin rejection
  21.6% -> 7.7%): https://arxiv.org/abs/2611.27490v1 and code (MIT) https://github.com/turhancan97/doppeldwarf-306
- Klepachevskyi et al., Zero-Shot Object Re-Identification in Egocentric Kitchen Videos via Multi-Stage SAM3 Feature Fusion (May 2026;
  52.8% vs 45.3% mAP, fuses SAM3 + DINOv2 + CLIP): https://arxiv.org/abs/2605.26383
- Kordopatis-Zilos et al., ILIAS: Instance-Level Image retrieval At Scale (CVPR 2025): https://vrg.fel.cvut.cz/ilias/ and
  https://openaccess.thecvf.com/content/CVPR2025/html/Kordopatis-Zilos_ILIAS_Instance-Level_Image_retrieval_At_Scale_CVPR_2025_paper.html
- Tschannen et al., SigLIP 2 (2025): https://arxiv.org/abs/2502.14786 ; model card (Apache-2.0)
  https://huggingface.co/google/siglip2-base-patch16-224 ; transformers docs (padding="max_length", max_length=64, lowercase):
  https://huggingface.co/docs/transformers/model_doc/siglip2 ; missing-padding failure report:
  https://mixpeek.com/guides/why-siglip-2-text-to-image-search-results-are-bad
- DINOv3 License: https://ai.meta.com/resources/models-and-libraries/dinov3-license
- Detector licences: https://github.com/roboflow/rf-detr ; https://playground.roboflow.com/models/ultralytics/yolo26

## 2026-12-09

**Summary.** Twenty-four pull requests are open. The newest, #79 (research 12-08), already contains all the others (#78 back to
#55), so I started from it. The dev routine builds **29m** next, then 29n-29r. Their plans still match the code, and nothing new
and permissive came out in detectors or depth models (details below). So today I checked **the internet labels themselves**, the
way 12-08 checked the split. I streamed the real Open Images label and box files and repeated the downloader's pick. In detection mode,
`find_candidates` keeps a photo's own-object boxes only if both sides are at least 3% of the photo (`MIN_BOX_SIDE`) and the box is not
"group-of" (a crowd of objects in one box) or a drawing. The skipped objects stay in the photo **with no label**. For **shoes**, **47%
of the candidate photos** have such dropped Footwear boxes: about **2,900 dropped shoes next to about 4,000 kept boxes** (often the
feet of people further back in a street photo). Another 5% have group-of shoe boxes. For water bottles it is 8% (407 dropped boxes)
and 2%. Two effects follow. (1) Training teaches those small shoes as background, which works against the "near *and far*" goal.
(2) Scoring counts a *correct* detection of one of them as a false alarm. That lowers the shoes test score and the "far (small)"
row, pushes the 23m shoes cut-off up, and would make the new mistake breakdown (29r) blame "false alarms on the background".
The Open Images rules themselves say group-of boxes count as found when any detection lands inside, not as background. A
missing-label study shows erased labels cost several mAP points. **One roadmap change:** new task **29s**, which keeps the dropped
boxes as "ignore" boxes. Scoring always skips detections on them (a fix to the measurement). Painting them out in training is an
optional switch to A/B through 29o.

### Recommendations

**1. Keep Open Images' small and grouped boxes as "ignore" boxes: not objects, not background (new task 29s; small effort, low risk).**
- What: the box rows the downloader already reads, and today throws away, are saved per photo in `web/ignore_boxes.json`. The file is
  separate, so `boxes.json`, the OWLv2 steps and the 29d snapshot stay as they are. There is also a one-off command for photos that
  are already downloaded. (b) Scoring: an extra detection lying at least 50% inside an ignore box is neither a hit nor a false alarm.
  This is the Open Images group-of rule (intersection over the detection's area > 0.5), applied in AP, the 23m cut-off sweep, the
  ranges, the stress views and 29r. (c) Training, off by default: `--paint-ignored` fills each ignore box (grown 10%) with the
  photo's mean colour before augmentation. Photos where that would cover more than 30% are skipped. It is judged as one more 29o
  experiment.
- Why here: shoes are the object with the most of these boxes, and far/small objects are exactly what walk frames will be full of.
  Today the training data says "a 20-pixel shoe is background" in half of the shoe photos, and the test counts the model wrong when it
  finds one. Painting is the simple way to get "ignore" behaviour from torchvision's Faster R-CNN, which has no ignore-region
  option. The few-shot LVC paper (already in this log, 11-07) got +4.4 nAP from treating unverified objects as ignore regions instead
  of background. The background-recalibration paper found that erasing 50% of labels costs about 9 mAP points that a missing-label
  fix wins back. Our share of unlabelled shoes is in that range.
- Why not simply keep the tiny boxes as real labels (set `MIN_BOX_SIDE` to 0)? Under ~20 px they are below the smallest anchor
  (32 px) on the coarse (stride 16 and 32) feature maps this MobileNet FPN uses, so they would be hard, noisy positives. Ignoring them is the
  cautious middle. It can be revisited if 29r shows many "missed (small/far)" shoes.
- Expected gain: (b) no model change. The shoes test score and "far" row become fair, probably a few points higher, and the
  cut-offs and 29r verdicts become trustworthy. (c) Unknown, plausibly a few points on shoes. That is why it is off by default and judged
  by 29o. Effort: ~80 lines + tests. Cost: no extra GPU time; the one-off command streams one 2 GB file (~4 min). Risk: low (with
  no ignore file everything is byte-identical to today; `EVAL_VERSION` keeps old and new scores from being compared).
- Licence: own code; Open Images boxes are CC BY 4.0 and already used.
- How to build it: see roadmap 29s.

### Considered but not recommended
- **Other bottles labelled "water bottle":** every Bottle box in a water-bottle-labelled photo becomes `water_bottle`. Measured: 49 of
  1,132 candidates (4%, 8% of boxes) also carry wine/beer/alcohol labels, 15% carry "Soft drink", and the 14% of photos with 4+
  bottle boxes hold 43% of all bottle boxes. In a 12-photo sample of those, about a third showed wine/beer bottles, crushed
  bottles on the ground, a bottle wall or a shop shelf. Single-box photos looked clean. Filtering (drop alcohol-labelled photos,
  cap at 3 boxes) would change which photos are downloaded and force a 29d snapshot rebuild. Better to wait for 29r: if water bottles
  show many false alarms or wrong names on Alex's gold photos (wine bottles in the kitchen), revisit.
- **Copying human Footwear boxes into water-bottle photos** instead of relying on OWLv2's fill-in (23c): only 35 of 1,132 water-bottle
  candidates (3%) have usable Footwear boxes, so it is not worth a task.
- **Metric3D v2 ViT-Small (metric depth):** the code is BSD-2, but the weights' licence is not stated. It would also replace your chosen
  Depth Anything V2 Small. Not recommended.
- **New detectors / depth:** nothing new and permissive since 12-08 (RF-DETR N-M stays the Apache-2.0 option, XL/2XL under a
  separate licence; Depth Pro 2 stays research-only).

### For Alex to decide
- **Merging:** nothing has been merged into `main` since 11-19, so 24 pull requests are now waiting. Merging only the newest one
  (today's) brings in all of them at once, and the others close automatically.
- **Order:** 29q (12-08) and 29s both change how test scores are counted, so it is cleanest to build them before 29o's experiments
  start saving verdicts. They sit after 29r as the rules require. If you agree, you can move 29q and 29s up to just before 29o.
- Still open from earlier: hard photos in the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small
  (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Own measurement (this session): streamed `oidv7-train-annotations-human-imagelabels.csv` and `oidv6-train-annotations-bbox.csv`
  from storage.googleapis.com/openimages. Water bottle: 1,892 photos labelled Water bottle, 1,132 with at least one kept Bottle box
  (the downloader's candidate pool), 2,560 kept boxes; 95 photos with 407 boxes dropped as thinner than 3%, 20 with group-of
  boxes. Shoes: the first 1,200 photos (ID order) with a kept Footwear box, 3,995 kept boxes; 568 photos (47%) with 2,872 dropped
  thin boxes, 57 (5%) with group-of boxes. Contact sheets of 36 sampled photos checked by eye.
- Repo: `claudeknows/openimages.py` (`find_candidates`: skips `IsGroupOf`/`IsDepiction` rows and, with `all_boxes`, boxes under
  `min_box_side`), `claudeknows/detection_data.py` (`MIN_BOX_SIDE = 0.03`, `download_object`, `DetSample`),
  `claudeknows/detector.py` (`average_precision` counts every unmatched prediction as a false alarm; `IMAGE_SIZE = (640, 960)`).
- Open Images detection evaluation rules (group-of boxes, non-exhaustive labels): https://storage.googleapis.com/openimages/web/evaluation.html
- Zhang et al., Solving Missing-Annotation Object Detection with Background Recalibration Loss (2020): https://arxiv.org/abs/2002.05274
- Kaul et al., Label, Verify, Correct (ignore regions, +4.4 nAP): https://arxiv.org/pdf/2112.05749
- Sampling techniques for large-scale detection (Open Images is sparsely annotated; ignore rather than treat as background):
  https://arxiv.org/pdf/1811.10862
- Metric3D (code licence BSD-2, weights licence not stated): https://github.com/YvanYin/Metric3D
- RF-DETR licences: https://github.com/roboflow/rf-detr

## 2026-12-08

**Summary.** Twenty-three pull requests are open. The newest, #78 (dev 12-07, task 29l), already contains all the others (#77 back to
#55), so I started from it. The dev routine builds **29m** next (Wed 12-09), then 29n, 29o and 29p. Their plans still match the code,
so I changed none of them. The scan of new detectors and depth models found nothing new and permissive (details below). Instead I looked at
**how honest the test score is for the internet photos**, and measured it directly. `split_detection` treats every Open Images photo
as its own unit, but many photos come from the same Flickr photographer: often the same event, room, keyring or product shoot,
taken minutes apart. I streamed the real Open Images label, box and photographer files and repeated the downloader's pick (first
candidates in ID order). For **keys**, 38% of the 600 candidate photos share a photographer with another candidate, and one
photographer alone has **33** keychain photos. In a random 80/20 split, **about 35% of key test photos have a same-photographer
"sibling" in training**. For water bottles it is 16% and for shoes 9%. So the keys score, which every queued keys experiment (29m, 29n) will be judged by,
is partly a "have I seen this photographer's keyring before" score. This is the same leak that 23h fixed for Alex's videos (same
room), this time on the internet side. Published leakage studies find that near-duplicates across splits inflate test scores (up to 10% leaked images
in common vision datasets; 5-30% inflated accuracy when one subject's images are split per image). The second gap: the report gives
mAP numbers but never says **what kind of mistake** the model makes (missed objects, loose boxes, wrong object name, false alarms on
the background). With small data and five optional experiments queued, that is what tells Alex which experiment matters. The standard
tool for this is TIDE (ECCV 2020, MIT licence). **Two roadmap changes:** new tasks **29q** (group internet photos by photographer
in the split) and **29r** (a plain mistake breakdown in the report), both after 29p.

### Recommendations

**1. Keep each photographer's internet photos on one side of the split (new task 29q; small effort, low risk, measurement only).**
- What: `openimages.write_credits` already streams the Open Images metadata file (it has `AuthorProfileURL`). Also write
  `web/photographers.json` (`{image_id: profile URL}`) from the same rows, at no extra download cost. `scene_groups` then gives web photos
  whose photographer has 2+ photos *in the same object folder* one shared unit (`"photographer:<folder>:<sha1 of the URL>[:8]"`),
  and `_split_detection` applies that mapping to web samples too (today it remaps only `source == "own"`). Every caller (train/test,
  validation split, retrain, owlquery) already goes through `scene_groups` + `split_detection`, so they all get it. `_group_key`
  (bootstrap ranges) uses the same unit, so a photographer's photos are resampled together.
- Why here: measured above. Keys are the weakest object and the one most experiments target; a 35% leak means the keys test score
  and the validation score used for early stopping and cut-offs (23a, 23m) are optimistic. This leak also favours the
  wrong changes: an option that helps the model memorise one photographer's keyring looks like a win.
- Expected gain: no accuracy gain. The keys test score will probably *drop* a few points, and that lower number is the honest one. Every A/B verdict on
  keys after that is more trustworthy. Effort ~40 lines + tests. Risk: low. It changes which photos are test photos, so scores
  before and after this change are not comparable (see roadmap: one log line, and 29o verdicts must record the split version).
- Licence: own code; Open Images metadata (CC BY 4.0 annotations), already used for the credits file.
- Not recommended (yet): capping photos per photographer in training (e.g. at most 5 of the 33). Keys are scarce and it would cut
  key photos further; revisit if 29r shows keys failing on everything except that photographer's style.
- How to build it: see roadmap 29q.

**2. Say what kind of mistakes the model makes, per object (new task 29r; small effort, no risk, report only).**
- What: a TIDE-style breakdown at each object's saved score cut-off (23m; 0.5 if none). For each ground-truth box: *found* (same name,
  IoU >= 0.5), *loose box* (same name, best IoU 0.1-0.5), *called another object* (another name, IoU >= 0.5), *missed* (nothing
  near it; also split by size bin). For each extra detection: *duplicate* (overlaps an already-found box), *on the background*
  (IoU < 0.1 with every box). Thresholds 0.5 / 0.1 and the check order (loose, wrong name, duplicate, background) are TIDE's defaults
  (`tidecv/quantify.py`). The report then names the biggest problem per object in one line, with a hint about which
  existing switch targets it (missed small objects -> 29m / zoom crops; loose boxes -> label quality, look at the contact sheet;
  background -> background-only photos `--neg-frac`; wrong name -> nothing queued, tell Alex).
- Why here: mAP alone can't say *why* keys are weak. The answer decides which queued experiment is worth an evening of free GPU,
  and it fits 29o's "one experiment per session" budget. It also shows whether OWLv2's loose key boxes (they become
  training labels) are the problem rather than the detector.
- Expected gain: none directly; better choices about what to try. Effort ~60 lines + tests, no new dependency (TIDE's package
  needs COCO-format files and is no longer actively developed; the counting rules are short to write ourselves). Cost: runs on
  predictions the report already makes, so zero extra GPU time. Licence: own code (TIDE is MIT if anyone wants to compare).
- Honest limit: counts at one cut-off, not TIDE's full "mAP if this error were fixed" numbers. With a few hundred test boxes that is
  plainer and steady enough. With few boxes per object the counts are small, so the line shows the box count next to them.
- How to build it: see roadmap 29r.

### Considered but not recommended
- **Near-duplicate image search with CLIP/DINOv2 embeddings** (as in the 2025 leakage study and a 2026 camera-trap paper): catches
  duplicates across photographers too, but needs a model download and GPU time. Grouping by photographer catches most of the risk for
  free. Revisit only if 29r shows suspiciously perfect test photos.
- **Capping photos per photographer:** see recommendation 1; it would cut scarce key photos.
- **New detectors:** nothing new and permissive since 12-07 (RF-DETR N-L stays the Apache-2.0 option; DEIM Apache-2.0 but older;
  Ultralytics models stay AGPL-3.0).
- **Depth:** nothing new. MetricAnything and DepthART still have no confirmed licence or small weights; Depth Pro 2 S is
  research-only (12-07).

### For Alex to decide
- **Order:** 29q changes which internet photos are test photos, so it would be cleanest to build it *before* 29o's experiments
  start saving verdicts (otherwise the first verdicts get re-run once). I placed it after 29p as the rules require; if you agree,
  you can move 29q up to just before 29o in ROADMAP.md (or tell the dev routine to).
- Still open from earlier: hard photos in the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small
  (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Own measurement (this session): streamed `oidv7-train-annotations-human-imagelabels.csv`, `oidv6-train-annotations-bbox.csv` and
  `oidv6-train-images-with-labels-with-rotation.csv` (column `AuthorProfileURL`) from storage.googleapis.com/openimages, took the
  first candidates in ID order as `find_candidates`/`download_object` do (water bottle: label + Bottle box, 300 of 1,183; keys: all
  615 Key/Keychain-labelled, 600 with metadata; shoes: first 300 Footwear-boxed), 20 random 80/20 splits. Water bottle: 267
  photographers for 300 photos, 16% of test photos have a same-photographer train photo. Keys: 436 for 600, 35%, largest 33.
  Shoes: 283 for 300, 9%. (Only ~20-30% of key photos download, so the real numbers vary a little.)
- Repo: `claudeknows/detection_data.py` (`scene_groups`: "Open Images photos stay one group each"; `_split_detection` remaps only
  own samples), `claudeknows/objects.py` (`split_by_group`), `claudeknows/detector.py` (`_group_key`, `build_report`, `_match`,
  `cutoff_table`), `claudeknows/openimages.py` (`write_credits` already reads the metadata rows).
- Data Leakage in Visual Datasets (2025; hard and soft leakage, up to 10%): https://arxiv.org/html/2508.17416v1
- Grouped splitting of bursts of near-identical images (2026 camera-trap fine-tuning study): https://arxiv.org/pdf/2610.32573
- Bolya et al., TIDE: A General Toolbox for Identifying Object Detection Errors (ECCV 2020): https://arxiv.org/abs/2008.08115 ;
  code (MIT, thresholds 0.5 / 0.1, check order): https://github.com/dbolya/tide ,
  https://raw.githubusercontent.com/dbolya/tide/master/tidecv/quantify.py
- RF-DETR licences: https://github.com/roboflow/rf-detr ; DEIM: https://playground.roboflow.com/models/intellindust-ai-lab/deim
- MetricAnything: https://arxiv.org/abs/2601.22054 ; Depth Pro 2 S: https://huggingface.co/apple/DepthPro2-S

## 2026-12-07

**Summary.** Twenty-one pull requests are open; the newest, #76 (research 12-06, new task 29o), already contains all the others
(#75, #74, #73, #72, #71, #70, #69, #68, #67, #66, #65, #64, #63, #62, #61, #60, #59, #58, #57, #55), so I started from it. The dev
routine builds **29l** today (Mon 12-07), then 29m, 29n and 29o; their plans still match the code, so no change there. Today's scan of
new models and library releases found nothing to adopt (details below), so I looked at a practical risk that grows once 29o spreads
experiments over many Colab sessions: **what happens when Colab gives Alex no GPU.** On the free tier a GPU is not guaranteed; after
heavy use Colab says it "cannot connect to a GPU backend" and offers **"Connect without GPU"** (forum reports: access usually returns
within about a day). Both training notebooks only *print* `GPU available: False` and carry on. On a CPU the detector training
(640x960 photos, ~15 rounds) would take many hours, almost certainly longer than the session lasts; in the learning loop a candidate
would be trained without mixed precision (AMP is on only on CUDA), i.e. not quite the recipe the saved noise floor was measured with;
and with 29o an experiment could start on CPU and use up a whole "one experiment per session" slot. **One roadmap change:** new
task **29p**, a GPU check at the top of the two training notebooks that stops "Run all" with a plain message (override flag for the
rare case Alex really wants CPU), and the GPU name recorded with each trained model.

### Recommendations

**1. Stop before training when the session has no GPU, and record which GPU trained each model (new task 29p; tiny effort, very low risk).**
- What: in the first code cell of `spatial_colab.ipynb` and `learning_loop.ipynb`, right after the `step` helper, add
  `ALLOW_CPU = False`; if `torch.cuda.is_available()` is False and `ALLOW_CPU` is False, raise `SystemExit` (the same way 29h stops
  "Run all") with a plain message: no GPU in this session; Runtime -> Change runtime type -> T4 GPU; if Colab says you have reached
  its usage limits, try again tomorrow; nothing was changed in Drive. When a GPU is present, print its name and memory
  (`torch.cuda.get_device_name(0)`, `torch.cuda.get_device_properties(0).total_memory`). In `train_detector`, store
  `stats["device"]` (GPU name or "cpu") and `stats["amp"]` and save them in the checkpoint; `retrain`/the loop summary print the
  device line; once 29o is built, its verdict JSON stores the device too. `try_spatial.ipynb` and `gold_set.ipynb` (inference / OWLv2
  only) get a one-line warning instead of a stop ("no GPU: this works but is slower").
- Why here: Alex presses "Run all" and walks away; a CPU session silently burns hours and can leave a half-trained resume file, and
  a CPU-trained loop candidate differs from the recipe the gate's noise floor assumes. 29o will make sessions more frequent, so
  hitting the free-tier limit becomes more likely.
- Expected gain: no accuracy change; avoids wasted sessions and a confusing "it ran all afternoon" result. Effort: ~15 lines + 3
  tests. Risk: very low (with a GPU nothing changes but one print line). Licence: own code.
- How to build it: see roadmap 29p.

### Considered but not recommended
- **Apple Depth Pro 2 (metric, temporally consistent depth for photos and video; small "S" version ~24M parameters, Nov 2026):**
  the weights are under Apple's research-only model licence (non-commercial), so not usable for claudeknows. Depth Anything V2
  Small (Apache-2.0) stays.
- **torchvision 0.28 / 0.29:** 0.28 removed the old video reading API (`torchvision.io.read_video`, `VideoReader`) and 0.29
  deprecates the image decoders in favour of TorchCodec. I checked: claudeknows uses none of `torchvision.io` (frames come from
  ffmpeg/OpenCV, photos from PIL), so no change is needed when Colab upgrades.
- **New detectors:** nothing new and permissive since 12-06 (RF-DETR N/S/M/L stays the Apache-2.0 option; RTMDet is MIT but older).
- **Google Cloud T4 end of support (1 Aug 2027):** applies to Compute Engine and Colab Enterprise configurations, not the free Colab
  tier as far as I can see. Our training is GPU-agnostic (AMP float16 works on T4 and newer GPUs), so nothing to do; recording the
  GPU name (29p) will make any future hardware change visible in the results.
- **Anchor sizes / unfreezing more backbone layers:** checked torchvision's current defaults again (anchors 32-512, 3 of 6
  MobileNet blocks trainable); both were considered on 10-22 and 11-27 and nothing new changes that reasoning.

### For Alex to decide
- Nothing new. Still open from earlier: hard photos in the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small vs V2
  Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo: `notebooks/spatial_colab.ipynb` and `notebooks/learning_loop.ipynb` (first code cell only prints `GPU available`),
  `claudeknows/detector.py` (`train_detector`: device auto-detect, AMP only on CUDA; `build_detector` uses torchvision defaults).
- Colab FAQ (dynamic usage limits, no guaranteed resources): https://research.google.com/colaboratory/faq.html
- Forum reports of "Cannot connect to GPU backend" / "Connect without GPU" and access returning within about a day:
  https://community.deeplearning.ai/t/you-cannot-currently-connect-to-a-gpu-due-to-usage-limits-in-colab/37813 ,
  https://community.deeplearning.ai/t/i-have-reached-usage-limits-in-colab/142750
- Google Cloud T4 end of support: https://docs.cloud.google.com/compute/docs/eol/t4-eos
- Depth Pro 2 (paper and licence summaries): https://arxiv.org/pdf/2611.26603 ; https://huggingface.co/apple/DepthPro2 ;
  https://explainx.ai/blog/apple-depth-pro-2-open-weights-metric-video-depth-focal-length-research-license-2026
- torchvision 0.28 (video IO removed) and 0.29 (image decoders deprecated): https://newreleases.io/project/github/pytorch/vision/release/v0.28.0 ,
  https://newreleases.io/project/github/pytorch/vision/release/v0.29.0
- torchvision Faster R-CNN source (anchor sizes, trainable layers default 3): https://github.com/pytorch/vision/blob/main/torchvision/models/detection/faster_rcnn.py
- RF-DETR licences: https://github.com/roboflow/rf-detr ; https://blog.roboflow.com/best-object-detection-models/

## 2026-12-06

**Summary.** Nineteen pull requests are open; the newest, #75 (dev 12-04, tasks 29j and 29k), already contains all the others
(#74, #73, #72, #71, #70, #69, #68, #67, #66, #65, #64, #63, #62, #61, #60, #59, #58, #57, #55), so I started from it. The dev
routine builds **29l** next (Mon 12-07), then 29m and 29n; their plans still match the code, so no change there. Today I looked
at **how the notebook decides whether an optional training change helped**, because the queue is now full of them: 6b (pasted
objects), 6c (phone-camera effects, 29e), and soon 29l (cool-down), 29m (practise keys more) and 29n (partly hidden). Each one is
a whole extra training of 45-60 minutes, and today `detector compare` says "helped" when the paired range over *test photos*
excludes 0. That range ignores two things: (1) **seed noise**, i.e. two trainings of the *same* recipe with different random
draws already differ (Google's Deep Learning Tuning Playbook: trial variance alone "can produce statistically significant
differences"; a 2026 small-dataset detection study measured a 12-43% coefficient of variation across 3 seeds and treats deltas
under ~1 mAP as ties), and (2) **several experiments judged at once**: with five experiments at 95% each, there is roughly a 1 in 8
chance at least one "helped" is luck. The learning loop's gate already handles (1) with its noise floor (task 27/28), but that
floor is measured on the gold set, which experiments must not use. Also, with five experiments on, one "Run all" would need about
5 hours of free-Colab GPU in a single session (free sessions can be cut well before the 12-hour maximum), and 6b/6c have no
resume file, so a disconnect throws away a whole experiment. **One roadmap change:** new task **29o** (fair, affordable
experiments), placed after 29n. New-model scan: nothing new and permissive this week (RF-DETR N/S/M/L stays Apache-2.0; rfdetr 1.12
moved its tiny Atto/Femto/Pico sizes to a new backbone, still under Roboflow's PML licence, so not for us; YOLO26 is AGPL-3.0).

### Recommendations

**1. Fair, affordable experiments: one per session, resumable, judged against seed noise and corrected for several looks (new task 29o; small effort, low risk).**
- What: (a) each optional experiment in `spatial_colab.ipynb` trains with its own resume file and saves its model and verdict to
  Drive `claudeknows_models/experiments/`; "Run all" runs at most `MAX_EXPERIMENTS_PER_RUN = 1` unfinished experiment and
  prints the saved verdicts of finished ones, so the experiments spread over several days instead of one 5-hour session.
  (b) A one-off **"seed twin"** experiment, run first: the normal recipe trained with `--seed 1` (new CLI flag; the
  validation split must not move) and compared with the normal model. Its difference on each row (validation, your footage,
  stress views) is the "no-change" difference; later experiments only count as "helped" if their gain is also bigger than it.
  (c) `compare` widens its range by the number of experiments judged (Bonferroni: 95% -> 99% for five), so trying more ideas
  does not by itself produce more false "helped" verdicts.
- Why here: our test sets are small (a few hundred photos, a handful of Alex's videos), so a single training pair is noisy; the
  five queued experiments are each "off by default, turn on if compare says helped", so a false "helped" turns on an option for
  good (and also enters the loop's recipe). Free Colab GPU time is the scarcest resource, and resume (23n) already exists, it is
  just not used by the experiment steps.
- Expected gain: no mAP by itself; it protects every later decision (fewer wrong "turn it on" calls, which would otherwise cost
  points silently) and stops losing an hour of GPU per disconnect. One seed twin costs one extra training, once per data snapshot.
- Effort: ~60 lines + notebook cells + tests. Risk: low (with k = 1 and no seed-twin file, `compare` prints exactly today's lines
  plus one note). Licence: own code only.
- Honest limit: one seed pair is a rough noise estimate (the 11-14 entry showed a 5-seed estimate is much steadier). It is a
  floor, not a full test; the loop gate keeps its 5-seed gold floor. If Alex later has spare GPU time, more seed twins can be added
  to the same file (keep the largest difference).
- How to build it: see roadmap 29o.

### Considered but not recommended
- **Short "screening" runs (e.g. 5 epochs) for experiments:** the Tuning Playbook allows short runs for exploration, but our
  changes (cool-down, erasing, repeat sampling) act late in training or need the full schedule to show; a short run would judge
  the wrong thing.
- **Train all options on together, then drop one at a time:** fewer runs only if the bundle helps, and options interact (e.g.
  erasing + phone effects both corrupt pixels); one at a time against a fixed baseline is clearer for a small project.
- **Layer-wise learning rates / freezing more of the backbone:** the evidence for small detection data is mixed (a Tartu thesis
  finds fine-tuning more layers still helps, with a smaller edge on less data; RarePlanes saw no gain from freezing); the 11-27
  entry already rejected progressive unfreezing. Not worth an experiment slot.
- **Depth Anything 3 metric:** the only metric DA3 checkpoint is Large (0.35B, Apache-2.0, needs the focal length); DA3-Small is
  relative/multi-view only. Too big for a quick per-photo step next to V2 Small; nothing new to decide.
- **torchvision 0.25 / 0.26 (torch 2.10 / 2.11):** both described as small releases; nothing found that touches the Faster R-CNN
  or v2-transform code we use. The existing tests are the right guard when Colab upgrades.

### For Alex to decide
- Nothing new. When the experiments start, the notebook will tell you which one it ran that day and keep the results in Drive; you
  only need to switch on the ones it says "turn on".
- Still open from earlier: hard photos in the gold set (11-26); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small
  (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo: `claudeknows/detector.py` (`compare_checkpoints`, `compare_runs`, `paired_differences` 95% range, `verdict`,
  `degrade_decision`, `main`: no `--seed` flag), `notebooks/spatial_colab.ipynb` (steps 5, 6b, 6c: "about 45-60 minutes EACH",
  no `--resume` on 6b/6c), `claudeknows/retrain.py` (gold-set noise floor, 5 seeds).
- Google Research, Deep Learning Tuning Playbook (trial variance; run the best trial N times; incremental changes against a
  baseline): https://github.com/google-research/tuning_playbook
- Seed variance in small-dataset detection fine-tuning (3 seeds, 12-43% CV, deltas < ~1 mAP read as ties):
  https://arxiv.org/pdf/2609.11310 ; Roboflow100-VL (10 seeds per dataset, high per-dataset variance): https://arxiv.org/pdf/2505.20612
- Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks (MLSys 2021): https://arxiv.org/abs/2103.03098
- Bonferroni correction: https://en.wikipedia.org/wiki/Bonferroni_correction
- Colab FAQ (free sessions up to 12 h, limits vary, not guaranteed): https://research.google.com/colaboratory/faq.html
- Fine-tuning depth vs dataset size (Tartu thesis): https://dspace.ut.ee/items/0ee00175-ba34-4ae5-8944-b4cee9c8b680 ;
  RarePlanes (freezing did not help): https://arxiv.org/pdf/2006.02963
- RF-DETR licences and 1.12 notes: https://github.com/roboflow/rf-detr ; https://blog.roboflow.com/best-object-detection-models/
- Depth Anything 3 Small model card (Apache-2.0, relative/multi-view): https://huggingface.co/depth-anything/da3-small
- torchvision 0.26 release (small release, torch 2.11): https://newreleases.io/project/pypi/torchvision/release/0.26.0

## 2026-12-03

**Summary.** Eighteen pull requests are open; the newest, #73 (dev 12-02, tasks 29h and 29i), already contains all the others
(#72, #71, #70, #69, #68, #67, #66, #65, #64, #63, #62, #61, #60, #59, #58, #57, #55), so I started from it. The dev routine builds
**29j** next (Fri 12-04); its plan still matches the code (`selflabel.agree` passes raw OWLv2 boxes; `autobox.nms` exists), so no
change there. Today I looked at Alex's third goal, **"any position, including partly hidden"** (he plans to film objects partly
hidden), and found a gap no earlier entry covered: **nothing in training ever hides part of an object.** `train_transform` flips,
turns, zooms, shifts, warps, colours and (29e) blurs, but every object stays fully visible, and `CompositePaste` deliberately
rejects any paste that overlaps an existing box by more than 10%. Open Images photos are mostly clean, uncluttered shots, while keys
on a real table are half under a wallet and shoes half under a chair. The standard, cheap fix is **object-aware random erasing**:
cover a random patch *inside* a box, keep the label. It has a long track record (Random Erasing, VOC: Fast R-CNN 74.8 -> 76.2 mAP;
GridMask on COCO Faster R-CNN about +0.9 AP at a normal schedule and more on long schedules, i.e. it helps most when a model would
otherwise over-fit, which is our small-data case) and a 2025 study (BBoxCut) that masks parts of ground-truth boxes with
**torchvision's Faster R-CNN**: 51.1 -> 53.9 mAP, beating plain whole-image Cutout (51.3) and region-aware random erasing (52.2).
**One roadmap change:** new task **29n**, off by default, judged with the existing `detector compare`, plus a fixed "partly hidden"
stress view in the report so the effect is measurable on test photos. New-model scan: still nothing new and permissive (RF-DETR
Nano-Large stays the Apache-2.0 option; YOLO26 and the new YOLOE-26 come from Ultralytics, AGPL-3.0).

### Recommendations

**1. Hide part of an object in some training photos: object-aware random erasing (new task 29n; small effort, low risk, off by default).**
- What: after all geometric steps (so boxes are final), with chance `hide_p` per photo, for each box with both sides >= 32 px and
  chance 0.5, paint ONE rectangle inside the box covering 10-35% of the box area (aspect ratio 0.3-3.3, as in the Random Erasing
  paper), filled with random-noise pixels (or, half the time, a random flat colour). Labels and boxes are unchanged (the object is
  still there, just partly covered, like by another object). Never more than 40% of a box, and never on boxes under 32 px, so a small
  far key is never wiped out while its label stays (the main way this augmentation can hurt).
- Why here: goal 3 ("any position") and Alex's planned "partly hidden" videos; walk frames will be cluttered rooms, while the
  training photos show whole objects. Keys are the object most often partly hidden (under things, in a hand), and copy-paste can't
  teach this because it refuses overlaps (and box-only crops would paste background with them). It is a pixel-only change, the same
  shape as 29e's `degrade`, so it reuses the same patterns (own rng, resume state, recipe entry only when on).
- Expected gain: about 1-3 mAP points overall on a torchvision Faster R-CNN in the published studies, more on occluded objects; for
  us mostly visible on Alex's own cluttered footage and the new "partly hidden" stress view. On clean test photos it may be +-0.
- Effort: ~40 lines + tests. Risk: low (off by default, one paired A/B; the 32 px / 40% limits protect small keys). Cost: negligible
  (a tensor slice per box). Licence: own code; `torchvision.transforms.v2.functional.erase` (BSD-3) or a plain tensor slice. Note:
  do NOT use `v2.RandomErasing` in the box pipeline: in current torchvision it raises an error when given bounding boxes, and it
  erases anywhere in the image, not inside boxes.
- How to build it: see roadmap 29n.

### Considered but not recommended
- **Let pasted objects overlap existing ones (copy-paste occlusion):** Simple Copy-Paste does this with masks and shrinks the hidden
  object's box; with box-only crops we would paste background rectangles and could not fix the covered box. Erasing gives the same
  lesson without wrong boxes.
- **GridMask / whole-image Cutout:** GridMask's biggest gain needs a 4x-long schedule; whole-image Cutout mostly erases background
  (BBoxCut's table: +0.15 mAP only). The box-aware version is the one that targets our problem.
- **Multi-scale input sizes (torchvision `min_size` tuple):** `RandomAffine(scale=(0.5, 1.5))` and 23j's zoom crops already vary
  object size a lot; little extra to gain.
- **YOLOE-26 (open-vocabulary, text and example prompts) as an OWLv2 alternative:** Ultralytics, AGPL-3.0; not for commercial use
  without a paid licence.

### For Alex to decide
- Nothing new. Still open from earlier: hard photos in the gold set (11-26); 29h, 29i (now built in #73), 29j before your first real
  walk; RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small (10-19); SAM 3 as a third labeller (11-07).
- When you film the "partly hidden" videos, a mix helps: some with the object about a quarter hidden, some about half.

### Sources
- Repo: `claudeknows/detector.py` (`train_transform`, `degrade`, `stress_image`, `compare_checkpoints`), `claudeknows/composite.py`
  (`MAX_OVERLAP = 0.1`), `claudeknows/retrain.py` (`recipe_of`), ROADMAP notes of 2026-10-10 ("partly hidden" videos).
- Zhong et al., Random Erasing Data Augmentation (AAAI 2020; image-, object- and image+object-aware variants; VOC 74.8 -> 76.2):
  https://arxiv.org/abs/1708.04896 ; https://ojs.aaai.org/index.php/AAAI/article/view/7000/6854
- BBoxCut (2025; masks parts of ground-truth boxes; torchvision Faster R-CNN 51.14 -> 53.90, FCOS +3.26, DETR +1.9 on GWHD 2021):
  https://arxiv.org/abs/2503.24032
- Chen et al., GridMask Data Augmentation (Faster R-CNN R50-FPN COCO results by schedule): https://arxiv.org/abs/2001.04086
- torchvision `v2.RandomErasing` docs and source (rejects bounding boxes):
  https://docs.pytorch.org/vision/main/generated/torchvision.transforms.v2.RandomErasing.html ;
  https://pytorch.org/vision/main/_modules/torchvision/transforms/v2/_augment.html
- Occlusion in computer vision (Roboflow guide; erasing must not leave labels on fully hidden objects):
  https://blog.roboflow.com/occlusion-computer-vision/
- Few-shot copy-paste with box-only crops (background inside pasted boxes): https://arxiv.org/abs/2206.05730
- RF-DETR licences: https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md ; YOLO26 (AGPL-3.0):
  https://playground.roboflow.com/models/ultralytics/yolo26 ; YOLOE-26: https://arxiv.org/abs/2606.03748
- (arxiv.org was not reachable from this session; paper numbers are from search summaries.)

## 2026-11-30

**Summary.** Fifteen pull requests are open; the newest, #70 (research 11-28), already contains #69, #68, #67, #66, #65, #64, #63,
#62, #61, #60, #59, #58, #57 and #55, so I started from it. The dev routine builds **29g** today. Today I looked at a question no
earlier entry covered: **keys are the rarest object in training, and nothing in the training code makes up for it.** Each epoch
shows every photo once (`DataLoader(shuffle=True)`), so keys (~100-150 Open Images photos vs ~300 bottles and ~300 shoes, before
Alex's footage) get the fewest updates; and the composite paste (on at 0.3 in the spatial notebook) picks a crop uniformly over
all *boxes* (`CompositePaste`: `rng.choice(self.pool)`), and Footwear photos often have two or more boxes while key photos have one,
so pasted objects are mostly shoes. Both standard fixes are cheap and well supported: **repeat factor sampling** (RFS: photos with a
rare object are shown a bit more often; LVIS paper, used in detectron2 and mmdetection) and **pasting rare objects more often**
(Simple Copy-Paste reports its best rare-class result only together with RFS, +8.7 rare-class AP on LVIS; a 2025 paper, E-IRFS,
points out that copy-paste on its own still follows the dataset's class frequencies). **One roadmap change:** new task **29m**,
both as options (off by default), judged with the existing `detector compare` with keys as the object to watch. New-model scan:
still no new Apache-2.0 detector (RF-DETR N-L stays the open option; YOLO26 AGPL-3.0) and no new official Depth Anything release.

### Recommendations

**1. Balance the rare object: repeat factor sampling + class-balanced pasting (new task 29m; small effort, low risk).**
- What: (a) RFS. For each object c, f(c) = share of training photos that contain it; repeat factor r(c) = max(1, sqrt(t / f(c)));
  a photo's factor is the largest r of the objects in it; each epoch a photo is used floor(r) times plus once more with chance
  r - floor(r) (detectron2's `RepeatFactorTrainingSampler`, Apache-2.0, ~20 lines, no new library). (b) Balanced paste: the
  composite step first picks an object class uniformly, then a random crop of that class, instead of a random box.
- Why here: keys are the weakest object and the one Phase 2 worries about most (OWLv2 misses them; 29b, 29f, 29g all exist
  because of it). Every other fix so far improves key *labels*; this one makes the detector *practise* keys more with the labels it
  already has. With the expected counts (keys in ~18% of photos, bottles ~40%, shoes ~45%) and t = 0.5, key photos are shown
  ~1.7x, bottles ~1.1x, shoes 1.05x: a mild nudge, not the heavy oversampling that over-fits small data. Capping r at 3 guards
  against a tiny class being repeated many times (the classic failure of plain class-balanced sampling).
- Expected gain: a few mAP points for keys (evidence is from LVIS-scale data, so the size here is a guess); little change for the
  other two. Effort: ~40 lines + tests. Risk: low (off by default; one paired A/B decides). Cost: epochs get ~10-15% longer.
  Licence: own code following detectron2 (Apache-2.0); torch only.
- How to build it: see roadmap 29m.

### Considered but not recommended
- **Instance-aware RFS (IRFS 2023, E-IRFS 2025):** also count boxes, not just photos. Here that would *raise* shoes (many boxes per
  photo), the opposite of what keys need; plain RFS is the right variant for 3 objects.
- **Class-weighted loss / focal loss in the box head:** changes the loss for every object and interacts with the score cut-offs
  (23m) and the 29f labeller numbers; sampling is the gentler, easier-to-judge change.
- **Generated (diffusion) key images pasted in (X-Paste, Gen-n-Val):** big LVIS gains, but needs a generator in Colab, licence
  checks on every model, and a quality filter; not worth it before 29m's simple version is measured.
- **YOLO26 depth models:** fast and small, but Ultralytics is AGPL-3.0; not for commercial use without a paid licence.
- **DepthART (6M-parameter Depth Anything):** still no licence or weights found.

### For Alex to decide
- Nothing new. Still open from earlier: hard photos in the gold set (11-26); 29h, 29i, 29j before your first real walk; RF-DETR /
  DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo: `claudeknows/detector.py` (`train_detector`, `epoch_loader`), `claudeknows/composite.py` (`crop_pool`, `CompositePaste`),
  `notebooks/spatial_colab.ipynb` (`--composite 0.3`), ROADMAP notes of 2026-10-07 (photo counts per object).
- detectron2 `RepeatFactorTrainingSampler` (Apache-2.0):
  https://github.com/facebookresearch/detectron2/blob/main/detectron2/data/samplers/distributed_sampler.py
- Gupta et al., LVIS (CVPR 2019), appendix on repeat factor sampling: https://arxiv.org/abs/1908.03195
- Ghiasi et al., Simple Copy-Paste (CVPR 2021; copy-paste + RFS, +8.7 rare AP): https://arxiv.org/abs/2012.07177
- E-IRFS (2025; copy-paste still follows class frequencies): https://arxiv.org/abs/2503.21893 ; IRFS (2023): https://arxiv.org/abs/2305.08069
- Class imbalance in object detection, experimental study: https://arxiv.org/abs/2403.07113
- AD-Det, dynamic class-balanced copy-paste (2025): https://arxiv.org/abs/2504.05601
- X-Paste: https://arxiv.org/abs/2212.03863 ; Gen-n-Val: https://arxiv.org/abs/2506.04676
- YOLO26 depth (Ultralytics, AGPL): https://www.ultralytics.com/blog/ultralytics-yolo26-now-supports-monocular-depth-estimation
- Apache-2.0 detectors: https://roboflow.com/models-by-license/apache-2-0-licensed-object-detection
- (arxiv.org was not reachable from this session; paper details are from search summaries.)

## 2026-11-28

**Summary.** Fourteen pull requests are open; the newest, #69 (dev 11-27, task 29f), already contains #68, #67, #66, #65, #64, #63,
#62, #61, #60, #59, #58, #57 and #55, so I started from it. 29f is done, so the next task the dev routine builds (Mon 11-30) is **29g,
OWLv2 "text + examples" queries**. Before it is built I checked 29g's plan line by line against the current OWLv2 code in transformers
(`modeling_owlv2.py` on main) and against Google's own reference code for example-based OWL-ViT queries (scenic `owl_vit`,
Apache-2.0). The transformers parts of the plan are right: `out.text_embeds` are already normalised, `out.image_embeds` is the
(1, 60, 60, D) patch map that `class_predictor` expects after a reshape, `class_predictor` works without `query_mask`, and
`image_guided_detection` still ignores any box (it now picks the patch with the highest objectness). **One step is weaker than the
reference:** 29g picks the patch whose predicted box best overlaps the example box. Google's code warns that only ONE patch per object
holds the object's embedding (DETR-style matching) and its neighbours with nearly the same box are "background"; it takes every patch
within 80% of the best overlap and keeps the one least like the average patch. Picking plain highest-overlap would often pick a
background vector, making "examples" mode look useless for keys when it is not. **One roadmap change:** a refinement of **29g** to
use Google's selection rule. New-model scan: nothing new (no new Apache-2.0 detector; Depth Anything 3 Small is Apache-2.0 as noted
on 10-19; DepthART still has no licence or weights).

### Recommendations

**1. Pick the example's embedding the way Google's reference code does (refines 29g; tiny effort, avoids a misleading result).**
- What: when turning one of Alex's checked key boxes (or an Open Images train box) into an OWLv2 query, compute the raw class
  embedding of every patch (`_, raw = model.class_predictor(image_feats)`, no query), find all patches whose predicted box overlaps
  the example box by at least 80% of the best overlap, and keep the one with the lowest dot product with the mean of all patches.
  Still skip examples whose best overlap is below 0.5, and log how many were between 0.5 and 0.65 (the paper's own fallback point).
- Why here: 29g exists because OWLv2 alone decides which key boxes exist, and Alex's "yes" answers are the only checked key boxes
  from his rooms. If the picker grabs a background vector, the averaged keys query drifts toward "table surface" and the 29g report
  would say examples don't help, steering Alex away from the one tool aimed at keys. Google's comment in `embed_image_query`: "only
  one embedding feature for each object is 'good' and the rest are 'background' ... it should be dissimilar to the mean embedding".
  The OWL-ViT paper's appendix describes the same outlier rule (with a 0.65 IoU fallback in ~10% of cases).
- Expected gain: no change in default mode (`text`, `a = 0` still reproduces today exactly); in `mix`/`examples` mode, query
  vectors that actually describe the object, so the comparison 29g reports is fair. Effort: ~10 lines + 1 changed test. Risk: very
  low. Licence: own code following an Apache-2.0 reference (no code copied).
- How to build it: see roadmap 29g (the example-embedding sentence and the picker test were rewritten).

### Considered but not recommended
- **Use transformers' `image_guided_detection` / `embed_image_query`:** still box-less (highest objectness patch of the whole query
  photo); a cluttered table photo would give the most "object-like" thing, not the keys. 29g already says not to use it.
- **Widen 29g's cut-off sweep (0.15-0.6) for "examples" mode in case image queries score on a different scale:** plausible but I
  found no evidence; the report will show it if scores bunch at one end.
- **Visual-prompt detectors (DETR-ViP, ICLR 2026; VisTex-OVLM, ICCV 2025; LMP multi-modal prototypes, Feb 2026):** they support the
  idea behind 29g (pictures beat words for rare objects; text + pictures together do best) but would mean a new labeller; not worth
  it before 29g's simple version is measured. Licences not checked (pages not reachable from this session).
- **New detectors / depth models:** nothing new (see summary).

### For Alex to decide
- Nothing new. Still open from earlier: hard photos in the gold set (11-26); 29h, 29i, 29j before your first real walk; RF-DETR /
  DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo: ROADMAP 29g; `claudeknows/autobox.py` (`PROMPTS`, `owl_detector`, `post_process`).
- transformers OWLv2 (main): https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/owlv2/modeling_owlv2.py
  (`Owlv2ClassPredictionHead.forward`, `class_predictor`, `embed_image_query`, `image_guided_detection`, `forward`)
- Google scenic OWL-ViT reference (Apache-2.0), `embed_image_query` with the 0.8 x best-IoU candidates and least-similar-to-mean rule:
  https://raw.githubusercontent.com/google-research/scenic/main/scenic/projects/owl_vit/notebooks/inference.py
- OWL-ViT paper (Minderer et al., ECCV 2022; appendix on image-conditioned detection, IoU 0.65 fallback): https://arxiv.org/abs/2205.06230
  (judged from search summary; arxiv mirrors were not reachable)
- Visual Textualization for Image Prompted Object Detection (ICCV 2025): https://arxiv.org/abs/2506.23785 ; Learning Multi-Modal
  Prototypes for Cross-Domain Few-Shot Object Detection (2026): https://arxiv.org/abs/2602.18811 (both from search summaries)
- Depth Anything 3 Small model card (Apache-2.0): https://huggingface.co/depth-anything/da3-small ; DepthART report:
  https://finance.sina.cn/stock/jdts/2026-10-07/detail-iniuksym4764240.d.html
- Apache-2.0 detector list: https://roboflow.com/models-by-license/apache-2-0-licensed-object-detection

## 2026-11-27

**Summary.** Twelve pull requests are open; the newest, #67 (research 11-26), already contains #66, #65, #64, #63, #62, #61, #60,
#59, #58, #57 and #55, so I started from it. The dev routine builds 29f today. New-model scan: still no new Apache-2.0 detector
(RF-DETR Nano-Large stays the open option; YOLO26 AGPL-3.0) and no new official Depth Anything release (DA3 Nov 2025; a 6M-parameter
distilled Depth Anything, DepthART, is reported for ACM MM 2026 but I found no licence or weights). Instead of the labelling code, today
I read the detector **training schedule** (`detector.train_detector`, `lr_factor`) and found a gap that none of the earlier recipe work
(23a, 23k, 23n) covers: the cosine learning-rate curve is planned for all `epochs`, and we keep the best-validation epoch, so whenever
the best epoch comes early its weights were taken while the rate was still high (best epoch 8 of 15 = 50% of the starting rate; epoch
5 = 80%) and never got the low-rate "settling" phase. A CVPR 2026 detection fine-tuning paper (FT-FSOD, Apache-2.0) builds its recipe
around exactly this: lower the rate when validation stops improving instead of on a fixed timetable; and the LLM "cool-down" literature
(Hägele et al. 2024; ICLR 2026 follow-up) shows a short final decay recovers what a full cosine run gets. **One roadmap change:** new
task **29l**, a short optional cool-down of the kept weights, off by default and judged with the existing `detector compare`.

### Recommendations

**1. Cool down the kept weights when the best epoch came at a high learning rate (new task 29l; small effort, low risk, off by default).**
- What: after training, if the best epoch ended at more than 10% of the starting rate, reload its weights and train 2 more epochs with
  the rate falling in a straight line from that epoch's rate to 0; keep the result only if validation mAP is not lower. If the best
  epoch was already near the end of the cosine curve, nothing happens (zero extra time).
- Why here: early stopping (patience 4) and "keep the best epoch" are right for a small dataset, but together with a fixed-length
  cosine they mean the weights we keep can be "mid-flight". This matters most for the learning loop: each retrain gets slightly more
  data, the best epoch moves around, and an un-settled model scores noisier on gold, which makes the promotion gate (27) and its noise
  floor less sharp. The fix is standard practice in another form: FT-FSOD (CVPR 2026) uses a plateau scheduler (halve the rate after 3
  epochs without gain, then continue) for detector fine-tuning on small data; cool-down studies show a short final linear decay to 0
  matches a full cosine schedule. A cool-down is the smallest change to our loop that gets the same effect without replacing the
  schedule (which would change every saved noise floor).
- Expected gain: when it triggers, typically +0.5-2 mAP points in schedule studies (not measured on our data; the paired
  `detector compare` decides). When it does not trigger: nothing. Effort: ~40 lines + 5 tests. Risk: low; selection on validation is
  the same kind as choosing the best epoch, and the test and gold sets are never used. Cost: about 2 epochs (~10% of a 15-epoch run) only
  when it triggers. Licence: own code (torch `LambdaLR`).
- How to build it: see roadmap 29l (flag `--cooldown-epochs`, default 0; resume-safe; added to the recipe only when > 0 so saved noise
  floors stay valid; optional notebook experiment 6d behind `RUN_EXPERIMENTS`).

### Considered but not recommended
- **Replace cosine with `ReduceLROnPlateau` (factor 0.5, patience 3), as FT-FSOD does:** good, but it changes the default recipe for
  every run and invalidates the measured noise floor; with only ~15 epochs and a noisy small validation set it may also halve too
  early. The opt-in cool-down gets most of the benefit.
- **Freeze the backbone first, unfreeze after the first plateau (FT-FSOD's "progressive" stage):** helps true few-shot (10-30 boxes per
  class); we have hundreds of boxes per object and torchvision already freezes the first backbone layers (default 3 trainable).
- **"No decay at all" (warmup-stable-only, ICLR 2026):** shown for LLM pre-training before later fine-tuning; our model is the final
  product, so it is not the same situation.
- **Plateau-tuned optimiser settings in the cool-down (higher Adam beta2, ICLR 2026 WSD study):** we use SGD; not applicable.
- **New detectors / depth models:** nothing new (see summary). DepthART (6M distilled Depth Anything): no licence or weights found.
- **torchvision 0.29 (Oct 2026):** no detection-model deprecations found that affect `fasterrcnn_mobilenet_v3_large_fpn` or the v2
  transforms we use.

### For Alex to decide
- Nothing new. Still open from earlier: hard photos in the gold set (11-26); 29h, 29i, 29j before your first real walk; RF-DETR /
  DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo code: `claudeknows/detector.py` (`lr_factor`: warm-up then cosine to 2% over all planned steps; `train_detector`: patience 4,
  keeps `best_state`), `claudeknows/retrain.py` (`recipe_of`), `notebooks/spatial_colab.ipynb` (`EPOCHS = 15`, `RUN_EXPERIMENTS`).
- A Closer Look at Cross-Domain Few-Shot Object Detection: Fine-Tuning Matters and Parallel Decoder Helps (CVPR 2026; plateau-aware
  scheduler, factor 0.5, patience 3/8, progressive unfreezing; code Apache-2.0): https://arxiv.org/abs/2603.28182 ,
  https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yu_A_Closer_Look_CVPR_2026_supplemental.pdf ,
  https://raw.githubusercontent.com/Intellindust-AI-Lab/FT-FSOD/main/README.md (the README was read directly; paper details are from
  search summaries, arxiv.org was not reachable from this session)
- Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (Hägele et al., NeurIPS 2024; cool-down matches cosine):
  https://arxiv.org/abs/2405.18392
- Training Dynamics of the Cooldown Stage in WSD schedules (ICLR 2026): https://iclr.cc/virtual/2026/poster/10014035
- Pre-training without LR decay enhances fine-tuning (ICLR 2026): https://arxiv.org/abs/2603.16127
- How to decay your learning rate (plateau-based decay): https://arxiv.org/abs/2103.12682
- RF-DETR licences: https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md ; YOLO26 (AGPL-3.0):
  https://playground.roboflow.com/models/ultralytics/yolo26
- torchvision 0.29.2 listing: https://simple-repository.app.cern.ch/project/torchvision

## 2026-11-26

**Summary.** Eleven pull requests are open; the newest, #66 (dev 11-25, task 29e), already contains #65, #64, #63, #62, #61, #60,
#59, #58, #57 and #55, so I started from it. 29e is done, so the next task the dev routine builds (Fri 11-27) is **29f, the labeller
check on the gold set**. Before it is built I read 29f's plan against the gold-set code (`gold.py`, `gold_set.ipynb`, `autobox.py`)
and found that **part of it would measure nothing**: the gold boxes ARE OWLv2's boxes. Alex's footage is boxed only by OWLv2
(`autobox_folder`, `by="owlv2"`); frames where OWLv2 found nothing become `rejected` and are never offered as gold
(`pick_gold_scenes` keeps only frames with boxes); and Alex clicks Yes only when every box is right and none is missing. So the gold
set holds exactly the photos OWLv2 already got fully right. Re-running OWLv2 on them gives the same boxes, so 29f would print "OWLv2
finds 100% of your keys, 100% right", and its OWLv2 cut-off table would say lowering the keys cut-off adds only wrong boxes (on these
photos nothing was missing, so any extra box is wrong by construction): the opposite of the question it was meant to answer. The
detector and "both agree" numbers are still real, but they are measured only on OWLv2-easy photos, so recall is an upper bound. A
NeurIPS 2026 paper on detection benchmarks finds the same pattern at large scale: when test labels come from verifying proposals,
annotators lean toward confirming them and missed objects stay missing, and scores move a lot once labels are made high-recall.
**Two roadmap changes:** a refinement of **29f** (don't score OWLv2 against its own boxes; get OWLv2's real hit rate from Alex's
Yes/No answers instead) and a new small task **29k** (the gold notebook records why a photo got No). Whether the gold set should also
include hard photos (which needs drawing boxes) is a decision for Alex. New-model scan: still no new Apache-2.0 detector or Depth
Anything release; nothing changes Alex's choices.

### Recommendations

**1. Measure OWLv2 honestly in the labeller check (refines 29f; small effort, stops a misleading report).**
- The problem, in one line: a labeller scored against its own boxes always looks perfect. OWLv2 drew every gold box (Alex only said
  yes/no), and frames it got wrong or empty never entered gold.
- Change to 29f: do NOT print OWLv2 precision/recall or the OWLv2 cut-off table against gold boxes. Instead, an "OWLv2 on your
  footage" block from Alex's own answers in Drive `claudeknows_models/gold_answers.json`: per object folder, photos OWLv2 got fully
  right = Yes / (Yes + No), with the `drift.wilson` 95% range and counts (today's file maps name -> true/false; the folder comes from
  the gold manifest for Yes photos and, for No photos, from `data/detection/own/<folder>/boxes.json` if present, else "unknown";
  read 29k's richer format when it exists). Add the number of footage frames in those folders that OWLv2 left `rejected` (found
  nothing at all), when `boxes.json` is available: for keys that is the "OWLv2 misses keys" number 29f was really after.
- Keep the detector and "both agree" precision/recall on gold, but print the caveat on the block: "measured on photos OWLv2 already
  got fully right, so real recall on your rooms is probably lower".
- Why here: 29f exists to show whether keys are being missed. As planned, it would have shown OWLv2 at 100% and pointed Alex away
  from a lower keys cut-off. The Yes/No answers are already saved and are an independent human judgement of OWLv2 on his rooms,
  so the honest number costs nothing extra (no OWLv2 run needed for it).
- Tests (CPU): a fake OWLv2 that returns exactly the gold boxes does not produce a "100%" OWLv2 line (OWLv2 is not scored against
  gold); 6 Yes + 4 No for keys gives "6 of 10 (60%, range ...)"; old-format answers (bools) and missing folder info work; detector
  and agreement numbers as already specified; the caveat line is present. Expected gain: no mAP change; a correct picture of where
  self-labels are weak. Risk: none. Licence: own code.

**2. Record why a gold photo got "No" (new task 29k; small notebook change, gives OWLv2's miss rate separately from its wrong boxes).**
- What: in `gold_set.ipynb` replace the single No button with "No: a box is wrong" and "No: something has no box" (Yes unchanged;
  if both apply, the second one). `gold.save_answer` stores `{"ok", "why": "wrong"|"missing"|null, "folder", "scene"}` per name
  (and `load_answers` still reads old true/false entries). When candidates are offered, also save per folder how many footage frames
  OWLv2 left `rejected`, in `gold_answers.json` under `"_rejected"`. After freezing, print per object: "OWLv2 got N of M photos fully
  right; K had a missing object". 29f shows the same numbers.
- Why here: "something has no box" for keys is the single most useful number for deciding whether a lower OWLv2 keys cut-off (task
  23m allows it), the "text + examples" queries (29g) or a third labeller is worth trying. One extra button, no new library.
- Tests (CPU, no widgets): new and old answer formats load; counts per folder and reason are right; frozen gold still contains only
  Yes photos; `_rejected` key is ignored by everything that lists answers. Risk: very low. Licence: own code.

### Considered but not recommended
- **Offering OWLv2's lower-scored boxes (e.g. 0.1) on gold candidates so missed keys get a box to confirm:** more boxes to check means
  more No answers (Alex needs every box right), and it is still OWLv2 choosing what can become gold; the circularity stays.
- **Adding the current detector's boxes to gold proposals:** it would bias gold toward the model the gate is judging; no.
- **Soft, multi-annotator gold labels (as in the NeurIPS 2026 benchmark paper):** right for big benchmarks, overkill for one person
  and ~50 photos.
- **New detectors / depth models:** nothing new this week (RF-DETR N-L Apache-2.0, XL/2XL under Roboflow's PML licence; YOLO26
  AGPL-3.0; DEIM/D-FINE Apache-2.0 but older). No reason to revisit Alex's choices.

### For Alex to decide
- **Should the gold set also include the hard photos?** Today it can only hold photos OWLv2 got completely right, so it never tests
  the model on keys OWLv2 missed: exactly the case that matters most, and the quality gate cannot see gains or losses there. The fix
  is a one-time box-drawing step for gold "No" photos (drag a box with the mouse; about 50 photos, maybe 15-20 minutes).
  `jupyter-bbox-widget` (BSD-3-Clause, v0.7.0 May 2026) does this in a notebook, but I could not confirm it works in Colab (it needs
  `google.colab.output.enable_custom_widget_manager()`); a fallback is drawing in any image tool and uploading a small file. It changes
  the "yes/no only" design, and if you have already frozen a gold set it would mean a second gold version, so it is your call.
- Still open from earlier: 29h, 29i, 29j before your first real walk; OWLv2 "text + examples" after 29f/29g (11-20); RF-DETR / DEIMv2
  (10-16); Depth Anything V3 Small vs V2 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- Repo code: `claudeknows/gold.py` (`candidates`, `pick_gold_scenes` keeps only boxed, non-pending frames; `save_answer`;
  `build_gold` manifest with `folder`), `claudeknows/autobox.py` (`autobox_folder`: OWLv2 boxes or `rejected`, `expect` = the
  folder's object), `notebooks/gold_set.ipynb` (Yes only if every object is boxed and none missing), `claudeknows/selflabel.py`
  (`agree`), ROADMAP 29f.
- Object Detection Benchmarks are Incomplete: The Role of Label Errors and Annotation Uncertainty (NeurIPS 2026; high-recall
  re-annotation changes AP a lot, rankings mostly stable; confirmation bias toward proposed labels): https://arxiv.org/pdf/2609.21822 ,
  https://neurips.cc/virtual/2026/poster/139282 (both judged from search summaries; arxiv.org and neurips.cc were not reachable from
  this session)
- Pre-annotation bias in manual annotation (2023): https://arxiv.org/pdf/2306.09307
- Noise-aware evaluation of object detectors (WACV 2025): https://openaccess.thecvf.com/content/WACV2025/papers/Llerena_Noise-Aware_Evaluation_of_Object_Detectors_WACV_2025_paper.pdf
- jupyter-bbox-widget (BSD-3-Clause per PyPI classifier and LICENSE.txt; v0.7.0, 17 May 2026): https://pypi.org/project/jupyter-bbox-widget/ ,
  https://github.com/gereleth/jupyter-bbox-widget
- Colab custom widget manager: https://github.com/googlecolab/colab-cdn-widget-manager
- RF-DETR licences: https://raw.githubusercontent.com/roboflow/rf-detr/HEAD/README.md ; Apache-2.0 detector list:
  https://roboflow.com/models-by-license/apache-2-0-licensed-object-detection

## 2026-11-25

**Summary.** Nine pull requests are open; the newest, #64 (research 11-24), already contains #63, #62, #61, #60, #59, #58, #57 and
#55, so I started from it. The dev routine builds 29e today. New-model scan: still no new Apache-2.0 detector (RF-DETR Nano-Large
stays the open option; YOLO26 AGPL-3.0) and no new Depth Anything release (DA3, Nov 2025, is newest; its only metric model is Large);
nothing changes Alex's choices. So today I read the walk self-labelling code against the newest `transformers` (5.24.1, read from the
PyPI wheel) and found a real gap: **OWLv2's duplicate boxes are removed for the training photos but not for walk frames.** OWLv2
predicts one box per image patch, so one object usually gets several overlapping boxes; transformers' text-query post-processing does
no duplicate removal (only the image-guided version has `nms_threshold`, default 0.3, a sign duplicates are expected). `autobox`
already runs its own `nms` (IoU 0.5) for Open Images and Alex's footage, but `selflabel.label_walk` hands raw OWLv2 boxes to `agree`.
**Two roadmap changes:** a new task **29j** (one line of real code plus tests) and a small refinement of **29f** so the labeller check
scores OWLv2 the way the loop uses it.

### Recommendations

**1. Remove OWLv2 duplicates before the two labellers are compared on walk frames (new task 29j; tiny effort, saves review places and
training frames).**
- What happens today: `agree` pairs each detector box with at most one OWLv2 box. A second OWLv2 box on the same object is left over
  and becomes an "only owlv2 saw it" question. 29c links at most one box per frame into a track, so the duplicates form a parallel
  track: roughly one extra question per object that both labellers already agreed on. Each one (a) uses one of Alex's 20 places,
  (b) holds its frames back from training until answered (questions over the cap are never answered, so those frames stay out), and
  (c) if Alex says "yes", adds a near-copy of a box the frame already has. It also inflates `owlv2_only` in `walkstats.json`, which
  feeds the drift report's agreement rate (task 29), so OWLv2 looks less in agreement than it is.
- Fix: in `selflabel.agree`, right after the OWLv2 cut-off, `owls = autobox.nms(owls)` (same label, IoU 0.5, best score kept), the
  exact rule `autobox_folder`/`fill_missing` already use, so walk boxes and training-photo boxes are made the same way. Placing it in
  `agree` covers the loop, the `selflabel label` command, 29f and 29g in one place. The detector needs nothing: torchvision's Faster
  R-CNN already removes its own duplicates (per class, IoU 0.5).
- Why here: the review batch (20 yes/no questions per walk) is Alex's scarcest resource and the main way keys get boxes in his rooms;
  spending a share of it on duplicates of boxes that are already agreed is pure waste. Alex has no real walks yet, so fixing it now
  means no old walk labels need redoing.
- Expected gain: fewer wasted questions and more walk frames reaching training (exact amount unknown until a real walk; the fix is a
  no-op when OWLv2 gives no duplicates). Effort: ~5 lines + 4 tests. Risk: very low (two genuinely different same-label objects
  overlapping by more than 50%, e.g. a pair of shoes side by side seen at an angle, could merge; same trade-off the training photos
  already make). Licence: own code.

**2. Labeller check scores OWLv2 after the same duplicate removal (refines 29f).** If 29f scored raw OWLv2 output, every duplicate
would count as a wrong box, OWLv2's precision would look far worse than what the loop actually uses, and the "lower keys cut-off"
suggestion for Alex could point the wrong way. One added phrase in 29f: OWLv2 boxes pass through `autobox.nms` after the cut-off.

### Considered but not recommended
- **Class-agnostic duplicate removal (merge a "keys" and a "shoes" box on the same spot):** could hide a real labeller confusion that
  29f should see; keep same-label only, as the training photos do.
- **Box fusion (average duplicates instead of keeping the best, e.g. `ensemble-boxes` WBF):** slightly tighter boxes in theory, but it
  would make walk boxes differ from training-photo boxes; not worth it before real walks show box quality is a problem.
- **2026 self-training papers (sparse-label add-ons to source-free detector adaptation, arXiv 2606.30795; iterative pseudo-labelling
  for few-shot detection, GiPL, arXiv 2605.29539):** the first reports only small, method-dependent gains from adding a few labelled
  target images; the second's loop (fine-tune, label, retrain) is what tasks 26-28 already do. Nothing new to add. (arxiv.org could
  not be opened from this sandbox, so these are judged from abstracts in search results.)
- **MetricAnything (metric-depth pretraining, Jan 2026):** licence not stated in what I could see, no small checkpoint confirmed;
  Depth Anything V2 Small stays.
- **Colab runtime:** no newer runtime listing found than the ones already handled; nothing to change.

### For Alex to decide
- Nothing new. Still open from earlier: do 29h, 29i (and now 29j) before your first real walk; OWLv2 "text + examples" after
  29f/29g (11-20); RF-DETR / DEIMv2 (10-16); Depth Anything V3 Small vs V2 Small (10-19); SAM 3 as a third labeller (11-07).

### Sources
- transformers 5.24.1 wheel from PyPI (`models/owlv2/image_processing_owlv2.py`: `post_process_object_detection` thresholds only;
  `post_process_image_guided_detection` has `nms_threshold=0.3`; `processing_owlv2.py`): https://pypi.org/project/transformers/
- Repo code: `claudeknows/autobox.py` (`nms`, `autobox_folder`, `fill_missing`, `owl_detector`), `claudeknows/selflabel.py`
  (`agree`, `label_walk`, `link_tracks`), `claudeknows/loop.py` (`colab_label_fn`), ROADMAP 29c, 29f, 29g.
- OWLv2 / OWL-ViT (one box per image patch, Minderer et al.): https://arxiv.org/abs/2306.09683
- RF-DETR licences: https://raw.githubusercontent.com/roboflow/rf-detr/develop/README.md
- Depth Anything 3 model table: https://github.com/ByteDance-Seed/Depth-Anything-3 ; MetricAnything: https://arxiv.org/abs/2601.22054
- Sparse labels for source-free detector adaptation (Jun 2026): https://arxiv.org/abs/2606.30795 ; GiPL (May 2026):
  https://www.alphaxiv.org/abs/2605.29539
- Colab past runtime versions: https://research.google.com/colaboratory/runtime-version-faq.html

## 2026-11-24

**Summary.** Eight pull requests are open; the newest, #63 (dev 11-23, task 29d), already contains #62, #61, #60, #59, #58, #57 and
#55, so I started from it. Task 29d is now done, so the next task the dev routine will build (Wed 11-25) is **29e, "phone camera"
augmentation** (motion blur, focus blur, noise, JPEG compression on training photos). Today I checked 29e's plan line by line against
the code in the newest torchvision wheel (0.29.2, read from PyPI) and found three things that would bite: (1) `v2.JPEG`, which 29e
names, runs through `torchvision.io.encode_jpeg/decode_jpeg`, and **torchvision 0.29 deprecated all of its image encoders/decoders**
("will be removed in a future release", moving to TorchCodec). The notebooks install the newest torchvision, so 29e would be built on
a part that is on its way out. (2) `v2.GaussianNoise` takes one fixed `sigma`, not a range, so 29e's "sigma drawn from 0.01-0.03"
cannot be written with that class as described. (3) The `v2.*` random transforms draw from torch's global generator, while
`train_transform` keeps its own generators and saves them in checkpoints so a resumed run (PR #55) continues identically; 29e does not
say to join that. **One roadmap change: a refinement of 29e**, no new tasks (five research tasks are still queued). New-model scan:
no new Apache-2.0 detector or Depth Anything release this week.

### Recommendations

**1. Build 29e on parts that will last and that resume correctly (refines 29e; tiny effort, removes a future break and a resume gap).**
- JPEG with OpenCV: `cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])`, `cv2.imdecode`,
  `COLOR_BGR2RGB`, back to float32 0-1. Measured here with OpenCV 5.1: ~10 ms per 960x640 photo (worst case, random noise image), a
  pure-red image stays red (254, 0, 2). The RGB->BGR step matters because JPEG converts to brightness + colour channels assuming
  OpenCV's channel order; skipping it would compress the wrong colours. OpenCV is already in `requirements.txt` (Apache-2.0).
- Noise: draw `sigma` from 0.01-0.03 with the transform's own generator and call `F.gaussian_noise(img, sigma=s, clip=True)`
  (`torchvision.transforms.v2.functional`); the per-pixel noise itself can come from torch (it is not a "choice").
- Same for focus blur: draw sigma, call `F.gaussian_blur(img, [5, 5], [s, s])`. Motion blur stays own code (conv2d), as planned.
- One `random.Random` for all degrade choices, seeded in `apply.reseed` (`value + 2`), saved in `get_state` and restored in
  `set_state`. Today `get_state` returns a 2-tuple; make the third element optional so older checkpoints still resume.
- Why here: Alex trains on free Colab, where sessions drop and runs resume from checkpoints (task 23h / PR #55). If degrade choices
  came from torch's global generator, a resumed run would see different photo damage than the uninterrupted one, quietly breaking the
  "same seed = same result" property the noise floor (23f) relies on. And if a future torchvision removes `encode_jpeg`, the
  learning loop would crash in the middle of a retrain, or, with a "skip if missing" guard, silently drop the JPEG effect.
- Expected gain: no accuracy change by itself; it keeps 29e working on future Colab installs and keeps resumed runs identical.
  Effort: a few lines different from the current plan + 3 tests. Risk: very low. Licence: OpenCV Apache-2.0, torchvision BSD-3.

### Considered but not recommended
- **Realistic sensor noise (Poisson-Gaussian "shot noise", noise that grows with brightness; 2025-26 low-light papers report big
  gains in the dark):** those gains are for really dark scenes and usually RAW images; Alex films indoor rooms on a phone that already
  denoises. Plain Gaussian noise is enough as a first try; revisit only if 29e's own-footage numbers show dim rooms are the problem.
- **Chaining effects in camera order (blur -> noise -> JPEG, as super-resolution training does) instead of one effect:** more realistic
  but harder to judge which part helps; 29e's one-at-a-time design with a stress score is the better first experiment.
- **Moving image decoding to TorchCodec:** the project reads photos with OpenCV/PIL, not `torchvision.io` (checked), so the
  deprecation affects only `v2.JPEG`.
- **Depth Anything 3 Metric-Large (Apache-2.0):** already looked at on 10-19 (too big next to the detector on a free GPU); still no
  small metric version. DA3 Small/Base remain Alex's choice to try (see "For Alex to decide").
- **New detectors:** nothing new under Apache-2.0 this week (RF-DETR N-L Apache-2.0, its XL/2XL under a different licence; YOLOX and
  PP-PicoDet are older permissive options, weaker than our Faster R-CNN setup is likely to need). No reason to change Alex's choice.

### For Alex to decide
- Nothing new. Still open from earlier: 29h and 29i before your first real walk (11-21, 11-22), OWLv2 "text + examples" after
  29f/29g (11-20), RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as a third labeller (11-07).

### Sources
- torchvision 0.29.2 wheel from PyPI (read `transforms/v2/_augment.py` `JPEG`, `functional/_augment.py` `jpeg_image`,
  `_misc.py` `GaussianNoise`/`GaussianBlur`, `io/image.py` `_DEPRECATION_MSG`): https://pypi.org/project/torchvision/0.29.2/
- torchvision 0.29.0 release notes (image decoders/encoders deprecated, TorchCodec): https://newreleases.io/project/github/pytorch/vision/release/v0.29.0
- Repo code: `claudeknows/detector.py` (`train_transform`, `reseed`/`get_state`/`set_state`, checkpoint `transform_rng`), ROADMAP 29e.
- Motion blur and detectors (Sayed & Brostow, CVPR 2021): https://openaccess.thecvf.com/content/CVPR2021/papers/Sayed_Improved_Handling_of_Motion_Blur_in_Online_Object_Detection_CVPR_2021_paper.pdf
- Low-light synthetic pipeline with detection gains (2025): https://arxiv.org/abs/2504.12169 ; RAW Poisson-Gaussian augmentation for
  pedestrian detection (2026): https://arxiv.org/abs/2605.22455
- Depth Anything 3 model licences: https://github.com/ByteDance-Seed/Depth-Anything-3
- RF-DETR licences by size (JetBrains, Jul 2026): https://blog.jetbrains.com/pycharm/2026/07/best-object-detection-models-for-machine-learning-in-2026/
- YOLOX-Nano swap from AGPL YOLO11n (example of the licence issue): https://github.com/angweij1431/EIU_Licenseplatedetector/releases/tag/v0.2.0

## 2026-11-23

**Summary.** Six pull requests are open; the newest, #61 (research 11-22), already contains #60, #59, #58, #57 and #55, so I
started from it. Six research tasks (29d-29i) are now waiting for the dev routine, so today I deliberately added **no new task**
and instead checked that the waiting ones still fit together and still match the newest libraries. Library check: torch 2.15.0 /
torchvision 0.29.2 (28 Oct), transformers 5.24.0 (21 Nov), rfdetr 1.12.1 (12 Nov, package Apache-2.0), ensemble-boxes 1.0.11,
opencv-python-headless 5.1.0.95. In the transformers 5.24.0 OWLv2 code, `class_predictor(image_feats, query_embeds, query_mask)` and
the outputs `class_embeds`, `pred_boxes`, `image_embeds` are unchanged, so task 29g's plan still works as written (the notebooks
install transformers unpinned, so this matters); `post_process_grounded_object_detection` is still the name `autobox.post_process`
looks for first. No new Apache-2.0 detector and no new Depth Anything release found (Depth Anything 3, Nov 2025, is still the newest;
its large models are CC BY-NC). One real gap found between two waiting tasks: **29d** (save the original training photos once in
Drive and reuse them) decides "reuse or rebuild" from the file list of Alex's footage and a few settings, but not from *how* frames
and boxes are made. **29i** (and 29g) change exactly that. If 29d is built first (it is earlier in the list), the snapshot made before
29i would keep being reused, so 29i's sharper own-footage frames would never reach training, with no message. **Two small
refinements** (to 29d and 29i), no new tasks.

### Recommendations

**1. Snapshot "recipe" check covers how photos are made (refines 29d and 29i; tiny effort, removes a silent failure).**
- What: in 29d's `manifest.json` `settings`, also record the frame-extraction settings (`fps`, `DETECT_SIDE`, `BLUR_THRESHOLD`; later
  `BLUR_SIDE`, `best_of` from 29i), the OWLv2 model name (later `--owl-mode` / queries version from 29g), and a hand-bumped constant
  `PHOTO_PIPELINE_VERSION = 1` in `loop.py`. Compare key by key; a key missing from an older manifest counts as changed, so old
  snapshots rebuild once. The summary names the changed keys. 29i gets a step (5): bump the version and add its two settings, so the
  first run after 29i rebuilds the snapshot.
- Why a hand-bumped version as well as settings: settings catch the knobs we know about; a version number catches code changes that
  have no knob (e.g. a fix to how a video is decoded). It is the same idea as a cache key in build tools and data-versioning tools
  (DVC re-runs a stage when its parameters or code dependencies change). Hashing the source files of `frames.py`/`autobox.py` would
  also work but rebuilds after harmless edits (comments, tests), and each rebuild costs a long Colab step (re-downloads, OWLv2 twice).
- Why here: 29d's purpose is that every retrain sees the *same* original photos; 29i's purpose is *better* own-footage frames. Without
  this, whichever is coded second partly cancels the other, and nothing would say so. The snapshot id already feeds `retrain.recipe_of`,
  so a rebuild also re-measures the noise floor through the existing path (correct: the training photos really changed).
- Expected gain: no accuracy change by itself; it makes sure 29i (and 29g if Alex turns it on) actually reach training. Effort: about
  20 lines + 3 tests. Risk: very low (worst case one extra rebuild). Licence: own code, standard library.

### Considered but not recommended
- **New tasks today:** six research tasks are already queued (29d-29i); adding more would only lengthen the queue. Better to let the dev
  routine catch up and let real walk results show where the next gain is.
- **Pinning `transformers` in the notebooks:** OWLv2 parts we use are unchanged in 5.24.0 and `autobox.post_process` already handles
  the v5 rename; pinning would also freeze security/bug fixes. Revisit only if a future release breaks the tests or a Colab run.
- **RF-DETR 1.12 / YOLO26 / announced YOLO27:** RF-DETR Nano-Large stays the Apache-2.0 option (the biggest variant has a different
  licence); YOLO26 is AGPL-3.0; YOLO27 is waitlist-only with no licence stated. No reason to change Alex's Faster R-CNN choice.
- **Self-training papers (2026 IEEE T-IV "self-training with accurate labelling and class balancing"; "Look Around and Learn",
  consensus over views):** their key ideas (repeated rounds, class balancing, agreement across views) are already in tasks 26, 29b,
  29c; nothing new to add.
- **Roboflow100-VL (NeurIPS 2025) few-shot benchmark:** confirms that open-vocabulary detectors need a few real examples for unusual
  objects (supports 29g), but adds no new technique for us.

### For Alex to decide
- Nothing new. Still open from earlier: do 29i before your first real walk (11-22), 29h first (11-21), OWLv2 "text + examples" after
  29f/29g (11-20), RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small (10-19), SAM 3 as a third labeller (11-07).

### Sources
- Repo code: `claudeknows/loop.py` (`prepare_training_photos`), `frames.py` (`extract_frames`, `MAX_SIDE`, `BLUR_THRESHOLD`),
  `autobox.py` (`post_process`), ROADMAP tasks 29d, 29g, 29i.
- transformers 5.24.0 on PyPI (OWLv2 `modeling_owlv2.py`, `processing_owlv2.py` read from the wheel): https://pypi.org/project/transformers/5.24.0/
- torchvision 0.29.2: https://pypi.org/project/torchvision/ ; rfdetr 1.12.1: https://pypi.org/project/rfdetr/
- DVC: stages re-run when params or dependencies change: https://dvc.org/doc/user-guide/pipelines/defining-pipelines
- Depth Anything 3 README (latest release, Nov 2025; model licences): https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md
- YOLO26 (AGPL-3.0): https://learnopencv.com/yolov26-real-time-deployment/ ; Ultralytics roadmap (YOLO27): https://www.ultralytics.com/roadmap
- RF-DETR variant licences (HN, Roboflow co-founder): https://hn-clone-remix.netlify.app/item/48639165
- Self-training with accurate labelling and class balancing (IEEE T-IV, Jan 2026): https://trid.trb.org/View/2685920
- Look Around and Learn: https://arxiv.org/pdf/2302.03566
- Roboflow100-VL: https://arxiv.org/abs/2505.20612

## 2026-11-22

**Summary.** Five pull requests are open; the newest, #60 (research 11-21), already contains #59, #58, #57 and #55, so I started
from it. Searches for new models turned up nothing that changes the plan (no new Apache-2.0 detector or Depth Anything release
since 11-21; RF-DETR Nano-Large is still the open option, YOLO26 is still AGPL). So today I read the code that turns Alex's walk
videos into training photos, and found a real gap: **walk frames are saved at only 256 px on the long side**, while every other
detector photo (Open Images, Alex's own footage) is kept at 960 px. `loop.run_loop` calls `walks.import_walks` with its default
`max_side=frames.MAX_SIDE` = 256, the old size from the classifier days (task 14). Those small frames are then labelled by OWLv2
(which works on a 960x960 input, so they are blown up about 3.75x) and by the detector (640x960), and the agreed boxes are mixed into
retraining as up to 30% of the data. A key 2 m away that is 30 px wide in the real video is about 8 px wide in a 256 px frame: OWLv2
and the detector will mostly miss it, and keys are already the weakest object. Second, the blur filter uses one fixed number
(`BLUR_THRESHOLD = 60`) but its score depends strongly on the saved size: on a test texture I measured the same mild blur scoring 38
at 960 px but 1,425 at 256 px, so own-footage frames (960 px) are filtered very strictly and walk frames (256 px) hardly at all.
**One roadmap change:** new task 29i, "walk frames at detection size, blur check that means the same at any size, and the sharpest
frame in each half-second". As far as PROGRESS.md shows, no real walk has been processed yet, so fixing this before the first walk
means no old frames need redoing.

### Recommendations

**1. Walk frames at detection size + size-independent blur check + sharpest frame per window (new task 29i; small effort, low risk).**
- What, part 1 (size): import walks at `DETECT_SIDE` (960) like all other detection photos. Move the constant into `frames.py` and
  re-export it from `detection_data.py` (avoids a circular import); `import_walks(..., max_side=DETECT_SIDE)`; `walks` CLI gets
  `--max-side`. Never upscale a smaller video (today's `shrink` already does this).
- Part 2 (blur check): `blur_score` scores a copy shrunk to `BLUR_SIDE = 256` (`cv2.INTER_AREA`), whatever size the frame is saved
  at, so `BLUR_THRESHOLD = 60` keeps the meaning it was tuned for in task 14. Measured here (OpenCV 5.1, a smoothed-noise texture,
  Gaussian blur sigma in 960-px pixels): sharp 813 at 960 vs 4,232 at 256; sigma 1.5: 38 vs 1,425; sigma 3: 3.8 vs 233. The
  variance of the Laplacian measures fine detail per pixel, and shrinking packs more detail into each pixel. PyImageSearch and a
  3-D scene-graph paper both note the threshold is scene- and setup-dependent; scoring at one fixed size removes the size part.
  Side effect: own footage (stored at 960) will be judged less strictly than today; part 3 keeps it sharp.
- Part 3 (sharpest frame per window): decode at 3x the wanted rate (ffmpeg `fps=6`, OpenCV step / 3) and keep the frame with the best
  `blur_score` in each group of 3 consecutive frames (one per 0.5 s at 2 fps), then apply the threshold. Same number of frames, far
  fewer blurry ones: a walking phone produces bursts of motion blur that last a fraction of a second, so a neighbour 1/6 s away is
  often sharp. This is what photogrammetry / 3-D capture tools do (cansik `sharp-frame-extractor`: sharpest frame per time window;
  `sharp-frames-python` "batched" mode). `extract_frames(..., best_of=3)`; `best_of=1` = today's sampling. Applies to walks and to
  Alex's own footage (`import_own`). Decoding 3x more frames costs a few extra seconds per minute of video.
- Older walks: if any walk was imported before the fix, leave its frames alone (labels and Alex's answers point to those files) and
  say once in the summary "walk X: frames stored at 256 px (imported before 2026-11-22)", found from the first frame's size.
- Tests (CPU, tiny OpenCV-made videos): walk frames have long side 960 for a bigger video and are not upscaled for a smaller one;
  `blur_score(img)` and `blur_score(shrink(img, 256))` agree within 10%; a video where every 3rd frame is sharp and the others
  blurred keeps only sharp frames with `best_of=3`, with the same frame count as `best_of=1`; `best_of=1` gives today's frames; the
  manifest still processes each walk once.
- Why here: phase 2's whole point is learning from walks. With 256 px frames the walk data is the lowest-quality part of every
  retrain, it is least useful for exactly the small, far objects (keys) that walks are meant to teach, and Alex's yes/no view (480 px)
  shows him a blown-up 256 px photo, which makes his answers harder too. Small-object detection depends heavily on pixels on the
  object (the SAHI paper in our 10-22 sources, and our own tiles/zoom work 23g/23j, exist for this reason); keeping 4x fewer pixels
  in the frames throws that away before any model sees them.
- Expected gain: not measurable until real walks exist, but it removes a 3.75x resolution gap between walk frames and everything
  else, for both labellers and for training. Risk: low. Drive space: ~150-250 KB per frame instead of ~20 KB, so ~40-60 MB per
  walk of ~240 frames; fine on a free 15 GB Drive for many walks. Licence: own code; OpenCV (Apache-2.0), ffmpeg already used.

### Considered but not recommended
- **Adaptive blur threshold (moving average of scores, as in the 3-D scene-graph paper):** handles plain walls that look "blurry",
  but part 3 already keeps the best frame nearby; add only if walk summaries show many frames dropped as blurry.
- **Storing walk frames at full phone resolution (1080-4K):** the detector trains at 640x960 and OWLv2 at 960; bigger files would
  only cost Drive space (960 px is also enough for the 1.7x tiles of 23g).
- **DepthART (~6M-parameter Depth Anything variant, ACM MM 2026):** interesting for a robot later, but no official weights or licence
  found; V2 Small stays.
- **SAS-Det / DAT self-training for open-vocabulary detectors (2023, May 2026):** they fine-tune the open-vocabulary model itself; we
  deliberately keep OWLv2 fixed as an independent labeller.
- **New detectors:** nothing new under Apache-2.0; torchvision 0.29.x (Oct 2026) shows no detection-model changes found.

### For Alex to decide
- Whether 29i should be done **before your first real walk** (and so before 29d-29h). It is small, and every walk imported before it
  keeps its 256 px frames for good (each walk is imported only once). If you want that, add a line to "Notes from Alex", e.g.
  "do 29i first". By the rules I placed it after 29h. Still open from earlier: 29h first (11-21), OWLv2 "text + examples" after
  29f/29g (11-20), RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small (10-19), SAM 3 as a third labeller (11-07).

### Sources
- Repo code: `claudeknows/loop.py` (`run_loop` -> `import_walks(walks_src, frames_dir)`), `walks.py` (`max_side=MAX_SIDE`),
  `frames.py` (`MAX_SIDE = 256`, `BLUR_THRESHOLD = 60`), `detection_data.py` (`DETECT_SIDE = 960`).
- OWLv2 preprocessor (960x960 input): https://huggingface.co/google/owlv2-base-patch16/blob/main/preprocessor_config.json
- Blur detection with OpenCV, threshold is domain dependent: https://pyimagesearch.com/2015/09/07/blur-detection-with-opencv/
- 3-D Scene Graph (fixed Laplacian threshold flags low-texture frames; adaptive threshold): https://arxiv.org/pdf/1908.04929
- sharp-frame-extractor (sharpest frame per time window): https://awesome.ecosyste.ms/projects/github.com%2Fcansik%2Fsharp-frame-extractor
- sharp-frames-python (batched sharpest-frame selection): https://github.com/reflct/sharp-frames-python
- Filtering video frames by sharpness for photogrammetry: https://ryanfb.github.io/etc/2015/01/22/filtering_video_frames_by_sharpness_for_photogrammetry.html
- RF-DETR licences (Nano-Large Apache-2.0): https://raw.githubusercontent.com/roboflow/rf-detr/HEAD/README.md
- DepthART write-up (ACM MM 2026): https://finance.sina.cn/stock/jdts/2026-10-07/detail-iniuksym4764240.d.html
- Taming Self-Training for Open-Vocabulary Detection (SAS-Det): https://arxiv.org/html/2308.06412v3 ; DAT: https://arxiv.org/pdf/2605.03642

## 2026-11-21

**Summary.** Four pull requests are open: #59 (dev, task 29c), which already contains #55, #57 and #58, so I started from #59.
Next to be coded are tasks 29d-29g. Today I went back to the one real problem from Alex's own runs: on 11-18 training crashed in its
first seconds, yet the notebook carried on and only the *save* step complained ("No such file: detector.pt"). The dev fix (11-19)
repaired the resume file and added a "does detector.pt exist?" check after training. I checked why this happened at all, in the
source code of the tools: in Colab, a `!command` line that fails only stores its exit code in a hidden variable (`_exit_code`) and
never raises an error (colabtools `_system_commands._system_compat`; same in IPython 9.8 `system_piped`), so "Run all" happily runs
every later cell. The spatial notebook still has 10 such `!python -m claudeknows ...` steps without a check (download, import from
Drive, OWLv2 auto-boxing and fill-in, contact sheets, summary, report, the composite A/B run, the distance check), the gold-set
notebook 2 more (import, auto-boxing), plus `!pip install` and `!git` in all three notebooks. A failed fill-in or report step today goes unnoticed and later cells show results from stale or
half-made files. **One roadmap change:** new task 29h, "every notebook step stops Run all with a plain message when it fails". It is
not a model-training technique, but it protects every training run Alex starts and costs about an hour of dev time. Nothing new on
models: no new Apache-2.0 detector or depth release found since 11-20 (Depth Anything 3 from Nov 2025 is still the newest; already
discussed 10-19). The Colab free tier is unchanged in 2026 (Colab moved into Google AI plans on 22 Sep 2026, a paid perk only; free
T4 still has no guarantee and a ~90-minute idle disconnect, which task 23n's resume already covers). rfdetr.roboflow.com was not
reachable from this session.

### Recommendations

**1. Notebook steps that fail stop "Run all" (new task 29h; small effort, very low risk).**
- What: one tiny helper, defined in the first code cell of `spatial_colab.ipynb`, `learning_loop.ipynb`, `gold_set.ipynb` (and
  `try_spatial.ipynb` if it has `!` steps), used instead of bare `!` lines:
  ```python
  def step(cmd, what):
      get_ipython().system(cmd)
      code = get_ipython().user_ns.get("_exit_code", 0)
      if code != 0:
          raise SystemExit(f"Step '{what}' failed (exit code {code}), so the notebook stopped here. "
                           "The lines just above say why. Fix or retry, then Runtime -> Run all again.")
  ```
  `get_ipython().system` is exactly what `!` calls, so output still streams live into the cell (progress bars too); the only change is
  the check. Build `cmd` as a plain Python f-string with `shlex.quote()` around paths (e.g. `DRIVE_DIR`, `folder`, `out`) instead of
  `$VAR` expansion, and keep `{` `}` out of the final string (Colab runs `var_expand` on it).
- Where: every `!python -m claudeknows ...`, `!pip install ...`, `!git clone/fetch` line; inside the contact-sheet `for` loop too.
  Leave purely informational lines (`!git log -1`, `!ffmpeg -version | head -1`) as `!`. Keep the existing "detector.pt missing"
  message after training (it adds the resume hint); it now becomes a second safety net. For the optional composite A/B cell, a failure
  should stop only that comparison, not lose the main model: it runs after `detector.pt` is saved to Drive, so stopping there is fine.
- Tests (CPU, no Colab): a test reads every notebook JSON and fails if any code line starts with `!python`, `!pip` or `!git clone`/
  `!git fetch` (allow-list `!git log`, `!ffmpeg -version`); a test executes the helper's source with a fake `get_ipython()` whose
  `system()` sets `_exit_code` to 0 / 2 and checks that 0 passes and 2 raises `SystemExit` with the step name in the message.
- Why here: Alex runs the notebooks with one "Run all" and is new to this; the only crash he has hit so far looked like a different
  problem because of exactly this behaviour. Phase 2 makes it more important: the loop notebook will soon be the routine thing he
  runs, and a silent failure there could, for example, leave old auto-labels in place while later cells report as if all is well.
- Expected gain: no accuracy gain; it removes a whole class of confusing "it says done but nothing changed" runs and wasted GPU time.
  Risk: very low (if a command that used to "fail harmlessly" now stops the notebook, that is a real bug surfacing). Licence: own
  code; IPython (BSD-3) and colabtools (Apache-2.0) behaviour only.
- Alternative considered: Colab's `%shell` line magic raises `CalledProcessError` on failure, but the message is a raw traceback and
  it is Colab-only; `%%bash` (IPython raises by default) splits Python and shell into separate cells. The helper is clearer.

### Considered but not recommended
- **Running each step with `subprocess.run(..., check=True)`:** in a notebook, a child process's output is not shown in the cell unless
  captured and re-printed line by line (progress bars break); `get_ipython().system` keeps Colab's live output.
- **Switching notebooks to Python-function calls everywhere (no shell steps):** the learning-loop notebook already does this; for the
  spatial notebook it is a bigger rewrite and loses the clean command-line logs. Not worth it now.
- **Paid Colab (Google AI plans, Sep 2026) for steadier GPUs:** a cost decision, not needed; resume (23n) handles disconnects.
- **New detectors / depth:** nothing new under Apache-2.0 found since 11-20; Depth Anything 3 (Nov 2025) still the newest.

### For Alex to decide
- Whether 29h should jump the queue and be done before 29d-29g: it is small and protects every run. By the rules it goes after the
  current phase-2 tasks; tell the dev routine in "Notes from Alex" if you want it first. Still open from earlier: switching OWLv2 to
  "text + examples" after 29f/29g (11-20), RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small (10-19), SAM 3 as a third labeller
  (11-07), fresh gold photos when the wear warning appears (11-13).

### Sources
- Google colabtools, `_system_commands.py` (`!` stores `_exit_code`, never raises; `%shell` calls `check_returncode()`): https://github.com/googlecolab/colabtools/blob/main/google/colab/_system_commands.py
- IPython 9.8.0 source (`interactiveshell.py` `system_piped`/`system_raw` set `_exit_code`; `magics/script.py` `%%bash` raises `CalledProcessError` unless `--no-raise-error`): https://github.com/ipython/ipython/blob/main/IPython/core/interactiveshell.py , https://github.com/ipython/ipython/blob/main/IPython/core/magics/script.py
- IPython issue on inconsistent `_exit_code`: https://www.github.com/ipython/ipython/issues/9149
- Colab moves into Google AI plans (22 Sep 2026): https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/
- Colab FAQ (free-tier dynamic limits, no guaranteed GPU): https://research.google.com/colaboratory/intl/en-GB/faq.html
- Depth Anything 3 (latest family release, Nov 2025): https://arxiv.org/abs/2511.10647v1

## 2026-11-20

**Summary.** Two pull requests are open: #57 (research 11-19, which already includes `main` and the new gold-set notebook) and #55
("survive a broken resume file", a dev branch). I started from #57, the newest; #55 is separate and not included here. Next to be coded
are tasks 29c-29f. Yesterday's task 29f will, for the first time, measure how well OWLv2 finds each object on Alex's checked photos. Today
I looked at the obvious follow-up: **if OWLv2 turns out weak on keys (likely), what is the cheapest way to make it better without
training it?** OWLv2 is the gatekeeper for keys: every keys training photo is boxed by it (Open Images has no key boxes), and it is
one of the two labellers that must agree before a walk frame becomes training data. Today it is asked with one short sentence per
object (`autobox.PROMPTS`, e.g. "a bunch of keys"). OWLv2 can also be asked with **example pictures**: give it a few boxed examples of
the object, turn each into the same kind of "what this object looks like" vector the text sentence produces, and average them. The
original OWL-ViT paper reports this one-example ("image-conditioned") mode at 41.8 AP50 on COCO classes it was never trained on, against
26.0 for the previous best method, rising to 46.8 with 10 examples averaged; Prova (AAAI 2025) found that mixing text and picture
"prototypes" beats text alone by 3-6 AP. In this project the examples would be the boxes Alex has already said "yes" to in review
batches (stored as `by="alex"`), plus Open Images human boxes for bottles and shoes, so OWLv2 learns what *his* keys look like in
*his* rooms, at the cost of one extra matrix multiply per photo. I checked the `transformers` 5.23 source: the built-in
`image_guided_detection` picks the example box automatically (the "most object-like" box in the example photo, not the one a person
boxed), which is known to work poorly, so the task spells out the right way using the model's own `class_predictor` and
`box_predictor`. **One roadmap change:** new task 29g, an optional "text + examples" OWLv2 mode, off by default; switching it on is
Alex's decision once 29f shows the numbers. Nothing new on detectors: RF-DETR 1.12.0 (5 Nov 2026) only adds export metadata.
arxiv.org, huggingface.co and mdpi.com were not reachable from this session, so paper details come from search summaries
(provisional); the `transformers` details come from reading the installed-package source directly.

### Recommendations

**1. Example-boosted OWLv2 queries: "text + examples" mode (new task 29g; small-medium effort, low risk because it is off by default).**
- What: for each object build ONE query vector `q = normalise((1 - a) * normalise(t) + a * normalise(v))`, where `t` is today's
  text embedding (from `PROMPTS`) and `v` is the mean of the normalised embeddings of up to 20 boxed example crops of that object.
  `a = 0` is exactly today's behaviour; try `a = 0.5` (mix) and `a = 1.0` (examples only). OWL-ViT averages example embeddings
  the same way; Prova mixes text and picture prototypes.
- How (verified against the `transformers` 5.23 OWLv2 source):
  - Example embedding: run the usual forward pass on the example photo (`model(**processor(text=..., images=...))`). The output has
    `class_embeds` (one already-normalised vector per image patch) and `pred_boxes` (one box per patch, centre-x/centre-y/w/h as
    fractions of the padded square). Convert the example's box (fractions of the photo) to the padded square (`x * w / side`,
    `y * h / side`, `side = max(w, h)`, as `owl_detector` already does in reverse), pick the patch whose `pred_boxes` box has the
    highest IoU with it, and use that patch's `class_embeds`. Skip the example if the best IoU is below 0.5 (say how many were skipped).
    Do NOT use `model.image_guided_detection`: it ignores the given box and takes the most "object-like" box in the example photo.
  - Detection with `q`: after today's forward pass, `feats = out.image_embeds.reshape(1, -1, D)`;
    `logits, _ = model.class_predictor(feats, query_embeds=Q[None])` (Q = the three query vectors, one per object);
    `scores = sigmoid(logits)`; boxes = the same `out.pred_boxes`; then the same per-object cut-off and NMS as now. One extra small
    matrix multiply per photo; no new model download.
  - Where the examples come from (never gold, never test): `by="alex"` boxes from answered review questions (the only human key
    boxes that exist outside the gold set), plus `by="openimages"` human boxes from the TRAIN split for bottles and shoes. Reject any
    photo where `gold.is_gold` is true. Pick up to 20 per object, seeded; under 3 examples for an object, that object stays text-only
    and the summary says so.
  - Freeze it: save the three vectors with the list of example files, their hashes, `a` and the OWLv2 model name to Drive
    `claudeknows_models/owl_queries.pt`; reuse it every run. Rebuild only while an object has fewer than 20 examples and new `alex`
    boxes exist, and print "OWLv2 queries version N (keys: 7 examples)" in the loop summary, so a change of labeller is always
    visible and never silent. Add the query version to 29f's cache key so the labeller check re-runs when the queries change.
  - Flag `--owl-mode text|mix|examples` (default `text`) on `autobox` and in the loop notebook.
- How to decide (report only, like 29f): score changes, so a fixed cut-off of 0.3 does not mean the same thing in each mode. Compare
  modes by precision and recall at several cut-offs (0.15-0.6): for bottles and shoes on held-out Open Images VALIDATION photos with
  human boxes (not gold); for keys only in the 29f gold table, where 29f simply gets one row per mode. The loop never switches mode
  or cut-off by itself (that would tune on gold); if "mix" finds clearly more keys at similar precision, the summary says so as a
  suggestion for Alex.
- Tests (CPU, fake model objects returning fixed tensors): `a = 0` gives exactly today's boxes and scores; the example picker chooses
  the patch whose box matches the given box, not the highest-scoring one; best IoU < 0.5 -> skipped; a gold photo is never used as
  an example; fewer than 3 examples -> that object stays text-only; same inputs and seed -> same vectors; saved file reloads to
  identical vectors and is not rebuilt when nothing new exists.
- Why here: keys are the weakest object and OWLv2 decides which key boxes exist at all. Alex's "yes" answers are the only checked
  key boxes in his rooms; today they only become training data for the detector. Feeding a few of them back to OWLv2 as examples
  helps it on the next walk too, so each answer is worth more. It needs no training, no new model and costs nothing at run time.
- Risks: examples taken only from review batches are "hard" cases (that is fine for a prototype), and a wrong "yes" from Alex would
  pull the query toward the wrong thing (capped by averaging up to 20). Self-reinforcement is limited because only human-confirmed
  boxes are used, never OWLv2's own boxes.
- Licence: own code; OWLv2 weights and `transformers` Apache-2.0 as now. Expected gain: unknown for keys until 29f measures it; the
  literature suggests a clear gain for classes that text describes badly (keys: "a bunch of keys" vs. a single car key on a table).

### Considered but not recommended
- **Text prompt ensembles only (several sentences per object, e.g. "a key", "a car key", "keys on a keyring", averaged):** OWL-ViT
  averages 7 templates, but a 2026 aerial benchmark (arXiv 2601.22164) found synonym expansion and prefixes gave no meaningful gain;
  examples carry information text cannot. Could be added as `PROMPTS` lists later at no cost if 29f shows text is the weak part.
- **Fine-tuning OWLv2 on the confirmed boxes:** 100M+ parameters, few confirmed boxes, and it would make the two labellers less
  independent; the query-only change keeps OWLv2 frozen.
- **VisTex-OVLM (ICCV 2025; examples turned into text tokens):** stronger few-shot results, but needs training extra blocks and
  was shown on GLIP / Grounding DINO, not OWLv2.
- **Using OWLv2's own confident boxes as examples:** circular (it would confirm what it already sees); only human-checked boxes.
- **New detectors / depth:** RF-DETR 1.12.0 (5 Nov 2026) adds export metadata only; nothing else new under Apache-2.0.

### For Alex to decide
- Not now, but later: when 29f and 29g have run, whether to switch OWLv2 from text-only to "text + examples" (the summary will
  show the keys numbers side by side). Still open from earlier: RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small
  (10-19), SAM 3 as an optional third labeller (11-07), fresh gold photos when the wear warning appears (11-13), a lower OWLv2 keys
  cut-off if 29f suggests it (11-19).

### Sources
- OWL-ViT, Simple Open-Vocabulary Object Detection (ECCV 2022; one-shot image-conditioned 41.8 AP50 vs 26.0, 10 examples 46.8, example embeddings averaged): https://arxiv.org/pdf/2205.06230 , https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136700714.pdf
- OWL-ViT prompt templates (7 CLIP prompts averaged per class): https://arxiv.org/pdf/2306.09683v3.pdf
- Prova, Comprehensive Multi-Modal Prototypes (AAAI 2025; text + visual prototypes, +2.9 to +6.2 AP): https://arxiv.org/abs/2412.17800 , https://ojs.aaai.org/index.php/AAAI/article/view/32232
- VisTex-OVLM, Visual Textualization for Image Prompted Object Detection (ICCV 2025): https://arxiv.org/html/2506.23785v1 , https://iccv.thecvf.com/virtual/2025/poster/1605
- OWLv2 visual-prompt query selection demo (default HF choice often underperforms): https://vvmnnnkv-owlv2-visual-prompt.hf.space/
- Open-vocabulary detectors on aerial images (prompt engineering gave no meaningful gain): https://arxiv.org/pdf/2601.22164
- Eyewear auto-labelling with zero-shot detectors (prompt testing and threshold calibration needed): https://mdpi.com/2079-9292/13/23/4763
- SAM 3 (ICLR 2026; OWLv2 as strongest open baseline): https://arxiv.org/pdf/2511.16719
- `transformers` OWLv2 source (5.23.0; `class_predictor`, `box_predictor`, `embed_image_query` picks the highest-objectness box): https://github.com/huggingface/transformers/blob/main/src/transformers/models/owlv2/modeling_owlv2.py
- RF-DETR changelog (1.12.0, 5 Nov 2026): https://rfdetr.roboflow.com/develop/changelog/

## 2026-11-19

**Summary.** One pull request is open: #55 ("survive a broken resume file"). It was branched before #56 (the new gold-set notebook)
was merged into `main`, so I started from #55 and merged `main` into it; this branch has both. Next to be coded are tasks 29c, 29d
and 29e. What changed this week: **Alex now has a way to build the gold set** (the `gold_set.ipynb` notebook from #56). That means
there will soon be a small set of photos whose boxes a person has checked, and today I looked at what else that set can tell us
beyond the promote/keep decision. The whole loop rests on one rule: a walk frame becomes training data only when the current detector
and OWLv2 agree. Nobody has measured how good the two labellers are on Alex's own rooms. The spot checks from task 29 measure only one
thing (how often *accepted* boxes are wrong), need about 7 walks before they say anything, and cannot show the other failure: real
objects that **neither** labeller finds, or that only one finds, so they never become training data. For keys, the weakest object,
that is the likely problem. Papers on self-training for detection keep finding the same two things: precision and recall of
pseudo-labels pull against each other as the cut-off moves, and they differ a lot between classes (HyperMODEST 2023; LEOD, CVPR 2024),
so they should be measured per class on checked labels. The gold set can do that today at almost no cost (one OWLv2 pass over ~50
photos). **One roadmap change:** new task 29f, a "labeller check" on the gold set, report only. I also looked at Qwen3-VL (Apache-2.0)
as a stronger labeller for keys, and at Video Depth Anything Small; neither is worth adding now (below). Nothing new on detectors:
RF-DETR's latest release is still 1.11.2 (3 Oct 2026). Several sites (voxel51.com, blog.roboflow.com, arxiv.org) were not reachable
from this session, so some details come from search summaries (provisional).

### Recommendations

**1. Labeller check on the gold set: how good are OWLv2, the detector and the "both agree" rule, per object (new task 29f; small effort, low risk).**
- What: a function `labeller_check(gold_samples, det, owl)` (in `drift.py`, reusing `autobox.iou` and `drift.wilson`) that runs, on
  every gold photo, (a) OWLv2 at its cut-offs (`autobox.THRESHOLD`), (b) the current detector at its per-object cut-offs (task 23m),
  and (c) the agreement rule from `selflabel.agree` (same label, IoU >= 0.5, both above cut-off; mean box). Each is matched to the
  gold boxes (same label, IoU >= 0.5, each gold box matched at most once, highest score first). Per object it reports:
  - **precision** (of the boxes it proposed, how many are real) and **recall** (of the real boxes, how many it found), each with
    the Wilson 95% range (`drift.wilson`), and the box counts;
  - for OWLv2 only: the same two numbers at cut-offs 0.15 / 0.2 / 0.25 / 0.3 / 0.4 / 0.5, as a small table (this shows whether
    lowering the keys cut-off, as task 23m allows, would find more keys without many false boxes).
  The steadiness rule is left out (gold photos are single frames); say so in the report: "before the steadiness check".
- Where it shows: one block in `drift_report.txt` and the loop summary, e.g. "keys: agreed boxes are right 18 of 19 (95%, range
  75-99%) and find 19 of 31 real keys (61%, range 44-76%); OWLv2 alone finds 24 of 31 at 0.3". Under 10 gold boxes of an object
  print "too few gold boxes for <object>" instead of numbers.
- When it runs: in the learning-loop notebook after labelling, only when the gold set's hash or the detector version changed
  since the last check (store the results in Drive `claudeknows_models/labeller_check.json` with both ids), so normal runs cost
  nothing. One OWLv2 pass over ~50 photos is about a minute on a T4.
- **Report only.** It must never change a cut-off, the agreement rule or the gate by itself. Choosing labeller settings by their gold
  score would make the gold set a tuning set, and the gate's "better on gold" would then be less honest. If the numbers argue for a
  change (say, OWLv2 keys cut-off 0.2), that is a decision for Alex, written in the summary as a plain suggestion.
- Why here: the loop's safety rests on "two labellers agree, so the label is probably right". This turns "probably" into a number per
  object, right away instead of after ~7 walks, and it adds the missing half (recall): if agreed boxes find only, say, a third of the
  real keys, the loop will keep learning shoes and bottles however good its precision is, and 29b/29c can only partly fix that.
  It also gives a fair baseline for any future third labeller (SAM 3, LLMDet, Qwen3-VL): run the same check and compare.
- Tests (CPU, fake detector/OWLv2 functions returning fixed boxes): a perfect labeller gives precision = recall = 1; a labeller that
  adds one wrong box per photo halves precision and keeps recall; a box with the wrong label counts as wrong; one gold box matched
  by two proposals counts once; agreement needs both; under 10 gold boxes -> "too few"; a second run with the same gold hash and
  detector version does not call the labellers again; nothing in `THRESHOLD`, the cut-offs or the gate changes.
- Licence: own code; OWLv2 Apache-2.0 as now. Expected gain: no direct mAP change; it shows where the self-labels are weak (most
  likely keys recall), so later choices are made on evidence instead of guesses.

### Considered but not recommended
- **Qwen3-VL-2B/4B as a labeller for keys (Apache-2.0, released Oct 2025; returns boxes as JSON, 0-1000 coordinates):** may well
  find keys better than OWLv2, and 2B runs on a free T4. But it gives no calibrated confidence score per box, which the agreement
  rule, the review ordering and the cut-offs all depend on; and its detection quality on small objects is not documented. Once 29f
  exists, it can be scored the same way; revisit then.
- **Weighting self-labelled boxes lower in the loss (soft pseudo-label weights, e.g. DeSimPL 2025, SCMT 2022):** the evidence is
  mixed (DeSimPL found weighting the class loss hurt; only the box loss helped), torchvision's Faster R-CNN has no per-image loss
  weights without rewriting its loss code, and the 30% cap plus two-labeller agreement already limit damage. Revisit if 29f or the
  spot checks show many wrong agreed boxes.
- **Video Depth Anything Small (Apache-2.0) for steadier distances on walks:** the official metric (metres) version is built on the
  Large model (CC-BY-NC, not usable commercially); a "Metric Small" repo exists but its terms are only a metadata tag. Distance is not
  a bottleneck now.
- **New detectors:** nothing new; RF-DETR 1.11.2 (Oct 2026) is still the latest found.

### For Alex to decide
- Nothing new today. Still open: RF-DETR / DEIMv2 vs the current detector (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3
  as an optional third labeller (11-07), fresh gold photos when the wear warning appears (11-13). Once 29f has run, it may suggest a
  lower OWLv2 cut-off for keys; that would be your call.

### Sources
- HyperMODEST, confidence filtering trades recall for precision in self-training (2023): https://arxiv.org/pdf/2304.14446
- LEOD: Label-Efficient Object Detection (CVPR 2024; pseudo-label precision/recall per class over rounds): https://arxiv.org/pdf/2311.17286 , https://openaccess.thecvf.com/content/CVPR2024/supplemental/Wu_LEOD_Label-Efficient_Object_CVPR_2024_supplemental.pdf
- Adaptive Class-Rebalancing Self-Training for detection: https://arxiv.org/pdf/2107.05031
- Zero-shot auto-labelling study (Voxel51; best thresholds ~0.2-0.5, vendor material, page not reachable here): https://voxel51.com/blog/zero-shot-auto-labeling-rivals-human-performance
- DeSimPL, soft pseudo-label weights for domain-adaptive detection (2025): https://www.themoonlight.io/review/de-simplifying-pseudo-labels-to-enhancing-domain-adaptive-object-detection
- SCMT, confidence-weighted pseudo-labels (IJCAI 2022): https://www.ijcai.org/proceedings/2022/0207.pdf
- Qwen3-VL (Apache-2.0, 2B released 21 Oct 2025, 2D grounding): https://gitee.com/x-github/Qwen3-VL , https://blog.roboflow.com/use-qwen3-vl-in-google-colab/
- WeDetect (CVPR 2026; open-vocabulary detector finetuned from Qwen3-VL, 13x faster): https://www.openaccess.thecvf.com/content/CVPR2026/supplemental/Fu_WeDetect_Fast_Open-Vocabulary_CVPR_2026_supplemental.pdf
- Video Depth Anything licences (Small Apache-2.0, Large CC-BY-NC; metric model from Large): https://gitee.com/chen-chaos/Video-Depth-Anything_iw3 , https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/blob/main/README.md
- RF-DETR changelog (latest 1.11.2, 3 Oct 2026): https://rfdetr.roboflow.com/latest/changelog/

## 2026-11-18

**Summary.** Ten pull requests are open. #52 (research 11-17) already contains #51 (task 28, the learning-loop notebook) and every
other open one, so I started from #52. Next to be coded are tasks 29, 29b, 29c and 29d. The last week of entries were all about the
loop's bookkeeping, so today I looked at **the photos themselves**. The loop now learns from walk videos, and the gold set includes
held-out walks, but walk frames look different from the training photos: they come from a phone **moving** while filming (motion
blur), they are **video-compressed** (HEVC/H.264, then saved again as JPEG), and indoor rooms are often dim (sensor **noise**). Most
of the "original" training set is still Open Images still photos, which are mostly sharp. The detector's training augmentation
(`detector.train_transform`) covers angle, size, position, perspective and colour, but has **nothing for blur, noise or compression**.
Robustness benchmarks find standard detectors keep only 30-60% of their accuracy on corrupted photos (Michaelis et al., COCO-C), and
work on detection under camera-shake blur (Sayed & Brostow, CVPR 2021) found failures grow with blur strength. The usual cheap fix is
to add these effects as training augmentation; studies report robustness gains with clean accuracy flat or slightly up, but not
always, so it must be A/B-tested. The blur filter in `frames.py` (threshold 60) removes only the worst frames, and a robot camera
(phase 3) will not have one at all. **One roadmap change:** new task 29e, an optional "phone camera" augmentation, off by default
until the A/B shows it helps. Licence note: do **not** use Albumentations for this. The old MIT package was archived in mid-2025
(last MIT release 2.0.8) and its successor AlbumentationsX is AGPL-3.0 (or paid); everything needed is already in `torch` /
`torchvision`. Nothing new on detectors (RF-DETR's last release found is 1.11.2, 3 Oct 2026; still Apache-2.0 for Nano-Large) or
depth. arxiv.org, ar5iv, openaccess.thecvf.com and docs.pytorch.org were not reachable from this session, so paper and doc details
come from search summaries (provisional).

### Recommendations

**1. "Phone camera" augmentation: motion blur, slight focus blur, sensor noise, JPEG compression (new task 29e; small effort, low risk).**
- What: with chance `degrade_p` (flag `--degrade-p`, default 0 = off until it proves itself; try 0.3) apply ONE effect, picked at
  random, to the training image **after** the composite paste, zoom crop and geometric steps (so pasted objects get the same blur
  as the rest of the photo and do not stand out as "sharp stickers"):
  - motion blur (weight 0.4): a straight-line kernel through the centre, length 0.5-1.5% of the image's short side (about 3-10 px at
    640 px), random angle 0-180 degrees, normalised to sum 1, applied with `torch.nn.functional.conv2d` (`groups=3`,
    `padding="same"`, reflect-pad first so edges do not darken);
  - focus blur (0.2): `v2.GaussianBlur(kernel_size=5, sigma=(0.3, 1.2))`;
  - sensor noise (0.2): `v2.GaussianNoise(mean=0, sigma=0.01-0.03, clip=True)` (images here are float 0-1);
  - compression (0.2): `v2.JPEG(quality=(30, 75))`, which needs uint8: `(img*255).round().to(torch.uint8)`, then back to float /255.
  Boxes do not change (these are pixel-only effects), so no box code is touched. If the installed torchvision is too old for
  `JPEG` (added 0.18) or `GaussianNoise` (added 0.19/0.20), skip that effect and print once which ones are on; Colab's torchvision
  is far newer. Not for validation, gold or test photos.
- Why here: walk frames and a future robot camera are blurrier, noisier and more compressed than the Open Images photos that make
  up most of the training set; the gold set's walk frames are exactly where this gap shows. It also gives the model practice on the
  blurrier frames the self-labelling stage will meet. It costs almost nothing per image on a free Colab GPU.
- How to test (CPU): a 1-px-wide white line on black, motion blur at angle 0 spreads only along the row; every effect keeps boxes
  and labels identical and output in 0-1; `degrade_p=0` gives exactly today's output; with a fixed seed the choice is repeatable;
  the uint8 round trip of `JPEG` keeps shape and dtype float32.
- How to decide: same A/B as earlier options (23b/23k): spatial notebook run with `--degrade-p 0` vs `0.3`, paired difference with
  the 23f range on validation, plus a "stress" line in the report that scores the test photos again with a fixed, seeded motion
  blur (length 1% of short side) so the gain on blurry frames is visible. Keep it on (notebook + loop recipe) only if overall
  validation mAP does not drop (lower bound above -0.01) and own-footage or stress mAP rises. Add `degrade_p` to
  `retrain.recipe_of` so turning it on in the loop re-measures the noise floor through the existing path.
- Licence: own code on `torch`/`torchvision` (BSD-3). Avoid Albumentations >= 2.0.9 / AlbumentationsX (AGPL-3.0).
- Expected gain: mostly on walk frames and blurry/dim own footage (the gold set's hard cases); roughly neutral on sharp photos.
  Realistic: a few mAP points on blurred photos, little or nothing on sharp ones. It may also make the current model and OWLv2
  agree more often on walk frames (more self-labels), which the 11-15 agreement-rate line in task 29 would show.

### Considered but not recommended
- **Deblurring walk frames before training or labelling (e.g. 2025-2026 video-deblur models):** a second heavy model in the loop;
  Sayed & Brostow found deblurring only partly fixes detection. Augmentation is far cheaper.
- **Blur-type conditioning / special blur labels (Sayed & Brostow 2021):** bigger gains in their study but needs model changes to the
  torchvision detector. Revisit only if the stress score stays low after 29e.
- **Lowering the `frames.py` blur threshold so more blurry walk frames are kept:** blurry frames also give worse OWLv2 boxes; keep the
  filter as it is until 29e shows the detector copes with blur.
- **MoGe-2 ViT-S (metric depth + camera focal length from one image; code MIT):** could give metres for video frames that have no
  EXIF focal length, but the upstream weights' licence is not stated by the authors (third-party mirrors disagree). Not usable for a
  possibly commercial project until that is clear.
- **Albumentations (MotionBlur, ImageCompression ready-made):** see licence note above.
- **New detectors / depth:** nothing new under Apache-2.0 since 11-17.

### For Alex to decide
- Nothing new today. Still open: whether to add a "make the gold set" notebook before task 29 (asked in PR #51), fresh gold photos
  when the wear warning appears (11-13), RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as an
  optional third labeller (11-07).

### Sources
- Michaelis et al., Benchmarking Robustness in Object Detection (COCO-C; detectors keep 30-60% under corruption): https://arxiv.org/abs/1907.07484 , https://github.com/open-mmlab/mmdetection/blob/v2.5.0/docs/robustness_benchmarking.md
- Sayed & Brostow, Improved Handling of Motion Blur in Online Object Detection (CVPR 2021): https://arxiv.org/abs/2011.14448 , https://mlanthology.org/cvpr/2021/sayed2021cvpr-improved
- Corruption augmentation and clean accuracy (mixed results, needs A/B): https://arxiv.org/pdf/2111.07239 , https://arxiv.org/pdf/2305.13509 , https://arxiv.org/pdf/2103.13886
- Synthetic motion blur with random kernel lengths/angles in training (PVUW 2024): https://arxiv.org/pdf/2406.17005
- torchvision `v2.JPEG` (0.18) and `v2.GaussianNoise`: https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.v2.JPEG.html , https://docs.pytorch.org/vision/0.20/generated/torchvision.transforms.v2.GaussianNoise.html
- Albumentations licence change (MIT archived at 2.0.8; AlbumentationsX AGPL-3.0 or commercial): https://albumentations.ai/blog/2025/01-albumentationsx-dual-licensing/ , https://albumentations.ai/docs/license/
- MoGe-2 (code MIT; ViT-S weights licence unstated upstream): https://arxiv.org/abs/2507.02546 , https://huggingface.co/Heliosoph/moge-2-vits-normal-onnx
- RF-DETR changelog (latest found 1.11.2, Oct 2026): https://rfdetr.roboflow.com/latest/changelog/

## 2026-11-17

**Summary.** Nine pull requests are open. #51 (task 28, the learning-loop notebook) already contains every other open one
(#42, #43, #45-#50), so I started from #51. Next to be coded are tasks 29, 29b and 29c. Today I looked at **what happens before
each loop retrain**, now that `loop.py` exists. Colab's disk is new every session, so `prepare_training_photos` rebuilds the
original training photos from scratch every time a retrain happens: it streams the Open Images label, box and metadata files
(about 5 GB together: 2.7 GB labels, the v6 box file and the metadata file for credits), downloads ~1,000 photos again, and runs
OWLv2 twice over all of them (`autobox run` + `fill`). That costs time on a free GPU session before training even starts. It also
means **the "original" half of every retrain is a slightly different data set each time**: `_save_whole` quietly skips any photo
that times out and the next candidate fills its place, and OWLv2 boxes near the 0.3 / 0.4 cut-offs can flip between runs (fp16 /
GPU type, see sources), which also moves photos between the train and validation splits. The gate's noise floor (task 27/28) only
measures seed-to-seed spread on **one** data set; Bouthillier et al. (MLSys 2021) found that data-sampling variance is a large
source of variance in benchmark results, often bigger than initialisation, so a "gain" could partly be data reshuffling the floor
never measured. Colab's own FAQ also warns that Drive operations time out on folders with very many files, and the standard advice
is to keep a dataset in Drive as one archive and copy it to local disk. **One roadmap change:** new task 29d, freeze the original
training set once as a single archive in Drive and reuse it. Nothing new on detectors (still no new Apache-2.0 release found for
Nov 2026; RF-DETR Nano-Large remains the open option, YOLO26 is AGPL) or depth. arxiv.org and several paper sites were not
reachable from this session, so paper details come from search summaries (provisional).

### Recommendations

**1. Freeze the original training photos once in Drive and reuse them in every retrain (new task 29d; small-medium effort, low risk).**
- What: the first time the loop retrains, build the original set as today, then save it to Drive
  `claudeknows_models/training_set/` as ONE uncompressed `.tar` (JPEGs don't compress further) plus `manifest.json`: every file
  path with its sha256, the `boxes.json` files, counts per object and per source (Open Images / own footage / negatives), date,
  the git commit and the settings used (cap 300, negatives 120, OWLv2 thresholds 0.3 / 0.4). Write to a temporary name, then
  rename, so a disconnect never leaves half a snapshot. Every later retrain copies the one tar to local disk, unpacks it into
  `root`, checks the hashes and skips download / import / auto-boxing completely.
- When to rebuild: only when Alex's own-footage folders (`claudeknows_photos/<object>/`, `together/`, `empty/`, not `walks/`)
  have changed (compare a list of file names + sizes stored in the manifest), when a hash check fails, or when the settings above
  change. Say so in the summary: "training photos: snapshot ts-2026-11-20 (1,034 photos) reused" or "rebuilt: 3 new videos in
  claudeknows_photos/keys".
- Why here: (a) **time** — every retrain currently re-streams ~5 GB of CSVs, re-downloads the photos and runs OWLv2 twice; my rough
  estimate is 15-30 minutes of a free Colab session, and longer sessions are more likely to be cut off (Google does not publish
  limits; third-party guides say up to ~12 h, often less). (b) **fair gate** — with a fixed set, the candidate's training data
  differs from the previous candidate's only by the new self-labelled walk frames, which is exactly what the gate is meant to
  judge, and the validation split used for early stopping and score cut-offs (23m) stays the same. (c) **Drive** — one large file
  instead of ~1,000 small ones avoids Drive's many-files timeouts.
- Make the noise floor follow it: add the snapshot id (first 12 hex characters of the manifest's sha256) to
  `retrain.recipe_of`, so a rebuilt snapshot triggers the existing "measured with different training settings: measure it again"
  path, and save `training_set` in each candidate checkpoint and in `versions`. Note in the summary that the very first model
  (from the spatial notebook) was trained on its own download, so the first comparison is not yet like-for-like.
- How: own code in `loop.py` (`prepare_training_photos(root, photos_dir, snapshot_dir=None, ...)`), standard library only
  (`tarfile`, `hashlib`, `json`, `os.replace`). Gold photos are still removed later by `retrain._data` as today; the snapshot stays
  in Drive only, never in git. Tests (CPU, fake `run` function that records commands and writes a few tiny files): the first call
  builds and writes tar + manifest; a second call into an empty `root` with the snapshot runs no download/autobox command and
  restores identical files; a corrupted file in the snapshot triggers a rebuild with a message; adding a file to the own-footage
  folder triggers a rebuild; a different snapshot id changes `recipe_of`.
- Size: ~1,000-1,500 JPEGs at most 960 px, roughly 0.2-0.4 GB; fine for a free Drive (15 GB). Licence: own code; Open Images photos
  stay CC BY with the credits file inside the snapshot.
- Expected gain: shorter loop runs and fewer runs lost to disconnects; a gate whose noise floor matches what actually changes
  between candidates. No change to the model or to the 30% / replay rules.

### Considered but not recommended
- **Making the loop's retrain resumable after a disconnect (task 23n already has `--resume`):** on 11-16 the dev routine asked Alex
  to say if Colab cuts him off. With the snapshot, a lost run is cheaper to repeat; leave it to Alex's answer.
- **Packing walk frames into archives too:** they are already one folder per walk (~240 frames at most), well below the sizes where
  Drive times out. Revisit if a walk folder grows past a few thousand files.
- **Running OWLv2 in fp32 / fixed GPU type to make boxes repeatable:** the snapshot removes the need, since boxes are made once.
- **DVC / lakeFS-style dataset versioning tools:** too heavy for one notebook; a tar + manifest with hashes gives the same guarantee here.
- **New detectors / depth:** nothing new under Apache-2.0 in Nov 2026. YOLO26 is AGPL.

### For Alex to decide
- Nothing new today. Still open: whether to add a "make the gold set" notebook before task 29 (asked in PR #51), fresh gold photos
  when the wear warning appears (11-13), RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as an
  optional third labeller (11-07).

### Sources
- Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks (MLSys 2021): https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html , https://arxiv.org/abs/2103.03098
- Colab FAQ (Drive timeouts with many files, limits not published): https://research.google.com/colaboratory/faq.html
- Zip-on-Drive, copy-then-unpack practice for Colab: https://forums.fast.ai/t/how-to-work-fast-with-files-on-google-drive/43011 , https://discuss.pytorch.org/t/google-colab-dataset-uploading/117141
- Colab free-tier limits overview (third-party, unofficial): https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations
- Floating-point non-determinism on GPUs (why repeated OWLv2 runs can differ near a cut-off): https://arxiv.org/pdf/2408.05148 , https://arxiv.org/html/2506.09501v2
- Experience replay in continual learning (the fixed "original" half of each retrain): https://arxiv.org/pdf/1811.11682
- Detector licences: https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md , https://learnopencv.com/yolov26-real-time-deployment/ , https://lightly.ai/blog/best-ultralytics-alternatives-in-2026

## 2026-11-16

**Summary.** Seven pull requests are open. #49 (research 11-15) already contains #48, #47, #46, #45, #43 and #42, so I started
from #49. Next to be coded is task 28 (the learning-loop notebook), which shows Alex's yes/no review batch (at most 20 questions
per walk). Today I looked at **how many of those 20 questions are really different questions.** Walk frames are taken twice a second,
and near-identical frames are dropped, but the same object still shows up in several frames in a row. If only OWLv2 (or only the
detector) sees a key on a table, `label_walk` makes one question **per frame**, so one key can take, say, 6 of the 20 places. Each of
those frames also stays held back until its own question is answered, and questions past the cap of 20 are never asked. Work on
video labelling and video active learning says the same thing: frame-by-frame selection wastes the budget on near-duplicates.
Ince et al. (ICIP 2021) link detections over time into "tracklets" and have the person check a whole tracklet at once (up to 96%
less annotation work in their drone videos); SPAM (2024) labels "track-centric" instead of frame-centric; CUTAL (May 2026) finds that
picking clips by uncertainty alone picks neighbours with the same uncertainty and spreads picks out over time instead. **One roadmap
change** (new task 29c): group questions about the same object in neighbouring frames and ask once. Nothing new on detectors
(no new Apache-2.0 release found for Nov 2026; RF-DETR Nano-Large is still the open option, YOLO26 is AGPL) or depth. arxiv.org was not
reachable from this session, so paper details come from search summaries (provisional).

### Recommendations

**1. Ask once per object, not once per frame (new task 29c; small effort, low-medium risk).**
- What: before the questions are ordered and capped in `selflabel.label_walk`, link questions into short "tracks": same object
  label, frames at most 2 positions apart in walk order, and box IoU > 0.3 (`STEADY_IOU`, the same rule the steadiness check
  uses) with the track's last box. At most one box per frame in a track (keep the best IoU), and at most 8 frames per track (about 4 s
  of walk at 2 frames per second) so a track cannot drift onto a different object. Each track becomes **one** question. Show its
  highest-scoring member's frame and box (same plain view as now: photo, box, "Is this a <object>?", no score, no frame count).
  Order tracks by the highest disagreement among their members, then apply the cap of 20 to tracks.
- Answer: `apply_answers` applies a track's yes/no to every member. "Yes" adds each member's own box to its own frame (marked
  `by="alex-track"` so the drift report can tell them apart from single answers); "no" removes every member's question. Frames become
  trainable as soon as their open questions are gone, as now.
- Why here: the question budget is the scarcest thing in the loop (Alex's time), and keys, the weakest object, are the object most
  likely to be seen by only one labeller and so to need questions. Grouping lets the same 20 answers resolve several times more frames,
  and fewer questions fall past the cap. It also fits the rarest-object-first cap (29b): more key frames become usable.
- Risk: one wrong "yes" now adds up to 8 wrong boxes instead of 1 (and one right "yes" adds up to 8 right ones). Guards: the strict
  link rule and the 8-frame limit; the audit spot checks (task 29) still sample single agreed boxes; the drift report should show the
  "no" rate for track questions separately. Audit questions (task 29) are never grouped.
- How: own code in `selflabel.py` (numpy/IoU only, reuse `autobox.iou`); question records get `"members": [{"frame", "box", "score"}]`;
  log line "N per-frame questions grouped into M questions". Tests: 6 neighbouring frames with the same OWLv2-only key box shifting a
  little -> 1 question, and "yes" makes all 6 frames trainable (when they have no other open questions); two different objects in the
  same frames -> 2 questions; a gap of 3 frames starts a new track; a 10-frame run becomes 2 tracks (8 + 2); "no" adds no box anywhere.
- Expected gain: depends on how long objects stay in view in real walks; if a one-labeller object is typically seen in 3-6 frames,
  the same 20 answers cover roughly 3-6 times as many frames. The walk log line will show the real ratio. Licence: own code.

### Considered but not recommended
- **SAM 2 / SAM 3 video propagation to build tracks:** better tracks, but needs a large extra model in the loop, and on 10-29 and 11-07
  the advice was to wait. Simple IoU linking is enough when frames are only 0.5 s apart.
- **Carrying unasked questions (those past the cap of 20) to the next run:** they are lost today and their frames stay held back. With
  grouping, far fewer questions should fall past the cap; revisit if the walk log keeps showing "over the cap".
- **k-center / spacing rules to spread questions over a walk (CUTAL, 2026):** useful when many different questions compete; grouping
  removes most of the duplicates it guards against. Revisit if a walk regularly has more than 20 tracks.
- **New detectors / depth:** nothing new under Apache-2.0 in Nov 2026.

### For Alex to decide
- Nothing new today. Still open: fresh gold photos when the wear warning appears (11-13), RF-DETR / DEIMv2 (10-16), Depth Anything V3
  Small vs V2 Small (10-19), SAM 3 as an optional third labeller (11-07).

### Sources
- Ince, Koksal, Fazla, Alatan, Semi-Automatic Video Annotation for Object Detection (tracklet verification, ICIP 2021): https://arxiv.org/abs/2101.06977v3 , https://www.emergentmind.com/papers/2101.06977
- SPAM: A Video Label Engine for Efficient Tracking Annotations (track-centric labelling, 2024): https://arxiv.org/pdf/2404.11426.pdf , https://chatpaper.com/paper/15360
- CUTAL, Clip-level Uncertainty and Temporal-aware Active Learning for End-to-End Multi-Object Tracking (May 2026): https://arxiv.org/pdf/2605.09858 , https://www.themoonlight.io/review/clip-level-uncertainty-and-temporal-aware-active-learning-for-end-to-end-multi-object-tracking
- Exploring Diversity-based Active Learning for 3D Object Detection (redundant frames from uncertainty-only picks): https://arxiv.org/html/2205.07708v3
- Sampling Strategies for Efficient Training of Object Detectors (frame redundancy in video, 2025): https://arxiv.org/html/2505.18302v2
- Detector licences: https://cdn.jsdelivr.net/gh/roboflow/rf-detr@develop/README.md , https://learnopencv.com/yolov26-real-time-deployment/ , https://lightly.ai/blog/best-ultralytics-alternatives-in-2026

## 2026-11-15

**Summary.** Six pull requests are open. #48 (research 11-14) already contains #47 (task 27), #46, #45, #43 and #42, so I started
from #48. The last few entries were all about the gold-set gate. Today I looked at a different risk in the self-learning loop:
**self-labels follow what the model already does well.** A walk frame only becomes training data when the current detector and OWLv2
agree. Keys are small and OWLv2 often misses them, so most self-labels will be shoes and bottles. When the 30% cap applies, frames are
picked at random, so that skew carries straight into training, walk after walk. The self-training literature calls this the "Matthew
effect": strong classes get stronger and weak ones drift toward zero (Debiased Self-Training, NeurIPS 2022; IceBerg, WWW 2025;
a 2025 domain-adaptive detection study that saw rare-class pseudo-labels get worse over rounds). Sbeyti et al. (TMLR 2025) fix it in
detection with class-aware batch sampling ("Rare Class Focus"). On 10-25 I wrote "revisit class balancing only if Alex's own footage skews
one class". Self-labelled walks are exactly that case. I also looked at **label-free ways to notice the model getting worse in new
places** (BoS score, ICLR 2024; PCR, ICCV 2025). The cheapest version we can use is a number the loop already computes: how often the
detector and OWLv2 agree, per object. **Two roadmap changes:** a new task 29b and a refinement of task 29. Nothing new on detectors
(still no new Apache-2.0 release; RF-DETR Nano-Large, DEIMv2, D-FINE remain the open options) or depth. arxiv.org and most paper sites
were not reachable from this session, so paper details come from search summaries (provisional).

### Recommendations

**1. Rarest object first when the self-label cap applies (new task 29b; small effort, low risk).**
- What: `cap_self_share` keeps self-labelled frames at no more than 30% of training by picking frames at random. Random picking keeps
  the walk's mix, and that mix leans toward what the current model already finds well. Sbeyti et al. 2025 make sure every batch has
  rare-class images, and note that resampling whole images only partly helps, because each image keeps its own class mix. Our version
  works at the selection step: put each frame in the group of the rarest object it contains, shuffle each group with the seed, then
  take frames round-robin with the rarest group first until the cap is reached.
- Why here: the cap starts to apply after about 2-3 walks (30/70 × ~900 original photos ≈ 390 frames; a 2-minute walk gives up to ~240
  frames after removing duplicates). From then on, every retrain picks which self-labels to use. Keys are already the weakest object,
  and a "no object worse by 2 points" gate can only refuse a bad candidate. It cannot add key examples. This keeps all the scarce key
  self-labels and drops extra shoe frames instead.
- How: only `selflabel.cap_self_share` changes (plus one log line in the loop summary: "self-labelled boxes used: keys 40 of 40,
  water_bottle 150 of 300, shoes 150 of 620"). Under the limit, nothing changes. The 30% share, the agreement rules and the gate stay
  the same. Tests: 10 key + 100 shoe frames with room for 30 → all 10 key frames picked; same seed → same pick; under the limit →
  unchanged.
- Expected gain: protects key recall over many walks, but the size is unknown. The gold gate measures it, and the per-object counts
  make the skew visible. Risk: if some key self-labels are wrong, keeping all of them gives the errors more weight. The task-29 spot
  checks (audit, 11-12) report the share of wrong boxes per object, which is the guard. Licence: own code.

**2. Detector-OWLv2 agreement rate per object as an early warning (refines task 29; small effort, low risk).**
- What: label-free performance estimation for detectors (BoS, ICLR 2024: box stability under feature dropout tracks mAP, R² > 0.94 in
  their tests; PCR, ICCV 2025: consistency of candidate boxes) shows that disagreement in predictions goes with lower accuracy. We already
  run two independent labellers on every frame, so the share of boxes they agree on, per object, is a free signal of the same kind.
- Why here: the gold score of the *current* model only changes when a model is promoted, so on its own it cannot show that a new room
  or new lighting is hard. The agreement rate is measured on every new walk. Caveat from the drift literature (ICLR 2026 workshop):
  label-free drift signals often raise false alarms on harmless shifts. So this is a warning line only, with a high bar (3 walks in a
  row, 15+ points below the earlier median, at least 10 boxes per walk). The summary names the gold set and spot checks as the real test.
- How: count per object in `selflabel.label_walk` (agreed / detector-only / OWLv2-only, before the steadiness rule), save it in the walk
  stats, and let the drift report compute the rates and the warning. Tests with fake stats (see task 29).
- Gain: notices, without labels, that a place or object is getting harder before many walks have gone into training. Licence: own code.

### Considered but not recommended
- **BoS score itself (feature-dropout box stability, ICLR 2024; code on GitHub, licence not checked from here):** needs dropout put into
  the detector backbone and extra passes per frame. The two-labeller agreement rate gives a similar signal for free.
- **PCR AutoEval (ICCV 2025):** needs a "meta-dataset" of many shifted labelled sets to fit the mapping to mAP. Too heavy for us.
- **Rare Class Collage / copy-pasting key crops into walk frames (TMLR 2025; 2026 T-IV multi-round self-training with copy-paste):**
  the project already has copy-paste compositing (task 23 series). Adding self-labelled key crops would paste possibly wrong labels
  into many images. Wait for the audit numbers to show key self-labels are reliable.
- **Lower OWLv2/detector cut-offs for keys in self-labelling (class-adaptive thresholds, Li et al. 2021):** more key self-labels but more
  wrong ones, against Alex's "only confident labels where both agree" rule. Per-object cut-offs (23m) already exist for the detector.
- **New detectors / depth:** nothing new under Apache-2.0 in Nov 2026. YOLO26 is AGPL.

### For Alex to decide
- Nothing new today. Still open: fresh gold photos when the wear warning appears (11-13), RF-DETR / DEIMv2 (10-16), Depth Anything V3
  Small vs V2 Small (10-19), SAM 3 as an optional third labeller (11-07).

### Sources
- Sbeyti et al., Building Blocks for Robust and Effective Semi-Supervised Real-World Object Detection (TMLR 2025): https://arxiv.org/html/2503.18903 , https://mlanthology.org/tmlr/2025/sbeyti2025tmlr-building/
- Debiased Self-Training for Semi-Supervised Learning (NeurIPS 2022): https://arxiv.org/pdf/2202.07136v3.pdf
- IceBerg, debiased self-training and the Matthew effect (WWW 2025): https://www.arxiv.org/pdf/2502.06280
- Large Self-Supervised Models Bridge the Gap in Domain Adaptive Object Detection (rare-class pseudo-label decay, 2025): https://arxiv.org/pdf/2503.23220
- Improving Object Detection Through Self-Training With Accurate Labeling and Class Balancing (IEEE T-IV 2026): https://trid.trb.org/View/2685920
- Rethinking Pseudo Labels for Semi-Supervised Object Detection (class-adaptive thresholds): https://arxiv.org/pdf/2106.00168
- Bounding Box Stability against Feature Dropout (BoS, ICLR 2024): https://ar5iv.labs.arxiv.org/html/2403.13803 , code https://github.com/YangYangGirl/BoS
- Yoo et al., Automated Model Evaluation for Object Detection via Prediction Consistency and Reliability (ICCV 2025): https://openaccess.thecvf.com/content/ICCV2025/papers/Yoo_Automated_Model_Evaluation_for_Object_Detection_via_Prediction_Consistency_and_ICCV_2025_paper.pdf
- Drift detectors and false alarms on benign shifts (ICLR 2026 workshop poster): https://utw10244.utweb.utexas.edu/pubs/neves_iclr26_poster.pdf
- Detector licences overview (RF-DETR, DEIMv2, YOLO26): https://blog.roboflow.com/best-object-detection-models/ , https://playground.roboflow.com/models/ultralytics/yolo26

## 2026-11-14

**Summary.** Five pull requests are open. #47 (task 27, retrain + quality gate) already contains #42, #43, #45 and #46, so I started
from #47. The next code is task 28 (the learning-loop notebook), and the first time that notebook runs it must measure the **noise
floor**: how much the gold-set score moves just from changing the random seed. Task 27 measures it once, with 3 seeds, as max minus
min, and then uses that single number for every later walk. I checked how reliable that is. A quick simulation (my own, normal
seed noise) shows that with 3 seeds there is about a **1 in 6 chance the measured floor comes out under half its typical size**, and
then the gate would let "lucky seed" candidates through for as long as the floor is kept. With 5 seeds and a standard-deviation-based
floor this drops to about 1 in 15. The variance literature (Bouthillier et al., MLSys 2021; Roboflow100-VL 2025, which ran 10 seeds
per dataset because single-dataset spread is large) agrees that a handful of seeds is a minimum on small datasets. **One small
roadmap change** (refines task 28). Nothing new on detectors (no new Apache-2.0 release found for Nov 2026; RF-DETR Nano-Large is
still the open option) or depth models. arxiv.org, research.google.com and proceedings.mlsys.org were not reachable from this
session, so paper details come from search summaries (provisional).

### Recommendations

**1. A steadier noise floor: 5 seeds, standard deviation instead of max - min, saved seed by seed (refines task 28; small effort, low risk).**
- What: the gate in task 27 promotes a candidate only if its gold-set gain beats the noise floor (plus the bootstrap and per-object
  rules). The floor is measured once and kept. With only 3 seeds, max - min is a very jumpy estimate. Simulation with seed noise of
  size σ (400,000 draws):

  | rule | typical floor | chance floor < half its typical size | candidate with NO real gain passes the floor rule |
  |---|---|---|---|
  | 3 seeds, max - min (today) | 1.6σ | 16% | 15% |
  | 5 seeds, max - min | 2.3σ | 7% | 8% |
  | 5 seeds, 2.5 × std | 2.3σ | 7% | 8% |

  The last column ignores the gate's other rules (the gold bootstrap lower bound > 0 also has to pass), so real false promotions are
  rarer, but the bootstrap only covers "which gold photos", not "which seed", so the floor is the only guard against seed luck.
  Power is about the same: a true gain of 3σ passes the floor rule ~66% of the time with 5 seeds (vs ~79% with today's looser rule).
- Why std rather than max - min with 5 seeds: same numbers now, but max - min grows as seeds are added, while the standard deviation
  does not, so topping up seeds later (or after a disconnect) never makes the gate stricter by accident. 2.5 ≈ one-sided 95% for the
  difference of two single runs (1.645 × √2 = 2.33), rounded up a little because σ is itself estimated from 5 runs.
- How (task 28 notebook + `retrain.py`): `NOISE_SEEDS = (0, 1, 2, 3, 4)`; floor = `2.5 * np.std(gold_maps, ddof=1)`. Write each
  seed's gold mAP into `noise_floor.json` as soon as its training finishes (atomic write, as `_write` already does), with the recipe.
  A free Colab session has no guaranteed length (Google does not publish the limits; ~12 h max and idle cut-offs are commonly
  reported), and 5 trainings may not fit in one sitting, so the next run trains only the missing seeds. Until all 5 exist the gate
  does not promote and says "noise floor: N of 5 seeds measured". Each seed is scored on gold once and logged once (keeps the
  gold-use count from 11-13 honest). A floor already saved with 3 seeds is topped up with seeds 3 and 4 rather than re-measured.
- Tests (CPU, fake gold scores, no training): floor equals 2.5 × sd; after a simulated stop at seed 2 the next run trains only seeds
  3-4; with 4 of 5 seeds the gate does not promote and says why; an old 3-seed file is topped up.
- Gain: fewer "lucky seed" promotions over many walks, at the cost of 2 extra trainings, once. Licence: own code, numpy only.

### Considered but not recommended
- **Probability-of-outperforming test with many seeds per candidate (Bouthillier et al. 2021):** the gold standard for comparing two
  recipes, but it needs several trainings per candidate on every walk; too slow for a free Colab loop. The one-off seed spread is the
  affordable version.
- **Using training-log statistics to sharpen comparisons (arXiv 2608.02705, ICML 2026):** early-training logs used as covariates cut
  uncertainty in their vision study, but the authors warn that picking the "best" log statistic adds noise. Too fiddly for now.
- **Calling `drive.flush_and_unmount()` at the end of the loop notebook:** blogs recommend it so buffered Drive writes are saved, but
  in task 28 Alex's yes/no clicks are saved to Drive *after* the cells finish, so unmounting at the end would break them. No official
  source found on how Colab's Drive mount buffers writes; the atomic write already in `_write` is the safe part.
- **LLMDet / MM-Grounding-DINO as an alternative or third labeller:** one practitioner benchmark (Jan 2026) rates LLMDet above OWLv2 in
  zero-shot accuracy, but I could not confirm the licence of the weights from this session. Revisit only if review batches are too big
  (same trigger as the SAM 3 idea from 11-07).
- **New detectors:** none with Apache-2.0 weights found for Nov 2026. YOLOv10/v12/YOLO26 remain AGPL.

### For Alex to decide
- Nothing new today. Still open from earlier: fresh gold photos when the wear warning appears (11-13), RF-DETR / DEIMv2 (10-16),
  Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as an optional third labeller (11-07).

### Sources
- Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks (MLSys 2021): https://arxiv.org/abs/2103.03098 , PDF https://proceedings.mlsys.org/paper_files/paper/2021/file/0184b0cd3cfb185989f858a1d9f5c1eb-Paper.pdf
- Bouthillier thesis summary (data splits are the biggest variance source): https://umontreal.scholaris.ca/items/a2f53797-81b4-4fbd-8045-3cbc143549d2
- Colas et al., How Many Random Seeds? (power analysis for seed counts): https://arxiv.org/pdf/1806.08295
- Roboflow100-VL (10 runs per dataset; single-dataset variance is high): https://arxiv.org/pdf/2505.20612
- Can Training Logs Make Model Comparisons More Precise? (ICML 2026): https://arxiv.org/pdf/2608.02705 , https://icml.cc/virtual/2026/79983
- Colab limits are unpublished and variable (third-party summaries of the FAQ): https://gpuperhour.com/blog/free-cloud-gpus-and-credits , https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations
- Drive flush advice (blog): https://towardsai.com/p/education/use-google-colab-like-a-pro ; open Drive mount bug (Apr-Nov 2026): https://github.com/googlecolab/colabtools/issues/5944
- Zero-shot detector benchmark incl. LLMDet vs OWLv2 (Jan 2026): https://towardsai.net/p/machine-learning/benchmarking-zero-shot-object-detection-a-practical-comparison-of-sota-models
- RF-DETR licences: https://playground.roboflow.com/models/roboflow/rf-detr

## 2026-11-13

**Summary.** Three pull requests are open. #45 (research 11-12) already contains #43 (task 26) and #42 (research 11-11), so I started
from #45. The next code is task 27 (retrain + quality gate), so today I looked at a risk nobody had covered yet: **wearing out the gold
set**. Every walk, a new candidate model is checked against the same small, fixed gold set, and only the ones that look better are kept.
Each check leaks a little information about the gold photos into the choice of model. Over many walks, a model can end up "good at the
gold set" rather than good in general, and the gold score of a promoted model is a bit too optimistic (the "winner's curse"). The
research (Dwork et al. 2015 reusable holdout; Blum & Hardt 2015 "Ladder"; ease.ml/ci test-set budgets; Kaggle and ImageNet re-test
studies 2019) says two things. First, the gate already follows the safest simple pattern: promote only when the gain clears a margin
(the Ladder idea). Second, in practice the harm is small *if* the test set is used only for that yes/no decision and the candidates are
similar, which ours are. So the risk is manageable, but only if the code keeps to a few rules: one candidate per check, never choose
settings on gold, and count how often gold has been used. **One small roadmap change** (refines task 27). Nothing new on detectors or
depth models (no new Apache-2.0 detector found for Oct/Nov 2026; RF-DETR Nano-Large is still the open option on Alex's list).
arxiv.org and several blogs were not reachable from this session, so paper details are from search summaries (provisional).

### Recommendations

**1. Use the gold set only for the yes/no promotion, and count how often it is used (refines task 27; small effort, low risk).**
- What: "adaptive overfitting" means picking models by their score on a test set that is used again and again. Formal guarantees need a large
  test set: with a Hoeffding bound over all pass/fail histories (the approach of ease.ml/ci, MIT), keeping a ±5-point error at 95% confidence
  over 20 checks needs roughly `(20·ln2 + ln 20) / (2·0.05²)` ≈ 3,400 test items. That is my own rough calculation in the spirit of the paper.
  Our gold set will have tens to a few hundred photos, so a formal guarantee is out of reach. The practical evidence is reassuring under
  conditions we can enforce. The Kaggle meta-analysis (Roelofs et al., NeurIPS 2019; 100+ competitions) and the ImageNet/CIFAR re-tests found
  little real overfitting from test reuse, and Mania et al. 2019 show it is smaller still when the compared models are similar. The Ladder
  (Blum & Hardt 2015) shows that "accept only if the gain beats a margin" is what limits the leak, and task 27 already does that (lower bound
  > 0 plus noise floor). What breaks these protections is using the test score for anything more than that one decision: best-of-several
  seeds, choosing settings, re-running a candidate until it passes.
- How (task 27, in the gate code, e.g. a `gold_gate` / `promote` function):
  - **Exactly one candidate meets the gold set per loop run.** If a run tries a second candidate, refuse with a clear message. Seeds, `--init`,
    augmentation settings, score cut-offs (23m) and early stopping are chosen on the validation split only, never on gold. The one-off
    noise-floor measurement (3 seeds) is logged as gold uses, but its models are never promotion candidates.
  - **Gold-use log** in Drive `claudeknows_models/gold_log.json`: one row per gold check (date, candidate name, verdict, overall difference and
    range, `kind`: "gate" or "noise-floor"). The summary prints "gold set used N times since <created date>".
  - **Wear warning:** `GOLD_LOOK_BUDGET = 20` gate checks (constant in config). After that, the summary adds one line: "the gold set has been
    used for 20+ decisions; its scores are getting optimistic. Consider adding fresh checked photos (see RESEARCH.md 2026-11-13)". This is a
    warning only: the gate keeps working and the gold set is never changed by the loop.
  - **Honest wording for promotions:** report the gain as "at least +X" using the lower end of the paired range, with the middle value in
    brackets, so the winner's curse does not inflate the headline.
- Tests (CPU, fake results): a second candidate in one run is refused; every gate and noise-floor check adds one log row; the warning appears
  at 20 gate checks and not at 19; the promotion message uses the lower bound.
- Gain: keeps the gold set honest for many more walks, at almost no cost. It also gives a clear signal for when Alex should add fresh checked
  photos, instead of a silent drift toward over-optimistic scores. Licence: own code, no new library.

### Considered but not recommended
- **Differentially private "reusable holdout" / Thresholdout (Dwork et al. 2015):** adds noise to every gold score. With a gold set this small
  the noise would swamp real differences. The one-candidate rule plus the existing margin gets most of the benefit.
- **Splitting gold into a "gate" half and a "sealed" half checked rarely:** a clean check for wear, but it halves an already small set, and the
  gate already refuses to auto-promote with fewer than 5 gold scenes. Fresh additions (see "For Alex to decide") do the same job better.
- **ease.ml/ci formal sample-size budgets:** right idea, but needs thousands of gold items. Only the "count uses, warn when spent" part is kept.
- **Using walk frames where neither labeller sees anything as extra background photos:** the co-training detection work (arXiv 2008.05534)
  warns that self-labelled "empty" frames hide missed objects and should not be used as negatives. Keys are small and OWLv2 misses them, so
  today's rule (empty walk frames are not used; negatives come from Open Images and Alex's `empty/` folder, 23d) is the right one.
- **New detectors:** no new Apache-2.0 detector release found for Oct/Nov 2026. RF-DETR Nano to Large (Apache-2.0) is still the open option.

### For Alex to decide
- **Adding fresh gold photos later (only when the wear warning appears, so not yet):** your rule says the gold set is fixed and never changed
  by the loop. When the warning fires, the clean fix is for *you* to check a new batch of photos from recent walks (same review step as task
  25b) and freeze it as a second gold batch. The first batch stays exactly as it is, and both batches are scored separately, so it is easy to
  see whether the old batch has become too easy. If you are happy with that, say so and I will plan it as a task. Otherwise nothing to do.
- Still open from earlier: RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as an optional third labeller (11-07).

### Sources
- Dwork et al., The reusable holdout (Google Research blog, 2015): https://blog.research.google/2015/08/the-reusable-holdout-preserving.html
- Blum & Hardt, The Ladder: a reliable leaderboard for ML competitions (2015): https://www.arxiv.org/abs/1502.04585 , summary https://sotaverified.org/papers/the-ladder-a-reliable-leaderboard-for-machine
- Hardt, Climbing a shaky ladder (2017): https://ar5iv.labs.arxiv.org/html/1706.02733
- ease.ml/ci, Continuous integration of ML models (test-set reuse budgets, MIT): https://arxiv.org/pdf/1903.00278 , https://github.com/easeml/ci
- A Data Quality-Driven View of MLOps (test-set reuse, alarms): https://arxiv.org/pdf/2102.07750
- Roelofs et al., A Meta-Analysis of Overfitting in Machine Learning (NeurIPS 2019): https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning
- Mania et al., Model Similarity Mitigates Test Set Overuse (2019): https://arxiv.org/pdf/1905.12580
- Efficient Lifelong Model Evaluation (ever-growing test pools): https://arxiv.org/pdf/2402.19472
- Co-training for On-board Deep Object Detection (self-labelled negatives hide missed objects): https://arxiv.org/pdf/2008.05534
- Self-training and adversarial background regularization (false negatives in hard-negative mining): https://arxiv.org/pdf/1909.00597
- RF-DETR licences (Nano-Large Apache-2.0, XL/2XL PML): https://playground.roboflow.com/models/roboflow/rf-detr

## 2026-11-12

**Summary.** Two pull requests are open: #43 (task 26, auto-labelling) already contains #42 (yesterday's research), so I started from #43.
Earlier entries cover the detector, augmentation, depth and the retrain gate in depth, so today I looked at the two loop tasks nobody had
researched yet: task 28 (the "Run all" learning-loop notebook with yes/no buttons) and task 29 (the drift report). I found one practical trap
and one measurement gap. (1) In Jupyter/Colab, button clicks are handled only when no cell is running, so during "Run all" every later cell runs
before Alex can click anything: the notebook must not wait for clicks; answers should be saved as they are given and used on the next run. (2)
The drift report plans to track "how often self-labels were later corrected", but in our design nobody ever looks at the *accepted* labels
again, so that number would always look fine. A small random spot check (3 accepted boxes per walk mixed into the review batch) measures the
auto-label error rate directly. Both are small refinements of unchecked tasks. No new detector, depth model or torchvision change alters the
plan (torchvision 0.26 is a small release with no detection changes found; RF-DETR Nano-Large remains the Apache-2.0 alternative already on
Alex's list). Several pages were not reachable from this session, so some details are from search summaries (provisional).

### Recommendations

**1. Learning-loop notebook: never wait for clicks; review comes last and counts next time (refines task 28; small effort, low risk).**
- What: Jupyter processes widget events (button clicks) only while the kernel is idle. During "Run all" the cells below a button run straight
  away, before any click (Jupyter Discourse thread; the `jupyter-ui-poll` README says plain widgets "break Cells -> Run All"). Libraries that
  block a cell until a click exist (`jupyter-ui-poll`, MIT; `ipython_blocking`), but Colab support is not documented, and blocking would also
  stop phase 4 (training without Colab clicks).
- How (task 28): order the notebook import walk (24) -> auto-label (26) -> retrain + gate (27) using frames trainable *now* (including answers
  from earlier walks) -> show the review batch last. Each yes/no click calls `selflabel.apply_answers` straight away and the file is saved to
  Drive, so the answers count in the next run. The summary says "N questions waiting; answers will be used next time". Use plain `ipywidgets`
  (preinstalled in Colab): one photo with the box drawn, "Is this a <object>?", Yes / No buttons, next question on click.
- Do not show the score or which labeller saw the box: practitioner guides warn that reviewers tend to agree with labels shown as machine output,
  which would hide real mistakes.
- Test: with no answers the loop still runs to the end; answers saved after a run make those frames trainable in the next run.
- Gain: the notebook works with one "Run all" as Alex asked, and stays ready for phase 4. Licence: no new library.

**2. Spot-check a few accepted auto-labels per walk to measure their real error rate (refines task 29; small effort, low risk).**
- What: the review batch only asks about *uncertain* boxes. The boxes both labellers agreed on go straight into training and are never seen by
  a person, so "how often self-labels were later corrected" would stay near zero even if the labellers were making a steady mistake (for example
  both calling a thermos a water bottle). Labelling-quality guides recommend a small, *random*, scheduled audit of accepted items with a confidence
  range. Threshold-based auto-labelling work (Vishwakarma et al., NeurIPS 2023 workshop) likewise relies on human-checked samples to bound the
  error of machine labels.
- How: in `selflabel.label_walk` pick `AUDIT_PER_WALK = 3` agreed, steady boxes at random (seeded by walk name so reruns ask the same ones)
  and add them to the review batch as ordinary-looking questions with `"why": "audit"`. They count toward the cap of 20 and are mixed in
  rather than sorted by disagreement. They never hold a frame back; "no" removes that box from the labels. Log every audit answer in Drive
  `claudeknows_models/audit.json`. The drift report (29) shows, per object and overall: audits done, share wrong, and a 95% Wilson range
  (`(p + z²/2n ± z·sqrt(p(1-p)/n + z²/4n²)) / (1 + z²/n)`, z = 1.96, numpy only). Warn when the lower end is above 5%. Below 20 audits, say "too
  few checks yet". Report the "no" rate of normal review questions separately, because it describes the uncertain boxes, not the accepted ones.
- Tests: same walk name -> same audit picks, and only agreed boxes are picked; 0 wrong out of 20 -> range about 0-16%; a "no" on an audit
  question removes the box.
- Cost: 3 of Alex's ~20 questions per walk. After about 7 walks there is a first honest estimate of how clean the auto-labels are. That is
  the number that says whether the loop is teaching the model its own mistakes. Licence: none (own code).

### Considered but not recommended
- **`jupyter-ui-poll` / `ipython_blocking` to pause "Run all" until Alex answers:** MIT, small, but Colab support is not documented, and a paused
  notebook cannot run unattended (phase 4). Answers-count-next-run is simpler.
- **pigeonXT (ready-made notebook annotation widget):** fine for yes/no classification, but we need a box drawn on each photo and answers written
  straight to `selflabel`; about 30 lines of plain `ipywidgets` do that without a new dependency.
- **Auditing the rejected/dropped boxes too (to estimate missed objects):** useful in principle, but it costs more of Alex's questions. The gold
  set already measures recall. Revisit only if gold recall drops.
- **Periodic multi-round self-training with label-quality and class-balancing steps (IEEE T-IV 2026):** same ingredients as our tasks 26-27
  (agreement, cut-offs, replay); nothing new to add.
- **New detectors (YOLO26, Jan 2026):** AGPL-3.0, ruled out. No new Apache-2.0 detector released in Oct/Nov 2026 found.

### For Alex to decide
- Nothing new. Still open from earlier: RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as an optional third
  labeller (11-07).

### Sources
- Jupyter Discourse, "Wait for specific user input from widgets": https://discourse.jupyter.org/t/wait-for-specific-user-input-from-widgets/11436
- jupyter-ui-poll (MIT; README on Run All behaviour): https://github.com/kirill888/jupyter-ui-poll
- ipython_blocking: https://pypi.org/project/ipython-blocking/
- pigeonXT notebook annotation: https://github.com/bramiozo/pigeonXT
- ipywidgets in Colab (preinstalled, `on_click`): https://www.plus2net.com/python/ipywidgets.php
- Understanding Threshold-Based Auto-Labeling (Vishwakarma et al., NeurIPS 2023 workshop): https://mlanthology.org/neuripsw/2023/vishwakarma2023neuripsw-understanding
- Roboflow, human-in-the-loop (override/correction rate, reviewer deference): https://blog.roboflow.com/human-in-the-loop-ai/
- Kili, model evaluation workflow from build to monitor: https://kili-technology.com/blog/ai-model-evaluation-workflow-build-to-monitor
- Exploring Test-Time Adaptation for Object Detection in Continually Changing Environments (per-class thresholds, skip unneeded updates): https://arxiv.org/html/2406.16439v4
- Self-training with accurate labelling and class balancing (IEEE T-IV 2026): https://trid.trb.org/View/2685920
- torchvision 0.26 release: https://newreleases.io/project/pypi/torchvision/release/0.26.0
- YOLO26 (AGPL, Ultralytics): https://blog.roboflow.com/yolo26/

## 2026-11-11

**Summary.** No open pull requests, so I started from `main`. No real training run exists yet; the next code is task 26 (auto-labelling walk
frames), then 27 (retrain + quality gate). Earlier entries already cover labelling, so today I looked at the retraining step: should each new
model version **start again from the original pretrained (COCO) weights** or **carry on from the current model** ("warm start")? Task 27 does
not say, and the choice affects how honest the quality gate is. The evidence is mixed: a NeurIPS 2025 paper found warm starts generalise as well
as fresh starts under normal recipes with augmentation; NeurIPS 2024 work (DASH) found warm-started networks keep *memorised noise*, which is
exactly the risk when part of the data is self-labelled. For this project the deciding points are practical: a fresh start stops one version's
mistakes leaking into the next through its weights, it matches how the noise floor in task 27 is measured, and a full retrain on a few
hundred photos is cheap on a free Colab GPU. So I made **one small roadmap change**: task 27 now says to start every candidate fresh, with an
optional warm-start comparison. I also looked for new small Apache-licensed depth models, torchvision detection changes and continual-learning
papers for robots; nothing there changes the plan. arxiv.org, alphaxiv.org and neurips.cc were not reachable from this session, so the papers
were read from search summaries only (provisional).

### Recommendations

**1. Every retrain starts from the original pretrained weights, not from the current model (refines task 27; very small effort, low risk).**
- What: in the learning loop, build each candidate with `build_detector(pretrained=True)` (COCO weights, new 3-object head), exactly as the
  normal training recipe does (23a), and train it on all approved data (replay set + self-labels). Do **not** load the current promoted model's
  weights as the starting point. Store `init: "coco"` (or `"current"`) in each saved checkpoint and in the loop summary.
- Why here: (a) the current model is also one of the two labellers in task 26, so warm-starting would feed its errors back twice, through the
  labels and through the weights. DASH (NeurIPS 2024) traces most warm-start problems to memorised noise, and self-labels are the noisiest data
  we have. (b) Task 27's noise floor is measured as the spread of gold mAP over 3 seeds of the *current recipe*. That is a fresh-start
  recipe, so fresh-start candidates are a like-for-like comparison. (c) Every version can be re-made from data + settings alone, which
  makes rollback and debugging easier. (d) The counter-evidence (NeurIPS 2025: no generalisation loss from warm starts with standard
  augmentation) means warm start is not clearly *worse*, so it stays as an option to test, not a ban.
- Expected gain: mainly safety and clear comparisons. Probably 0 to a few mAP points, not measurable until real walks exist. Cost: a full
  training run per retrain (minutes to tens of minutes on a T4 at our data size, resumable thanks to 23n).
- How: `train_candidate(..., init="coco")` (CLI `--init coco|current`, default `coco`). `init="current"` loads the promoted model's
  state dict before training (same LR schedule, warm-up included). Optional one-off comparison once 3+ walks exist: both settings on the same
  data, judged with the paired gold-set difference from 23f/27; switch the default only if `current` is clearly better on the gold set.
- Test (CPU, `weights=None`): with `init="coco"` the candidate's starting weights equal a freshly built model with the same seed and differ
  from the current model's; with `init="current"` they equal the current model's; the checkpoint records `init`.
- Licence: no new code or weights (torchvision BSD-3, COCO weights as already used).

### Considered but not recommended
- **Shrink-and-perturb / DASH (partial weight reset before each retrain):** a middle road between fresh and warm starts. Tested mostly on CIFAR
  classifiers, not detectors. A fresh start from COCO is simpler and cheap at our size.
- **Replay-based continual learning for indoor drones (arXiv 2602.13440, Feb 2026; ER / MIR / forgetting-aware replay with 5-10% buffers):**
  built for adding *new classes* on a small memory budget with YOLOv11 (AGPL). We keep all old data and already replay >= 50% of it (task 27).
- **Depth Anything 3 small metric checkpoint:** one third-party page lists a "dav3-metric-small", but I found no official model card or licence
  for it. The official metric model is still Large only. Depth Anything V2 Small stays (Alex's choice).
- **Torchvision 0.25 / 0.26 detection changes:** found no detection-model changes; recent releases focus on keypoints and rotated boxes.
  Nothing to adopt.
- **Score-percentile pseudo-label thresholds against drift (LiDAR self-training, arXiv 2203.15882):** our per-object F1 cut-offs (23m) plus the
  two-labeller agreement rule already do this job.

### For Alex to decide
- Nothing new. Still open from earlier: RF-DETR / DEIMv2 (10-16), Depth Anything V3 Small vs V2 Small (10-19), SAM 3 as an optional third
  labeller (11-07).

### Sources
- Revisiting Warm-Start Training: No Generalization Loss under Standard Training Schemes (NeurIPS 2025): https://neurips.cc/virtual/2025/123884
- DASH: Warm-Starting Neural Network Training in Stationary Settings without Loss of Plasticity (NeurIPS 2024): https://proceedings.neurips.cc/paper_files/paper/2024/hash/4c5ce1fc8895076f49935951a630be5c-Abstract.html
- Ash & Adams, On Warm-Starting Neural Network Training (shrink-and-perturb): https://arxiv.org/abs/1910.08475
- When Does Re-initialization Work?: https://arxiv.org/pdf/2206.10011
- Slow and Steady Wins the Race (Hare & Tortoise, plasticity vs generalisation): https://arxiv.org/html/2406.02596v1
- Label-efficient road-side detection, alternating self-training with human-label fine-tuning: https://arxiv.org/pdf/2404.06256
- Learning on the Fly: replay-based continual perception for indoor drones: https://arxiv.org/abs/2602.13440
- Learning to Detect Mobile Objects from LiDAR Scans Without Labels (self-training drift): https://arxiv.org/pdf/2203.15882
- LightlyTrain depth estimation docs (Depth Anything checkpoints and licences): https://docs.lightly.ai/train/stable/depth_estimation.html
- torchvision on PyPI (release / compatibility table): https://pypi.org/project/torchvision

## 2026-11-07

**Summary.** Started from PR #39 (newest open branch; it includes #25 to #38, so merging it is enough). Searched for a newer small-data
detector, SAM 3 as a labeller, detector score calibration, depth scale recovery from known object sizes and fine-tuning recipes. Nothing
clearly beats the current plan, so **no roadmap change today**. The only new item is SAM 3 (Meta, Nov 2025): a text-prompted detector/segmenter that
could act as a third labeller in task 26, but it comes under a custom licence, so it is left for Alex to decide. arxiv.org was not reachable
from this session, so paper details are from search summaries only (provisional).

### Recommendations
- None today. The plan for tasks 26-28 already carries the useful ideas from 11-05 and 11-06; adding more before any real walk data exists would
  only add code to maintain.

### Considered but not recommended
- **SAM 3 as a third labeller / tie-breaker for OWLv2 vs detector disagreements:** it finds every instance of a text-named object. No head-to-head
  with OWLv2 as a labeller exists (a May 2026 pig-farming paper trained a small YOLO on SAM 3 labels: 79.4% mAP vs 91.7% for human labels, so
  its labels are good but not human grade). The licence is the custom "SAM License" (Nov 19 2025): not OSI open source; commercial use is not
  barred, but it has military/weapons and export-control restrictions, must be passed on with any redistribution, and ends if you sue Meta. Also
  heavier than OWLv2 on a free Colab. Not worth the licence review for a labeller we do not yet know is too weak.
- **RF-DETR (Nano to Large Apache-2.0; XL and 2XL under a Roboflow platform licence, so avoid those two):** still no controlled small-data test found. Nano gets 67.6 AP50 on COCO at 2.3 ms. Still Alex's model choice (open since 10-16).
- **Temperature scaling for detector scores:** designed for classifiers; the detector-calibration reviews say it transfers poorly (NMS, background boxes) and a small calibration set makes it unreliable. Our per-object cut-offs (23m) plus the gold set are enough.
- **Backbone learning-rate multipliers / unfreezing more layers:** no authoritative source for MobileNetV3 Faster R-CNN; the one thesis found says unfreezing helps less on small data. Revisit only if 23a shows underfitting.
- **Object-size-based scale recovery for depth (2026 thesis, UVic):** same idea as the size-prior estimate already in task 21; the thesis lists the same weaknesses (size priors vary, occlusion). Nothing to add.

### For Alex to decide
- **SAM 3 as an optional third labeller (low priority, only if the loop's review batches turn out too big):** commercial use appears allowed but under a custom licence with field-of-use limits and a "you must pass the licence on" rule. If you want it, say so and I will plan it as an optional step after task 26 works. Otherwise nothing to do.
- Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- SAM 3 paper: https://arxiv.org/pdf/2511.16719
- SAM License text (facebookresearch/sam3): https://github.com/facebookresearch/sam3/blob/main/LICENSE
- SAM 3 fine-tuning guide (Roboflow): https://blog.roboflow.com/fine-tune-sam3/
- SAM3-assisted training of lightweight YOLO (pig farming): https://www.alphaxiv.org/abs/2605.25860
- OWLv2 labels + per-object co-teaching: https://arxiv.org/pdf/2511.09955
- RF-DETR docs and licence split: https://rfdetr.roboflow.com/latest/
- RF-DETR vs alternatives (May 2026): https://roboflow.com/blog/rf-detr-vs-alternatives
- Review of uncertainty calibration in pretrained detectors: https://arxiv.org/pdf/2210.02935
- Torchvision Faster R-CNN MobileNetV3 docs: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html
- Faster R-CNN dataset size and fine-tuning (Tartu thesis): https://dspace.ut.ee/items/0ee00175-ba34-4ae5-8944-b4cee9c8b680/full
- Any2Full (spatially varying depth scale): https://arxiv.org/pdf/2603.05711

## 2026-11-06

**Summary.** Started from PR #37 (newest open research branch; it includes #25 to #36, so merging it is enough). Tasks 25-29 (the robot
learning loop) are the next code to be written, so I searched for ways to make the loop's labels safer and its retraining decisions less
wasteful. Two small, library-free additions are worth writing into the plan: (1) when choosing which frames to show Alex in the review batch, rank
by how much the current detector disagrees with the proposed label, so his 20 questions go where mistakes are likeliest; (2) skip a retrain
when the walk added too little new, agreed data. Depth Anything 3 has a metric checkpoint, but only a Large one, and no Small metric model, so
our Depth Anything V2 Small choice is unchanged. arxiv.org was not reachable from this session, so the papers below were read from search
summaries only (provisional).

### Recommendations

**1. Rank the review batch by "loss disagreement" (refines task 26; small effort, low risk).**
- What: Schubert et al. (WACV 2024) found wrong or missing labels in detection datasets by summing the detector's classification and box
  losses against the given labels and sorting images by it; this beat score-based and entropy baselines (precision up to 71.5% on common
  benchmarks, per the search summary). ObjectLab (2024) does a similar per-image label-quality score. Both need an already-trained detector,
  which we have in the loop (the current model).
- How: in task 26, after the agreement test, for every candidate frame run the current detector in eval mode with the proposed boxes as targets
  (torchvision detectors return the loss dict only in train mode, so compute it with `model.train()` under `torch.no_grad()` and BatchNorm kept
  frozen, which our detector already does for small batches) and store `loss_classifier + loss_box_reg`. Use it only for ordering: when more
  than 20 frames need review, show the highest-loss ones first; frames in the review batch carry the number so the summary can say "ordered by
  how much the model disagrees". Do not auto-delete anything on this number.
- Acceptance: test with a tiny `weights=None` model: a frame whose box is moved far off the object scores a higher loss than the same
  frame with the right box; the review list is sorted by it and capped at 20.
- Expected gain: Alex's few answers catch more real mistakes. Effort ~30 lines. Risk: a barely trained model gives noisy losses; sorting is the
  only use, so the worst case is the same as random order. Licence: none (own code).

**2. Skip retraining when the walk added too little (refines task 28; tiny effort, no risk).**
- What: continual-adaptation work (AMROD 2024; selective-adaptation work 2023) stresses not updating the model on every batch, because each
  update on weak pseudo-labels can accumulate errors. Our loop retrains from scratch each time and could burn Colab time for nothing.
- How: in task 28, before training count new training-approved boxes per object from this walk (after rules in 26). If fewer than 30 new boxes
  in total, or fewer than 10 for any object the walk was meant to cover (config constants), do not retrain: write "not enough new data (N boxes);
  kept current model" in the summary. Those frames stay in the pool for the next walk.
- Acceptance: test with fake counts: 29 boxes -> no retrain and the message says why; 30 -> retrain.
- Expected gain: saves quota and avoids lucky-noise promotions. Licence: none.

### Considered but not recommended
- **Depth Anything 3 (ByteDance):** metric checkpoint exists but is Large only (Apache 2.0 per a model card, capped at 20 m indoor, needs focal length); Small is relative only. Large is 3-4x the size and gains nothing we can verify; stays with V2 Small. Licences differ per checkpoint, so check each model card first. Open since 10-19.
- **Adaptive per-batch confidence thresholds (AMROD, mean-teacher):** needs an online teacher-student loop; our offline gate (27) is simpler and easier to explain.
- **Drift estimation of live mAP on a sliding window (2020 robot paper):** needs labels we do not have live; the gold set in 25 and the drift report in 29 cover it.
- **REC-D crowd-sourced label correction:** designed for large benchmarks; the paper itself says the best methods still miss up to 66% of errors.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 vs V2 Small (10-19).
- Heads-up: arxiv.org is not in the session's allowed websites, so paper details are from search summaries.

### Sources
- Identifying Label Errors in Object Detection Datasets by Loss Inspection: https://mlanthology.org/wacv/2024/schubert2024wacv-identifying
- From Label Error Detection to Correction (REC-D): https://arxiv.org/abs/2508.06556
- Exploring Test-Time Adaptation for Object Detection in Continually Changing Environments (AMROD): https://arxiv.org/html/2406.16439v5
- Look Around and Learn: https://arxiv.org/pdf/2302.03566
- Depth Anything 3 metric large model card: https://huggingface.co/APaul1/DA3METRIC-LARGE
- Depth estimation model comparison (licences): https://www.ultralytics.com/blog/best-depth-estimation-models

## 2026-11-05

**Summary.** Started from PR #36 (newest open branch; it includes #25 to #35, so merging it is enough). Tasks up to 24 are now built, so I looked
ahead at the "robot retrains itself" phase (tasks 25-29), which is where the next code goes. Searched for self-training safeguards, how to
compare two models fairly on a small test set, and any new detector or depth model. No new detector or depth model changes our choices (RF-DETR is
still the clear Apache-2.0 option; DEIMv2's licence could not be confirmed here; Depth Anything V2 metric indoor models are still only accurate to
roughly +/-0.3-0.7 m in a 2025 robotics study). Two safeguards for the learning loop are worth writing into the plan now, before task 26/27 are coded.

### Recommendations

**1. Make the promotion gate (task 27) statistically honest (small effort, low risk).**
- What: `compare_runs` (from 23f) already does a paired bootstrap on overall mAP, resampling whole videos/scenes. The gate also needs it per object
  (the rule is "no object worse by more than ~2 points"), and with a small gold set a +1 point change is usually noise. A 2025 preprint on paired
  bootstrap protocols reports that single runs often call 0.6-2 point gains "significant" that a paired multi-seed test does not (single preprint:
  provisional); a 2025 position paper warns that normal-theory intervals undercover at small sample sizes, so resampling is the safer choice.
- How: extend `compare_runs` to also return the paired difference and 95% range per object (same resamples for every object and both models); use
  `n=5000` for the gate. Gate rule in task 27: promote only if (a) the overall difference's lower bound is > 0, (b) each object's difference has a
  lower bound > -0.02, and (c) the overall gain is bigger than a "noise floor". The noise floor = the spread (max - min of overall gold mAP) between
  the current recipe trained with 3 seeds, measured once at the start of phase 2 and saved next to the models in Drive; re-measure only if the
  recipe changes. If the gold set has fewer than 5 distinct scenes (23h), never promote automatically: print "not enough evidence" and keep the model.
- Acceptance: tests with fake results: identical models -> "no clear difference", not promoted; a model clearly better overall but clearly worse on
  one object -> not promoted; noise-floor test (gain smaller than floor -> not promoted).
- Expected gain: avoids promoting a model that just got lucky and then drifting downhill. Effort: ~50 lines. Risk: gate may be too strict early; that
  only costs a delayed upgrade and the message says why. Licence: none.

**2. Never train on half-labelled walk frames (task 26; tiny effort, low risk).**
- What: detectors treat every unlabelled region as background. If a walk frame has a confident detector box that OWLv2 does not confirm (or the other
  way round) and we train on the frame with only the agreed boxes, we teach the model that a real object is background. Class-incremental detection
  papers (MD-DETR and others) describe exactly this failure and fix it by keeping confident old-model predictions as labels (their best cut-off was
  0.65, on their data).
- How: in task 26, a frame is used for training only if EVERY confident box (either labeller, score >= the per-object cut-off from 23m) was
  resolved: agreed, or confirmed/rejected by Alex in the review batch. Frames with an unresolved confident box are held back (not trained on) and are
  counted in the summary. Also keep a fixed replay share in task 27 training: each epoch mixes in the original human/Open Images training set (at
  least 50% of samples) so the model cannot forget the starting objects; self-labelled share stays <= 30% (this is the cap already in task 26).
- Acceptance: test: a frame with one agreed box and one detector-only confident box is excluded; after the review answer "yes" it is included with
  both boxes; a frame with only low-score disagreements is kept.
- Expected gain: fewer silent label errors, the biggest known risk of self-training. Licence: none.

### Considered but not recommended
- **RF-DETR / DEIMv2 swap:** no controlled small-data test found; RF-DETR nano trails its bigger sizes on tiny objects. Still Alex's model choice (open since 10-16).
- **Prior Depth Anything (2505.10565) / lookup-table metric calibration:** needs sparse true-distance points per scene; our `distance/` photos stay test-only and 23l already fits a leave-one-out scale.
- **Per-class dynamic pseudo-label counts (Predicting Class Distribution Shift, 2023):** more machinery than three classes need.
- **Bayesian paired comparison:** sound, but bootstrap is already in the code and easier to explain to Alex.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).
- Heads-up: arxiv.org was not reachable from today's session, so the paired-bootstrap preprint was read from search summaries only.

### Sources
- When +1% Is Not Enough: A Paired Bootstrap Protocol for Evaluating Small Improvements: https://arxiv.org/pdf/2511.19794
- Don't Use the CLT in Evals With Fewer Than a Few Hundred Datapoints: https://arxiv.org/pdf/2503.01747
- Look Around and Learn (ECCV 2024): https://arxiv.org/html/2302.03566v4
- Move to See Better: Self-Improving Embodied Object Detection: https://cs.paperswithcode.com/paper/move-to-see-better-towards-self-supervised
- Predicting Class Distribution Shift for Reliable Domain Adaptive Detection: https://arxiv.org/pdf/2302.06039
- Pseudo-rehearsal (mix old-model outputs into fine-tuning): https://explosion.ai/blog/pseudo-rehearsal-catastrophic-forgetting
- Dual-path incremental object detection (stability vs plasticity): https://arxiv.org/html/2504.10214v1
- Towards Open World Object Detection (exemplar replay): https://arxiv.org/pdf/2103.02603
- Depth Anything V2 metric indoor small: https://huggingface.co/kerasformers/depth_anything_v2_metric_indoor_small
- RF-DETR small-object fine-tunes (community model cards): https://huggingface.co/dronefreak/visdrone-rfdetr-nano

## 2026-10-29

**Summary.** Started from PR #32 (newest open branch; it includes #25 to #31, so merging it is enough). Searched for video-box propagation
(SAM 2), small-data Faster R-CNN fine-tuning results and free-Colab limits. No new detector, labeller or depth change is worth making.
Reading the training code against Colab's limits turned up two practical gaps instead. (1) Training cannot pick up where it stopped: if the free
Colab session drops (idle timeout, 12-hour cap, quota), the whole run is lost, and the roadmap now plans many 15-epoch ablation runs
(EMA, zoom windows, rotation, composites). (2) The detector's data loader runs in one process (no `num_workers`), so the GPU waits while the
CPU decodes JPEGs and applies rotations, pastes and zooms. Both are plumbing, not new science, and cost few lines.

### Recommendations

**1. Resumable training (new task 23n; small effort, low risk).**
- What: save the full training state to a file after every epoch and, if that file exists, continue from it. Free Colab gives a T4, roughly a
  12-hour hard cap and an idle timeout (third-party figures; Google does not guarantee free GPUs), so a dropped session is normal, and every
  ablation planned in 23e / 23j / 23k / 23b is a fresh 15-epoch run.
- How: `train_detector(..., resume_path=None)` (flag `--resume PATH`, default none = today's behaviour). After each epoch `torch.save` (to a temp file, then
  `os.replace`, so a cut-off write cannot corrupt it) a dict with: model state, optimiser, scheduler, GradScaler, EMA state (if on), `epoch`, `step`,
  `history`, `val_history`, `best`, `best_epoch`, `best_state`, the Python `random.Random` state used for negatives, and the settings that must match
  (epochs, batch size, lr, zoom/rot/composite/ema values). If the file exists and the settings match, load all of it and start the loop at `epoch+1`; if
  they differ, say so and start fresh. Delete or ignore the file when training ends normally. The notebook passes `--resume
  /content/drive/MyDrive/claudeknows_models/resume_<run-name>.pt` when Drive is on, so "Run all" after a disconnect simply continues.
- Acceptance: CPU test with `weights=None`: train 4 epochs in one go versus 2 epochs, stop, resume for 2 more; the final weights match to 1e-5
  (use `max_batches`, fixed seed, workers 0); a resume file with different settings is ignored with a message; no `resume_path` changes nothing. The data
  shuffle after resume may differ from an unbroken run in the epoch it restarts; say so in the docstring rather than chase exact equality.
- Expected gain: no change to accuracy; saves up to a whole run of Colab quota after each disconnect. Effort: about 40 lines. Risk: low; resume files
  are large (model + optimiser + best copy, a few hundred MB), so keep one per run and overwrite it. Licence: none (PyTorch BSD-3).

**2. Load photos in parallel (new task 23o; tiny effort, low risk).**
- What: `train_detector`'s `epoch_loader` builds `DataLoader(ds, batch_size, shuffle=True, collate_fn=collate)` with the default `num_workers=0`, so JPEG
  decoding, affine rotation, composite pasting and zoom windows all happen in the training process between GPU steps. Colab VMs usually have 2
  CPU cores (this sandbox shows 4), so 2 worker processes is the standard fix. The classifier loaders in `data.py` and `evaluate.py` already use 2.
- How: add `num_workers=2` (flag `--workers`, default 2; 0 for tests) to `train_detector`, `predict_samples` / `mean_ap` loaders if they use a loader, plus
  `pin_memory=True` when CUDA and `persistent_workers=False` (the loader is rebuilt every epoch because negatives are re-sampled, so persistent workers
  would not help). Seed each worker: pass a `worker_init_fn` (and `generator`) that derives from `seed + worker_id`, because `CompositePaste` and the
  random zoom/rotation use their own RNGs and workers would otherwise repeat the same "random" draws every epoch. If the transform holds one `random.Random`,
  copy-on-fork gives every worker the same stream: reseed it in `worker_init_fn`.
- Acceptance: CPU test with `weights=None` and `num_workers=2`: two workers do not return identical augmentation draws for identical inputs; the loop still
  finishes; `--workers 0` reproduces today's results with the same seed. Time one epoch with 0 vs 2 workers on Colab and print it in the notebook so the gain is visible.
- Expected gain: shorter epochs, most of all with composite and zoom turned on; no change to accuracy. Effort: about 10 lines. Risk: the RNG-per-worker
  point above is the one thing that can quietly make augmentation less random. Licence: none.

### Considered but not recommended
- **SAM 2 box propagation to label video frames (Apache-2.0 code, tools such as SAM2YOLO and Roboflow's video tracker):** a real way to label one frame and
  follow the object through the clip, but it needs a hand-drawn seed box per clip and a large model next to the detector; OWLv2 plus the consistency rule
  in task 26 already covers this more cheaply. Found no 2026 study of its quality on small objects. Revisit if OWLv2 boxes on Alex's footage look poor on the contact sheets.
- **More backbone-unfreezing / resolution experiments for torchvision MobileNetV3 Faster R-CNN:** the search returned only API docs and no results for
  this size; nothing to act on.
- **Mixed precision / batch-size tweaks:** already done in 23a; a T4 gains nothing from bf16.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- SAM 2 for video annotation (tool overview): https://www.labellerr.com/blog/sam-2-video-annotation/
- SAM2YOLO, labels from video with SAM 2: https://app.readytensor.ai/publications/a-software-tool-to-generate-labeled-image-data-from-input-videos-using-sam2-HtrHlVmlQ7La
- Free Colab limits (third-party summary, unverified against Google): https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations
- torchvision Faster R-CNN MobileNetV3 docs: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html
- PyTorch data loading (`num_workers`, `worker_init_fn`): https://pytorch.org/docs/stable/data.html (could not be fetched from the sandbox today; standard documented behaviour)

## 2026-10-27

**Summary.** Started from PR #30 (newest open branch; it includes #25 to #29, so merging it is enough). Searched for noisy auto-box handling,
threshold choice for detectors, and phone-camera depth calibration. No new detector, depth or labeller change is worth making. One small
gap turned up in the code itself: every object shares one cut-off, both when OWLv2 draws the training boxes (0.3, and 0.4 for the "fill in"
step) and when the trained detector decides what to show (0.5). A 2026 study of open-vocabulary detectors found the best cut-off differed a
lot between models (0.10 to 0.41), because these scores are not comparable between objects. Keys are the hardest, least-seen object, so they
probably score lower than bottles and get dropped by a cut-off tuned for bottles.

### Recommendations

**1. Per-object score cut-offs (new task 23m; small effort, low risk).**
- What: pick one cut-off per object (water_bottle, keys, shoes) instead of a shared number, in two places. (a) OWLv2 auto-boxing / fill-in:
  keys get a lower cut-off than the others if the contact sheet shows keys boxes are being lost. (b) The trained detector: the score above
  which a box is shown, chosen from the validation photos by sweeping 0.05 ... 0.95 and taking the value with the best F1 (balance of missed
  vs. false boxes) for each object. Roboflow's guidance says the same: choose the operating point from the precision-recall curve per class and
  confirm on a held-out set; mAP alone does not tell you the cut-off.
- How: `autobox.py`: `THRESHOLD` and `FILL_THRESHOLD` become dicts keyed by prompt label (default value = today's number for every object, so
  behaviour is unchanged until changed); CLI `--threshold` still sets all. `detector.py`: `best_thresholds(model, val_samples)` returns
  `{class: score}` by F1 sweep (greedy IoU 0.5 matching, same as `mean_ap`); skip an object with fewer than 20 validation boxes (keep 0.5);
  save the dict in the checkpoint as `thresholds`; `detect`/`detect_tta` use `min_score=None` meaning "use the saved per-object cut-off, else 0.5".
  The report prints precision, recall and chosen cut-off per object, with the 23f range.
- Acceptance: CPU test with a fake model: an object whose true boxes score about 0.3 gets a cut-off near 0.3 and one whose false boxes score 0.6
  gets above 0.6; old checkpoints without `thresholds` still load and behave as before; fewer than 20 val boxes keeps 0.5. The cut-offs are fitted on
  validation photos only; test and the Phase 2 gold set (task 25) are never used to pick them.
- Expected gain: modest and mostly for keys (more of them found, shown, or labelled); no change to mAP, which ignores the cut-off. Effort: about 50 lines.
  Risk: with few validation boxes the choice is noisy, hence the 20-box minimum and the 0.5 fallback. Licence: none (own code).

### Considered but not recommended
- **Per-object co-teaching for VLM pseudo-labels (arXiv 2511.09955, Nov 2025):** two detectors train together and each drops boxes its partner finds high-loss; +15 mAP over plain pseudo-labels on KITTI. It is built on YOLO (AGPL) and needs two models with per-box losses, which torchvision's Faster R-CNN does not expose. Too much work for our few hundred auto-boxes; the agreement and consistency rules in tasks 23c / 26 are the cheap version.
- **Box-tightness / localisation-quality filtering of OWLv2 boxes:** found no 2025-26 paper specific to it; OWLv2's own authors argue for weak filtering. Revisit if the contact sheets show loose boxes.
- **Noisy tiny-object methods (DN-TOD arXiv 2401.08056, Point Teacher arXiv 2412.05837):** aimed at aerial images, with code not released or not confirmed.
- **Phone-specific depth fine-tuning:** found no 2026 source; the leave-one-out scale fix and the blend in 23l already cover calibration. Apple's Core ML build of Depth Anything V2 Small matters only for on-phone use later (phase 3).

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- Open-vocabulary detectors have uncalibrated scores, best cut-off differs by model (Apr 2026): https://arxiv.org/pdf/2604.09920
- How to set a confidence threshold for object detection (Roboflow): https://blog.roboflow.com/how-to-set-a-confidence-threshold-for-object-detection/
- Per-object co-teaching with VLM pseudo-labels: https://arxiv.org/abs/2511.09955
- Scaling open-vocabulary detection (OWLv2, weak filtering of pseudo-labels): https://arxiv.org/abs/2306.09683
- DN-TOD, tiny objects under label noise: https://www.arxiv.org/abs/2401.08056
- Point Teacher: https://arxiv.org/abs/2412.05837
- Depth Anything V2 repo (metric Small models): https://github.com/DepthAnything/Depth-Anything-V2

## 2026-10-25

**Summary.** Started from PR #28 (newest open branch; it includes #25, #26 and #27). Searched for class-imbalance fixes in detection,
fine-tuning schedules for tiny datasets and metric-depth calibration. Nothing changes the detector or depth model choices.
One idea is worth adding for the "how far away" part: right now the number shown in metres is the plain average of two guesses (the depth
model and the object-size guess). Recent robot-navigation papers show that metric depth models can be off by metres in a new room unless
their scale is corrected, so the way the two guesses are combined should be chosen from Alex's tape-measured photos rather than fixed in advance.

### Recommendations

**1. Choose how the two distance guesses are combined from the tape-measured photos (new task 23l, builds on done task 21; small effort, low risk).**
- What: a 2026 robot study (arXiv 2603.19602) found a scale-corrected Depth Anything V2 Small gave 0.69 m mean error while the
  off-the-shelf indoor metric Small model gave 4.19 m, blamed on camera and room differences. An evaluation across six indoor sets
  (CSIR, 2025) found errors grow with distance (89% of errors within 0.5 m up to 2 m, 71% at 6 m). So the metric model's scale is
  the weak point and a phone camera is not what it was trained on. The size-prior guess has the opposite weakness (needs EXIF,
  and real object sizes vary). Averaging two numbers with different error habits is a reasonable default but not necessarily the best one.
- How: in `distance.py` `check_distances`, besides `depth`, `size`, `shown`, also score (a) the geometric mean `sqrt(depth*size)`
  (errors in distance are multiplicative, so averaging in log space treats "too near" and "too far" fairly) and (b) a weighted
  log-space blend `exp(w*log(size) + (1-w)*log(depth))` with `w` fitted leave-one-out on the `distance/` photos (grid 0, 0.1 ... 1).
  Print median % error for each (with the existing leave-one-out scale fix) and make the winner the number `estimate_distances`
  shows by default (a module constant `BLEND_W`, default 0.5 = geometric mean until real data exist). Also: when one photo has two or more
  detections with a size prior (bottle/shoe, not keys), fit ONE scale for the photo, `median(size_m / depth_m)`, apply it to the
  depth-model metres of all objects in that photo (so keys get a calibrated number too) and flag `calibrated_by_photo=True`.
- Acceptance: test with fake maps: geometric mean of 1 m and 4 m is 2 m; the blend weight picks 1.0 when the depth guess is wildly wrong and 0.0
  when the size guess is; the per-photo scale makes a keys box in a photo with a bottle land at the right distance when the metric map is
  uniformly 2x too large. Report keeps saying near/far order is reliable and metres approximate.
- Expected gain: modest for metres (guess: a few points of % error), none for near/far order. Effort: about 40 lines. Risk: low; with few
  `distance/` photos the fitted `w` is noisy, hence the default of 0.5 until there are 10+ photos. Licence: none (own code).

### Considered but not recommended
- **Repeat-factor sampling / E-IRFS for class imbalance (arXiv 2403.07113, 2503.21893):** the downloader already caps every object at ~300 photos, so classes are balanced; revisit only if Alex's own footage skews one class.
- **Learned per-image depth calibration heads (arXiv 2601.01457):** trains new heads and needs captions; too much for the gain when a size prior is available.
- **Progressive fine-tuning with plateau-aware LR (CVPR 2026, arXiv 2603.28182):** aimed at 1-10 shot cross-domain detection; the current warm-up + cosine + early stopping recipe (23a) is adequate at hundreds of boxes. I could not read its supplement.
- **YOLO26-Depth:** Ultralytics, AGPL code.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- Robot navigation with scale-corrected Depth Anything V2 (0.69 m vs 4.19 m): https://arxiv.org/pdf/2603.19602
- Indoor metric depth error versus distance (2025 evaluation): https://researchspace.csir.co.za/signposting/describedby/28469156-78e2-4323-85c8-ed7e689b9378
- Language as Prior, Vision as Calibration (per-image affine in inverse depth): https://arxiv.org/html/2601.01457v1
- Class imbalance in object detection study: https://arxiv.org/pdf/2403.07113
- Cross-domain few-shot detection, fine-tuning matters (CVPR 2026): https://arxiv.org/abs/2603.28182
- Depth Anything V2 metric indoor small: https://huggingface.co/kerasformers/depth_anything_v2_metric_indoor_small

## 2026-10-24

**Summary.** Started from PR #27 (newest open branch; it includes #25 and #26). Searched for new detector families and licences, open-vocabulary
labellers, small metric-depth models, frame-sampling practice and training-stability tricks. Nothing changes the detector, depth or
auto-labelling choices. One small, cheap training idea is worth a trial: keep a smoothed ("moving average") copy of the detector's
weights while training. It costs a few lines, uses only PyTorch, and may help most when the tiny validation set makes the
per-epoch score jumpy. The evidence for it is indirect (no clean small-data study found), so it is an ablation, not a promise.

### Recommendations

**1. Weight moving average (EMA) as a training option (new task 23k; tiny effort, low risk).**
- What: keep a second copy of the weights that is updated after every optimiser step as `ema = d*ema + (1-d)*weights`.
  The smoothed copy is usually a little better and much steadier than the raw weights, which matters when training uses only
  hundreds of photos and a few dozen validation photos (best-epoch choice is noisy). Semi-supervised and few-annotation
  detection papers (2023-2025) use an EMA with a cosine-scheduled keep rate and report about +0.7 point from the schedule; popular
  YOLO/RT-DETR/D-FINE trainers switch EMA on by default. No study I found isolates its gain for plain fine-tuning on a
  small set, so keep it only if validation shows it helps.
- How: in `train_detector` (detector.py) add `ema_decay=0.0` (flag `--ema-decay`, 0 = off). Use
  `torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)` and call
  `ema.update_parameters(model)` after `sched.step()`. Try 0.999 (about 1000 steps memory; with ~15 epochs of a few hundred
  steps lower it to 0.99-0.995 if the run is short). Score validation mAP on `ema.module` instead of `model`, and keep
  best-epoch weights from the EMA copy. Save the EMA weights in the checkpoint. torchvision detection models use frozen
  BatchNorm, so there are no running statistics to worry about. Skip the first warm-up iterations
  (copy weights until iteration `warmup`, then start averaging).
- Acceptance: CPU test with `weights=None`: after a few steps with decay 0.9 the EMA weights differ from the raw weights and
  lie between the start and current values; decay 0 leaves behaviour unchanged (existing tests untouched). Ablation
  `--ema-decay` 0 / 0.995 on the validation set with the 23f range; keep it on only if overall mAP does not drop and the
  best-epoch curve is steadier.
- Expected gain: small (guess 0-2 mAP, mostly steadier results). Effort: about 15 lines. Risk: too slow a decay under-trains a
  short run, hence the ablation. Licence: PyTorch (BSD-3), no new library.

### Considered but not recommended
- **SAM 3 for auto-boxing instead of OWLv2:** Meta's custom "SAM License" is not Apache-2.0 (limits on redistribution, export-control and military uses, can be changed by Meta); commercial suitability unclear and the model is much larger. Stay with OWLv2 (Apache-2.0).
- **DEIMv2 / D-FINE:** the Atto-to-Nano sizes use HGNetv2 backbones, but the S-to-X sizes use DINOv3 backbones under the separate DINOv3 licence, and community repackages (e.g. OV-DEIM) can be CC BY-NC. Not worth the swap before the first real results; still on "For Alex to decide".
- **Frame difference / uniform frame sampling for training (arXiv 2505.18302, 2025):** supports dropping near-identical video frames, but I could only read the abstract (the sandbox cannot fetch arXiv). Task 24 already plans perceptual-hash de-duplication for walks; revisit for the 2 fps training frames only if the own-footage score looks inflated after 23h.
- **Depth Pro / UniDepthV2 / Depth Anything 3 metric Large:** licences or sizes still unconfirmed or too large (same conclusion as 10-16 to 10-21).
- **More unfreezing / bigger augmentation recipes:** covered 10-20; the far-object work (23g tiles, 23j zoom windows) is the right next experiment.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- Few-annotation detection study (EMA with cosine keep-rate schedule): https://arxiv.org/pdf/2310.19936
- Training-based model refinement for semi-supervised detection: https://arxiv.org/pdf/2307.13755
- Bag of tricks for real-time detection (EMA at several decays): https://arxiv.org/pdf/2508.19804
- Two-stage training paradigm for small datasets: https://arxiv.org/pdf/2309.05652
- Sampling strategies for efficient detector training (abstract only): https://arxiv.org/pdf/2505.18302
- SAM 3 licence: https://huggingface.co/facebook/sam3/blob/main/LICENSE
- DEIMv2 (Apache-2.0 code, DINOv3 backbones): https://arxiv.org/abs/2509.20787
- OV-DEIM weights repackaging, CC BY-NC 4.0: https://huggingface.co/LibreYOLO/LibreOVDEIMs

## 2026-10-22

**Summary.** Started from PR #25 (bigger photos, 15 rounds), the newest open branch. That PR exists because run 3 found 87% of
near objects but only 28% of far ones. This run looked for ways to help small, far objects beyond making the photo bigger.
Nothing changes the detector or depth choices. The one useful, well-supported idea is "look closer": run the detector on
zoomed-in overlapping pieces (tiles) of the photo as well as the whole photo, and train on zoomed windows so that
training and test objects look the same size. Tiling has a lot of published support for small objects, costs no new
training data, and needs only a small extra library we already planned (`ensemble-boxes`).

### Recommendations

**1. Add tiles to test-time augmentation (refines task 23g; small effort, low risk).**
- What: SAHI (Slicing Aided Hyper Inference) cuts a photo into overlapping tiles, runs the detector on each tile and
  merges the boxes. The original paper reports +5 to +7 AP on small objects from inference alone, with no retraining
  of the detector. Newer work (2026) says the weak point is how tile results are merged and ranked, and that tiling
  wastes time on sparse scenes; our photos have 1-3 objects and the tiles are only 4, so cost is small.
- How: extend the planned `detect_tta` (23g) with a `tiles` option: full photo + 4 tiles (2x2, each 60% of the side,
  ~20% overlap, resized to the model size), boxes mapped back, merged by `weighted_boxes_fusion` (iou_thr 0.55). I
  suggest writing the tiling ourselves (about 30 lines) rather than installing `sahi`: it keeps Colab setup simple and
  works directly with our torchvision model.
- Expected gain: the best-supported fix for the far bin (28%); a guess of +5-10 points far recall. Risk: duplicate or
  cut-off boxes at tile edges (WBF handles most). Cost: 5x inference time, so off by default and off in the web page.
  Licence: `ensemble-boxes` MIT; SAHI itself MIT (not used).

**2. Zoomed-window training crops (new task 23j; small effort, low risk).**
- What: Roboflow (2026) and the MathWorks tiled-training guide both say tiling works best when training and inference
  see objects at the same scale. Training photos are shown whole (with affine zoom 0.5-1.5), but a tile at test time
  zooms objects by about 1.7x, a case training rarely shows.
- How: see task 23j (random 50-70% window that keeps at least one whole box, p=0.25, behind a flag, ablation).
- Expected gain: makes recommendation 1 work better and also gives far objects more training pixels. Risk: windows can
  drop context; mitigated by the flag and the keep-only-if-helps rule. Licence: own code.

### Considered but not recommended
- **Smaller anchors (the torchvision MobileNet model uses sizes 32-512 on coarse feature maps):** plausible, but our "far"
  bin is under 3% of the photo area (roughly up to 130 px at 640x960), which the current anchors cover; changing them
  also forces new RPN weights and loses the COCO-pretrained head. Revisit only if tiles do not help.
- **Full tiled training at native resolution (MathWorks YOLOX style):** needs photos larger than the 960 px we store; the zoomed windows in 23j get most of the effect.
- **ROI-gated / content-adaptive SAHI (arXiv 2608.23923):** aimed at big sparse scenes (drones); our images are small.
- **Training-free tile re-scoring preprint (Research Square):** unreviewed, one dataset; WBF is enough for now.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI): https://arxiv.org/abs/2202.06934
- ROI-Gated SAHI (content-adaptive slicing): https://arxiv.org/pdf/2608.23923
- Edge tiling during inference (Roboflow): https://roboflow.com/blog/edge-tiling-during-inference
- Detect small objects using tiled training (MathWorks): https://www.mathworks.com/help/vision/ug/detect-small-objects-using-tiled-training-yolox.html
- Cascaded zoom-in detector: https://www.arxiv.org/pdf/2303.08747
- ISPRS 2026 tiling speed-up for SAHI-style pipelines: https://isprs-annals.copernicus.org/articles/XI-3-2026/81/2026/isprs-annals-XI-3-2026-81-2026.pdf
- torchvision Faster R-CNN MobileNetV3 source (anchor sizes): https://github.com/pytorch/vision/blob/main/torchvision/models/detection/faster_rcnn.py

## 2026-10-21

**Summary.** Started from PR #19 (which includes #18 and #12-#17). Searched for new small-data detectors, small
metric-depth models, per-class threshold tuning and self-training with noisy pseudo-boxes. Nothing changes the
detector or depth choices: the Apache-2.0 detector field is still RF-DETR, D-FINE and DEIM(v2), and Depth Anything V2 Small
(plus V3 Metric, still Large only) is unchanged. One idea is worth adding for the later "robot walks and retrains itself"
phase: self-labels are more trustworthy when the same object is seen consistently over several neighbouring video frames.

### Recommendations

**1. Frame-to-frame consistency check for self-labels (task 26, small effort, low risk).**
- What: "Look Around and Learn" (exploration self-training, 2023) and the 2026 box-level-surrogate work
  both report that a detector trained on its own outputs drifts (confirmation bias) unless labels are cross-checked,
  and that confidence thresholds alone do not remove noisy boxes. Walk videos give a free cross-check: a real object
  persists across neighbouring frames, a false alarm usually flickers.
- How: in the auto-labelling step (task 26), after the detector + OWLv2 agreement test, keep a box only if a box of the
  same label with IoU > 0.3 (after allowing for small motion) exists in at least 2 of the 4 nearest sampled frames of the
  same walk (pure numpy IoU matching, no tracker library). Boxes that fail go to the review batch only if confidence is
  high; otherwise they are dropped. Log how many boxes each rule removed.
- Expected gain: fewer wrong self-labels entering training, so the quality gate (task 27) rejects fewer candidates.
  Effort: about 40 lines plus a test with a fake 5-frame walk (one steady box, one that appears once). Risk: low; very fast
  motion may drop true boxes, which only costs a few labels. Licence: none (own code).

### Considered but not recommended
- **Per-class confidence thresholds chosen from F1 sweeps:** sensible, but with a few hundred test photos per object the choice is noisy; revisit once the gold set (task 25) exists.
- **Ultralytics YOLO26 depth models:** licence not confirmed (Ultralytics is AGPL for code), skip.
- **Depth Anything 3 Metric Large:** Apache-2.0 but Large (0.35B), too heavy for a free Colab alongside the detector.
- **Co-teaching two YOLO models to filter noisy boxes (arXiv 2511.09955):** YOLO is AGPL; the idea overlaps with the OWLv2 + detector agreement rule.
- **Metasurface depth (ECCV 2026):** needs special encoded image pairs, not ordinary photos.

### For Alex to decide
- Nothing new. Still open: RF-DETR / DEIMv2 (10-16) and Depth Anything V3 Small vs V2 Small (10-19).

### Sources
- Look Around and Learn: Self-Training Object Detection by Exploration: https://arxiv.org/pdf/2302.03566
- Pseudo-label Correction and Learning for semi-supervised detection: https://ar5iv.labs.arxiv.org/html/2303.02998
- Co-teaching to filter noisy boxes: https://papers.cool/arxiv/2511.09955
- How to set a confidence threshold for object detection (Roboflow): https://blog.roboflow.com/how-to-set-a-confidence-threshold-for-object-detection/
- DEIM (Apache-2.0): https://github.com/Intellindust-AI-Lab/DEIM
- Depth Anything 3 metric Large: https://huggingface.co/APaul1/DA3METRIC-LARGE

## 2026-10-20

**Summary.** Started from PR #18 (which includes #12-#17). No new model or licence news: searches for small-data
detector fine-tuning and small metric-depth models found nothing newer than what is already in this log (Depth
Anything V3 metric is still Large-only; V2 Small stays the right size). One useful finding about evaluation: when
frames come from video, a split "by video" still leaks if several of Alex's videos show the same room, table or
shelf, because the backgrounds match. Recent papers (2025-2026) show this inflates scores. A cheap fix is to
keep whole look-alike *groups of videos* on one side of the split.

### Recommendations

**1. Scene-aware train/test split (small effort, low risk).**
- What: Glazner et al. ("Find the Leak, Fix the Split", 2025) and a 2026 driving-perception study show that
  neighbouring or look-alike frames on both sides of a split make mAP look better than it is, and that exact-file or
  per-video checks do not catch it. Here, Alex films each object in a few places, probably the same few rooms, so a
  "different video" is often the same scene.
- How: in `detection_data.py` add `scene_groups(samples, threshold)`: for each video/photo group compute one small
  descriptor of its background (mean of a 16x16 downscaled RGB thumbnail of its frames, or a 3x8-bin colour histogram;
  numpy/PIL only, no model download), then merge groups whose descriptors are closer than `threshold` (single-linkage;
  `scipy.cluster.hierarchy` or a simple union-find). Make `split_detection` split by these merged scene groups (Open Images
  photos stay one group each). Print how many own videos merged into how many scenes. If everything merges into a
  single scene, fall back to the old by-video split and say so.
- Acceptance: test with fake videos (two with the same background colour, one different): the two look-alikes always land on the
  same side. The report states the number of test scenes next to each score; with fewer than 3 own test scenes, say the own-footage numbers
  are rough.
- Expected gain: no change in the model, but honest scores, which matters for the "keep only if it helps" calls
  (23b, 23d, 23e, 23g) and the phase-2 gate (task 27). Licence: none needed.

### Considered but not recommended
- **Heavier fine-tuning tricks (self-supervised pre-training, P2 high-resolution head, mosaic/mix-up from 2023 two-stage paper):** needs far more data or compute than a free Colab session; mosaic/mix-up overlap with 23b.
- **Unfreezing more backbone layers:** a Faster R-CNN transfer-learning study says the benefit shrinks with less data; the current mostly-frozen setup is right.
- **Depth Pro / UniDepthV2 for metres:** metric and interesting, but licences and small-size variants not confirmed; V2 Small plus the size-prior estimate (task 21) is enough until real distance results exist.
- **Weight averaging (EMA) of the detector:** no source found in this search; revisit only if validation mAP is jumpy.

### For Alex to decide
- Nothing new. Still open: Depth Anything V3 Small vs V2 Small (10-19), RF-DETR / DEIMv2 (10-16).

### Sources
- Find the Leak, Fix the Split (cluster-based splitting for video-derived data): https://arxiv.org/html/2511.13944v2
- Leakage in KITTI (Volvo-linked study): https://arxiv.org/html/2410.23312v1
- Domain shift between videos and images (few frames per shot, many videos): https://arxiv.org/pdf/1501.01186
- Impact of dataset size and fine-tuning on Faster R-CNN: https://dspace.ut.ee/items/0ee00175-ba34-4ae5-8944-b4cee9c8b680/full
- Two-stage training paradigm for small datasets: https://arxiv.org/pdf/2309.05652
- Depth Anything V2 metric indoor small (Apache-2.0): https://huggingface.co/kerasformers/depth_anything_v2_metric_indoor_small

## 2026-10-19

**Summary.** Started from PR #16 (which includes #12-#15). Another quiet day for models: no new small
detector beats the current choice, and for few-shot fine-tuning the old advice still stands (freeze most of the
network when data is tiny, which the code mostly does). One new, cheap idea: at prediction time, look at each photo
a few ways (as is, mirrored, slightly larger) and merge the boxes. It needs no retraining, directly serves
"any angle / position", and costs only a few extra seconds per photo. Also checked Depth Anything V3 (new),
whose licences differ by size; see "For Alex to decide".

### Recommendations

**1. Test-time augmentation with box merging (small effort, low risk).**
- What: run the detector on the photo, its left-right mirror, and a ~1.3x upscaled copy; map the mirrored/scaled
  boxes back to the original photo; merge overlapping boxes of the same label with Weighted Boxes Fusion (WBF),
  which averages boxes instead of discarding all but one as NMS does. Published results (small-object and
  competition detection, Open Images and COCO for WBF itself) show gains, mostly for small or partly hidden objects.
  No study I found measures it on a small training set, so treat the gain as unproven: hence the "keep only if it helps" rule.
- How: in `detector.py` add `detect_tta(model, image, classes, min_score, flips=True, scales=(1.0, 1.3))`
  using the `ensemble-boxes` package (`weighted_boxes_fusion`, boxes normalised to 0-1, `iou_thr=0.55`,
  `skip_box_thr=0.05`, `conf_type="avg"`). Un-flip x coordinates (x1' = 1 - x2, x2' = 1 - x1) before fusing; this
  is the usual bug. Keep `detect` as the default; add `--tta` to the evaluation CLI and the notebook photo demo.
- Acceptance: unit test that a mirrored fake detector's box is mapped back exactly; evaluation prints mAP with and without
  TTA with the confidence range from 23f, and TTA stays off unless it helps overall without hurting any object.
- Expected gain: modest (guess: +1-3 mAP on small/edge objects). Cost: 3x inference time, which only matters for the web page
  (task 23: keep it off there) and phase 3 live use. Licence: `ensemble-boxes` is MIT.

### Considered but not recommended
- **Staged unfreezing / training only the last layers (TFA-style few-shot recipe):** the dataset here (hundreds to thousands of boxes) is above the few-shot regime; revisit only if 23a shows overfitting.
- **Extreme R-CNN style synthetic samples and distillation:** the idea overlaps with 23b (composite pasting); the distillation part is too much work.
- **Depth Anything V3 metric:** only a Large metric model exists (Apache-2.0, too big for a free GPU alongside the detector); no small metric one.
- **YOLO-family TTA tutorials:** AGPL licence, no.

### For Alex to decide
- **Depth Anything V3 Small / Base (Apache-2.0, newer than the V2 Small you chose):** its Large and Giant versions are non-commercial, but Small and Base are Apache-2.0 and reported more accurate. Swapping is your model choice, so I changed nothing. Suggested path if you like it: after the first real distance results (task 21) are in, compare V2 Small and V3 Small on your `distance/` photos. Still open: RF-DETR / DEIMv2 from 10-16.

### Sources
- Weighted Boxes Fusion (Open Images / COCO): https://arxiv.org/abs/1910.13302
- Small bird detection with TTA + WBF: https://arxiv.org/abs/2401.01018
- Annotation-free spacecraft detection (WBF vs NMS discussion): https://arxiv.org/abs/2602.04699
- Frustratingly Simple Few-Shot Object Detection: https://arxiv.org/abs/2003.06957
- Extreme R-CNN: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11645051/
- Depth Anything 3 licences by model size: https://github.com/ByteDance-Seed/Depth-Anything-3

## 2026-10-18

**Summary.** Started from PR #15 (which already includes #14, #13 and #12). No better detector or
depth model has appeared, so no model change. Three things came out of reading `detector.py` and
testing the web-page plan: (1) the current "rotate up to 20 degrees" augmentation draws loose boxes
that, per a published study, can make results *worse* than no rotation, so "any angle" should use
exact 90-degree turns plus a small tilt; (2) the plan for the web page (task 23) can be made concrete:
the detector exports to ONNX in the Claude sandbox, and the depth model has a ready-made browser
version; (3) with only a few held-out videos, differences of 1-2 mAP points are noise, so the
"keep it only if it helps" decisions (23b, 23d, 23e, and the phase-2 gate) need a confidence range.

### Recommendations

**1. Fix the rotation augmentation: exact 90-degree turns, smaller tilt, and an ablation (small effort, low risk).**
- What: `train_transform` uses `RandomAffine(degrees=20)`. A rotated box is re-drawn as the box around
  the rotated corners, which grows with the angle and includes background. Kalra et al. (ICCV 2021)
  report this "largest box" labelling is only safe below about 3 degrees and often does worse than no
  rotation; Shibata et al. (ACCV 2022) say the same. For exact 90-degree turns the box is computed
  exactly, so there is no such loss.
- How: in `detector.py` set `RandomAffine(degrees=8, ...)` (keep translate and scale), and add
  `v2.RandomApply([v2.RandomChoice([v2.RandomRotation((90, 90), expand=True), v2.RandomRotation((270, 270), expand=True)])], p=0.15)`
  plus `v2.RandomVerticalFlip(p=0.1)` before it (torchvision v2 rotates `BoundingBoxes` exactly for these angles).
  A bottle lying on its side and a shoe upside down are the realistic "any angle" cases for a phone camera.
  Expose `--rot-degrees` and `--rot90-p` in the training CLI.
- Acceptance: unit test that a 90-degree rotation of a known box lands on the exact expected pixels;
  ablation on the same split: degrees 0 / 8 / 20, with and without 90-degree turns. Keep the setting with the best
  validation mAP (see rec. 3 for how to judge a difference); report the result in PROGRESS.md.
- Expected gain: uncertain but plausible on lying/rotated objects (it is a label-quality fix, not a model change).
  Risk: Open Images photos are mostly upright, so keep p small. Licence: torchvision (BSD).

**2. Make the web page plan (task 23) concrete (small effort, medium risk).**
- Tested here (Claude sandbox, torch 2.14, random weights): `torch.onnx.export(model, ([x],), "d.onnx", opset_version=17, dynamo=False)`
  for the current Faster R-CNN MobileNetV3 works with a fixed 3x480x640 input, loads in `onnxruntime`, and outputs
  boxes/labels/scores. File size is about 76 MB in float32. I did not confirm that outputs match PyTorch (random-weight
  scores are all near-equal, so a comparison of the top boxes was meaningless); this must be checked with the trained
  checkpoint.
- How: `claudeknows/export_web.py` gets `export_detector_onnx(checkpoint, out)` (same call, `dynamo=False`, opset 17) and a test
  that exports a tiny `weights=None` model and loads it with `onnxruntime` (add `onnx` and `onnxruntime` to a dev-only
  requirements file). Acceptance on a trained checkpoint: the same photo gives the same boxes (within 1 px, same labels)
  for scores above 0.5 in PyTorch and ONNX. In the browser: `onnxruntime-web` (MIT, WASM backend) for the detector, letterbox the
  photo to 640x480; depth via Transformers.js `depth-estimation` pipeline with `onnx-community/depth-anything-v2-small`
  (Apache-2.0). The size-prior distance (task 21) needs no model and runs in plain JS.
- Keep the fall-back already in the task: if parity fails or the page is too slow, link to the notebook instead. Host the
  76 MB model as a GitHub Release asset, not in git history (or shrink with `onnxruntime` float16/int8 quantisation if parity holds).
- Expected gain: Alex can try the model from a phone browser without Colab. Risk: medium (post-processing ops in ONNX
  are the usual trouble spot; an NVIDIA forum report hit a TensorRT shape error on this very model, which is a different runtime).

**3. Report a confidence range for every "did it help?" number (small effort, low risk).**
- What: held-out sets here are a handful of videos. A change of one or two mAP points can come from which frames
  landed in the test set. The standard fix is a bootstrap that resamples whole videos (frames of one video are not independent).
- How: in `build_report` add `bootstrap_ci(results, groups, n=1000, seed=0)`: resample test *groups* (video or
  photo) with replacement, recompute mAP@0.5 per object and overall, report the 2.5-97.5% range next to each number. numpy only.
  For A/B decisions (23b composite, 23d negatives, rec. 1 above) compute the paired difference on the same resamples and say
  "helped / no clear difference / hurt". Phase 2's gate (task 27: "no object worse by more than ~2 points") should use the same range.
- Acceptance: test with a tiny fake result list where the range is wider with 3 groups than with 30. Expected gain: avoids
  keeping or dropping features based on noise. Licence: none needed.

### Considered but not recommended
- **Initialising the water-bottle head from COCO's "bottle" row:** cute, but bottles are the object with the most data; little to gain.
- **Freezing more of the backbone / staged unfreezing for the detector:** forum advice only, nothing authoritative found for this size; revisit if validation mAP (23a) shows overfitting.
- **Rotation-uncertainty loss and augmented feature pooling (Kalra, Shibata):** research code, more work than the 90-degree fix.
- **A 2026 paper on small-data detector fine-tuning with OWLv2 pseudo-labels:** searched, found none; the OWL-ST and AIDE papers confirm raw OWLv2 labels are noisy, which fits the existing 0.4 cut-off in 23c.
- **YOLO in the browser (YOLOv8/10/11 ONNX demos are common):** AGPL licence (Ultralytics), so no.

### For Alex to decide
- Nothing new. (Still open: the RF-DETR / DEIMv2 question from 10-16.)

### Sources
- Kalra et al., Towards Rotation Invariance in Object Detection, ICCV 2021: https://arxiv.org/abs/2109.13488
- Shibata et al., Robustizing object detection with augmented feature pooling, ACCV 2022: https://openaccess.thecvf.com/content/ACCV2022/papers/Shibata_Robustizing_Object_Detection_Networks_Using_Augmented_Feature_Pooling_ACCV_2022_paper.pdf
- Depth Anything V2 Small ONNX for Transformers.js (Apache-2.0): https://huggingface.co/onnx-community/depth-anything-v2-small
- Running ONNX models in the browser with onnxruntime-web: https://pyimagesearch.com/2025/07/28/run-yolo-model-in-the-browser-with-onnx-webassembly-and-next-js/
- torchvision Faster R-CNN ONNX export discussion: https://forums.developer.nvidia.com/t/issues-with-onnx-to-tensorrt-conversion-for-the-faster-r-cnn-mobilenet-v3-model/256202
- OWL-ST (pseudo-label noise): https://arxiv.org/html/2306.09683v3

## 2026-10-17

**Summary.** Short follow-up. Started from PR #14 (which already includes PR #12 and the 10-16
research PR #13). A fresh search for newer detectors, depth models and pseudo-label methods
turned up nothing that beats the current choices (Faster R-CNN MobileNet, OWLv2, Depth Anything
V2 Small): the Apache-2.0 detector field is still RF-DETR, D-FINE and DEIM(v2), all already
considered or equivalent, and the small Depth Anything V2 metric (Hypersim) checkpoint is still
the only one of its metric family that is Apache-2.0. Reading `autobox.py` and `train_detector`
did show two cheap gaps in how the *labels* are built, which matter more than a new model for
a dataset this small. Both are label fixes, not model changes.

### Recommendations

**1. Fill in the missing boxes in single-object folders (small effort, low risk).**
- What: today `autobox_folder` keeps only the folder's own object (`expect`), and Open Images
  water-bottle / shoe photos only carry human boxes for that one class. So a shoe standing next
  to a bottle in the "water_bottle" folder is taught to the detector as *background*, which
  directly fights the goal "several objects per photo".
- How: in `autobox.py` add a second pass, `fill_missing(folder, detect, threshold=0.4)`, run for
  every folder (web and own, including ones already boxed by humans): run OWLv2 with all three
  prompts; for any detection of a class *other than* what the photo already has, with score >=
  0.4 and IoU < 0.3 against every existing box, append it with `by="owlv2-extra"`. Never touch
  or remove human boxes. Keep the stricter 0.4 (vs 0.3 elsewhere) because a wrong extra box
  teaches a false positive. Include these boxes in contact sheets (`only_by` already filters by
  source) so Alex can glance at them.
- Acceptance: test with the fake detector that extra boxes are added only for other classes,
  never overlap existing boxes, and human boxes stay byte-identical; the report prints how many
  extra boxes were added per folder.
- Expected gain: fewer "missed bottle/shoe" and cleaner multi-object behaviour; complements the
  copy-paste idea (23b), which adds *synthetic* multi-object scenes. Risk: OWLv2 errors on
  keys-like clutter; the 0.4 threshold and the by-tag (easy to drop later) limit that.
  Licence: OWLv2 Apache-2.0, no new dependency.
- Support: cross-detector agreement is the standard way to filter pseudo-labels, and the
  closest study found 5.5% false auto-labels without filtering (see sources); an
  "ignore" state for unverified objects is also how Open Images' own challenge scores it.

**2. Add background-only (negative) photos (small effort, low risk).**
- What: torchvision detectors accept images with zero boxes (`boxes` of shape `(0, 4)`,
  `labels` of shape `(0,)`), but the training data currently has only photos that contain at
  least one object. The detector never learns "this is none of my three things", the same
  weakness the classifier showed (a cat came out as "shoes, 62.5%").
- How: (a) download ~100-150 Open Images photos that are human-verified to contain none of
  the targets: in the image-level label file the rows ending `,0.0` for a class are verified
  absences, so take image IDs verified-absent for ALL of water bottle, key, keychain, shoe and
  footwear (look up the footwear MID in the class-descriptions file); prefer ones that are
  verified positive for indoor things (e.g. table, chair, floor, person) so they look like Alex's
  setting. (b) Alex's own frames with no objects (a `claudeknows_photos/empty/` folder is
  optional, not required; just skip it if missing). (c) In `DetectionDataset` allow
  empty-box samples; cap negatives at ~15% of each epoch's samples. (d) Add to `build_report`
  "false alarms per negative photo at score 0.5", and report it next to mAP.
- Acceptance: a CPU test that one training step with an all-negative batch runs, and that the
  report shows the false-alarm number. Never include negatives in the gold/test positives.
- Expected gain: fewer false detections on random photos, which is what a walking robot sees
  most of the time. Risk: low; too many negatives can lower recall, hence the 15% cap.
  Licence: same Open Images (CC BY) credits as the rest.

### Considered but not recommended
- **DEIMv2 / D-FINE (Apache-2.0)**: strong COCO numbers, but no small-data fine-tuning
  comparison found; same answer as RF-DETR yesterday (Alex's call, see below).
- **Label-Verify-Correct / OWL-ST style self-training for the detector**: the full methods are
  built for thousands of images; the simple version (agreement + extra boxes) is rec. 1 and
  the phase-2 loop (task 26) already covers agreement.
- **Loss-based pseudo-label filtering (Gaussian mixture, PLS)**: classification method, adds
  complexity for few hundred boxes; revisit in phase 2.
- **Self-supervised "detector teaches itself" (May 2026 preprint)**: aimed at adapting
  vision-language models, not at small detectors.

### For Alex to decide
- Nothing new. The RF-DETR / DEIMv2 question from 10-16 still stands (only after the first
  real detector scores are in).

### Sources
- Open Images V4 paper (positive and negative image-level labels): https://arxiv.org/pdf/1811.00982
- Open Images challenge 2019 detection (unannotated classes are ignored): https://www.tensorflow.org/datasets/catalog/open_images_challenge2019_detection
- Label, Verify, Correct (few-shot detection with pseudo-labels): https://openaccess.thecvf.com/content/CVPR2022/papers/Kaul_Label_Verify_Correct_A_Simple_Few_Shot_Object_Detection_Method_CVPR_2022_paper.pdf
- OWL-ST, scaling open-vocabulary detection by self-training: https://arxiv.org/html/2306.09683v3
- Auto-labelled detector data with multi-detector voting (thesis, 5.5% false labels): https://www.ifp.uni-stuttgart.de/lehre/masterarbeiten/573-wiedemann/
- PLS, label-noise robustness: https://arxiv.org/pdf/2210.04578
- DEIMv2 (DINOv3 real-time detector): https://arxiv.org/html/2509.20787v4
- Depth Anything V2 licences (Small Apache-2.0): https://github.com/DepthAnything/Depth-Anything-V2 and https://docs.lightly.ai/train/stable/depth_estimation.html

## 2026-10-16

**Summary.** First research pass. Starting from PR #12 (tasks 19-20: OWLv2 auto-boxing and a
Faster R-CNN MobileNetV3 detector). The model choices already made (Faster R-CNN MobileNet,
OWLv2, Depth Anything V2 Small) are sound and permissively licensed, so I am **not**
suggesting any model swap. Reading the code, three gaps stand out that matter more than a
new model: (1) the training loop has no LR warm-up/schedule, no mixed precision and no
held-out check to pick the best epoch; (2) most Open Images photos only box ONE kind of
object, so unboxed shoes/bottles in the same photo are silently taught as "background", and
the detector never sees realistic multi-object scenes except Alex's `together/` videos;
(3) the metres from the metric-indoor depth model will be shaky, and there is a free,
licence-clean second estimate available from the known real-world size of the objects.

### Recommendations

**1. Better training recipe for the detector (small effort, low risk).**
- What: add to `train_detector` in `claudeknows/detector.py`: linear warm-up for ~200
  iterations then cosine decay (`torch.optim.lr_scheduler.LinearLR` + `CosineAnnealingLR`,
  or `OneCycleLR`); mixed precision (`torch.autocast("cuda", dtype=torch.float16)` +
  `torch.cuda.amp.GradScaler`, only when on CUDA, so CPU tests are unchanged); gradient
  clipping (`clip_grad_norm_(params, 10)`); keep batch size 4-8 with SGD lr 0.005 x
  (batch/8) (torchvision's reference recipe scales lr linearly with batch; the current
  1e-3 is on the low side for a new head but fine for the backbone, so warm-up + schedule
  is what matters).
- Why here: with only hundreds of boxes, a flat LR either under-trains the new head or
  wobbles at the end, and without a held-out check there is no way to know whether epoch 10
  was better than epoch 6. Today `split_detection` gives only train/test.
- How: split a **validation** set off the train set (by video/photo, same
  `split_by_group`), compute mAP@0.5 on it after each epoch (reuse `predict_samples` +
  `average_precision`), save the best-epoch weights, stop after 4 epochs with no
  improvement. Test set stays untouched for the final report.
- Expected gain: modest (a few mAP points, mostly stability); the main value is trustworthy
  numbers. Risk: low. Licence: torch only (BSD).

**2. Multi-object composite ("copy-paste") augmentation (medium effort, medium risk).**
- What: Simple Copy-Paste (Ghiasi et al., CVPR 2021) and the older small-object copy-paste
  of Kisantal et al. 2019 show that pasting object instances into other images is a strong
  augmentation for detection, especially for rare/small objects and when few images have
  several objects.
- Why here: Open Images photos in the water-bottle folder only box bottles, in the shoes
  folder only footwear, and keys come from OWLv2 on single-key photos. So the training set
  almost never contains a bottle next to shoes, yet that is exactly what Alex wants
  ("keys bottom-left, bottle centre"). Unlabelled objects in a photo also count as false
  positives during training.
- How: new `composite_transform` in `detector.py` (or a small `claudeknows/composite.py`),
  applied with p~0.3 before the existing box-aware augmentation. Take a random box crop
  (from any training image of another class) and paste it into the current image at a
  random location with random scale (0.5x-1.5x of its original size, capped to <= 40% of
  the target image side), feathered edges (Gaussian-blurred alpha mask, ~5 px) so the
  rectangle border is not a giveaway; reject placements with IoU > 0.1 against any existing
  box; add the new box + label. Paste 1-3 objects. Use only train-split crops (never test or
  gold images). Pure torch/PIL, so no new dependency. Do NOT use the `ultralytics`
  package for its mosaic/copy-paste: it is AGPL-3.0.
- Acceptance: unit test that pasted boxes lie inside the canvas, don't overlap, and labels
  match; report mAP with and without it on the same split (flag in the training CLI,
  `--composite 0.3`), and keep it only if it helps on the `together/` held-out videos.
- Expected gain: uncertain but plausible on multi-object scenes (I found no 2026 result
  specific to datasets this small, so treat it as an experiment). Risk: pasted rectangles
  have no mask, so pasted objects carry some background; feathering limits the damage.

**3. Distance: add a size-prior estimate and calibrate honestly (small effort, low risk).**
- What: refines task 21. Besides Depth Anything V2 (relative + metric-indoor Small), compute
  a **pinhole estimate**: `distance_m = focal_px * real_size_m / box_size_px`, with
  `focal_px = FocalLengthIn35mmFilm / 36 * image_width_px` read from the photo's EXIF
  (Pillow `Image.getexif()`; fall back to the depth model alone if missing, as happens for
  video frames and downloaded photos). Rough real sizes (longest side): water bottle 0.22 m,
  shoe 0.28 m, keys 0.08 m (keys vary most; report as low confidence). Use `max(box_w, box_h)`
  so the estimate does not depend on whether the object is lying or standing.
- Why here: monocular metric depth is unreliable on new scenes (scale is not identifiable
  from one image; recent papers add per-image calibration for that reason), while this
  geometry is exact up to the object's true size. Two independent estimates that agree
  are much more trustworthy than one; where they disagree, say so in the output.
- Also: report the near/far ORDER accuracy separately from metres (order is reliable), and
  fit any scale correction for the metric model with **leave-one-out** on Alex's
  `distance/` photos (never fit and score on the same photo, since those photos are test-only).
- Licence note: Depth Anything V2 Small is Apache-2.0. The metric-indoor Small weights are
  fine-tuned on Hypersim; the weights are labelled Apache-2.0 but check the Hypersim data
  licence before any commercial claim. The size-prior estimate has no such concern.
- Expected gain: likely better metres for bottles and shoes; keys will stay rough.

### Considered but not recommended
- **RF-DETR Nano/Small** (Apache-2.0 code and COCO weights; XL/2XL and Atto-Pico are PML):
  DINOv2 backbone is said to adapt well to small data, but the evidence is vendor-published
  COCO numbers, and swapping the detector is Alex's call. See "For Alex to decide".
- **Depth Anything V3:** the metric Large variant is Apache-2.0 but large; some other DA3
  variants are reported CC-BY-NC (unverified). V2 Small is the right size for free Colab.
- **SAM 3 for auto-labelling:** impressive text-prompted masks, but weights are gated under
  Meta's own licence (terms not confirmed) and need more GPU memory; OWLv2 (Apache-2.0)
  already does the job.
- **Ultralytics YOLO:** easiest tooling, but AGPL-3.0 (copyleft); avoid for a possibly
  commercial project.
- **Parameter-efficient fine-tuning (LoRA etc.):** the detector is only ~19M parameters and
  trains fast; no benefit on a single Colab GPU.

### For Alex to decide
- Do you want to try **RF-DETR Nano** (Apache-2.0) as an alternative detector once we have
  the first real score for the current one? It would be a separate experiment, not a
  replacement, and only worth it if the Faster R-CNN numbers on your own videos are weak.

### Sources
- Ghiasi et al., Simple Copy-Paste, CVPR 2021: https://arxiv.org/abs/2012.07177
- Kisantal et al., Augmentation for small object detection: https://arxiv.org/abs/1902.07296
- RF-DETR repo (licences per model size): https://github.com/roboflow/rf-detr
- RSA, resolving scale ambiguity in monocular depth: https://arxiv.org/abs/2410.02924
- Per-image affine calibration of relative depth (2026 preprint): https://arxiv.org/abs/2601.01457
- Depth Anything 3 metric Large model card: https://huggingface.co/APaul1/DA3METRIC-LARGE
- LightlyTrain depth docs (Apache-2.0 DAv2 small models): https://docs.lightly.ai/train/stable/depth_estimation.html
- SAM 3 overview: https://blog.roboflow.com/what-is-sam3/
