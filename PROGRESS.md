# Progress log

## 2027-01-01
**This includes everything from PRs #121 and #122** (the two open research pull requests). Merging this one is enough; the others
will close automatically. Today's branch started from #122, which already contains #121 and the latest `main`. `main` has all the
code the roadmap marks as done.

**Done: task 40, a fair test of a second way to recognise your things** (it only reports; nothing it does changes yet)
- Why: the daily notebook recognises your named things with a "fingerprint" from a model called SigLIP, which was made for
  matching pictures with words. Another model, DINOv2, was made for comparing pictures with each other, so it might tell your mug
  from a similar cup more often. Nobody has measured that on your things.
- **How it is tested:** for each thing you named, it takes the photos from one walk and looks for the closest match among
  everything from your other walks. Right = the same name. It does this for SigLIP, for DINOv2 and for both together.
- It uses photos already saved in your Drive, so things you named earlier count too.
- **What you will see:** one extra line in the daily notebook, like "Recognising your things in another walk: SigLIP 51 of 58,
  DINOv2 55 of 58, both 55 of 58: too close to call". It says "better" or "worse" only when luck is an unlikely explanation. With
  fewer than 50 sightings or 10 different things it says "not enough yet".
- It is on by default (`COMPARE_FINGERPRINTS` in the settings). If it fails, it says so and your questions still appear.
- **Also:** each answer you give now remembers which photos it was about. Before, that link was lost for things you answered
  "not a thing" or "don't care".
- **Two changes from the research plan.** (1) DINOv2 normally looks only at the middle of a picture, which would cut the ends off
  a bottle or a shoe; here it sees the whole thing, as SigLIP does. (2) DINOv2 is only downloaded once there is enough to compare.
- **Not known yet:** which one is better. That needs your real photos.
- Tests: 11 new, using made-up fingerprints. I also ran the DINOv2 loading code with the real library but random numbers in the
  model, because the real model cannot be downloaded here. I did not run the notebook on Colab. All tests pass (420 passed, 2 skipped).

**Review fix (Claude's review, Jan 1): `SAME_THING` joins now last.** The daily notebook starts every run with `SAME_THING = {}`, and that emptied the list of joined names, so after one day a new "coffee mug" answer was saved as "coffee mug" again instead of "mug". Joins are now added to the saved list and never undone, as the notebook says. Tests: 1 new, 1 adjusted.

**Next**
- 51 (allow for camera movement in the learning loop). Task 41 is next on the list but needs 51 first. Then 41-50 and 53 in
  roadmap order, unless you choose otherwise below.

**For Alex to decide**
- **Do task 53 before your next grow run?** I would. It is small. It fixes three faults in how the grow notebook uses the original
  photos: small unlabelled bottles and shoes are taught as "nothing here", a new thing that once scored badly keeps a very strict
  cut-off forever, and a lamp or mug visible in the original photos is also taught as "nothing here". Say "do 53 first" if you agree.
- **Do tasks 47 and 48 right after 51?** Still open from 12-30. They fix distances that are off (upright iPhone photos come out
  about 13% too close; objects cut off by the photo edge get a wrong distance). Say "47 and 48 after 51" if you agree.
- Still open from earlier: "use the credits file" for the photographer split (12-18), SigLIP 2 for naming objects
  (research 12-13).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub).

## 2026-12-30 (grow fix)
**Done: task 52, the grow notebook makes its own "don't forget" photos**
- Why: today's grow run said "replay: 0 original photos". It is meant to practise on your original keys, bottle and shoe photos
  so it doesn't forget them, but that saved set (`claudeknows_models/training_set/`) was never made: only a learning-loop
  retrain makes it, and the code for that came after your last retrain. Keys then dropped 5.2 points on the gold set (limit 5).
- Now, if the set is missing, the grow notebook builds it (internet photos + your own videos + OWLv2 boxes, about 20-40
  minutes, once) and saves it to Drive. The learning loop reuses the same copy. Gold photos are still left out.
- If it still has no original photos (for example the download fails), it stops before training and says why, instead of
  spending 30 minutes on a model that would fail the check. The gold check limits are unchanged.
- Not known yet: whether this is enough for keys to pass. The check has only 31 photos, so scores move a few points by luck.
- Tests: 5 new (building is faked, no downloads). All tests pass (409 passed, 2 skipped).

## 2026-12-30
**This includes everything from PRs #102 to #117** (all 16 open pull requests). Merging this one is enough; the others will
close automatically. Today's branch started from #117 (research 12-30), which already contains the other 15 and the latest
`main`. `main` has all the code the roadmap marks as done up to 29r and tasks 30-35; 29s, 37, 38 and today's 39 come in with
this PR.

**Done: task 39, the quiz is more careful about what it counts without asking you**
- Why: when something in a new walk looked very much like a thing you had named, it was counted as that thing with no question.
  Those photos are later used to train the detector, so a wrong match would have been taught as true, and nobody would notice.
- **It must be a clear winner now.** It is only counted by itself if it fits one name clearly better than any other. If "mug" and
  "bowl" fit almost equally well, it asks "Is this your mug?".
- **Ignored things too.** If something looks like a thing you told it to ignore, but almost as much like your mug, it asks
  instead of silently skipping it.
- **Spot checks.** The first 2 times it would count a thing by itself, it asks you instead. After that it asks about 1 in 10, or
  every time if more than 20% of the checks were wrong. At most 5 checks per walk, inside the normal 40 questions. Nothing is
  saved until you answer. If the quiz is already full, the sighting is counted without asking, as before, and marked as such.
- **Training waits for the checks.** The grow notebook does not train a new thing that has automatically counted photos until 2
  checks are answered and at most 20% were wrong. It says which things are waiting and why. Things you confirmed only by
  answering, and photos saved before today, are not held back.
- **Two names for one thing:** if "mug" and "coffee mug" keep getting in each other's way, the daily notebook says so. Put
  `{"coffee mug": "mug"}` in its new setting `SAME_THING` to join them. That cannot be split again later.
- **A fairer score:** "its first guess was right X of Y times" no longer counts "Is this your mug?" questions, where the memory
  chose the name. Answers from before today don't record which kind they were, so the old ones are still counted.
- Expect about 2 extra questions per named thing at first.
- **Not known yet:** how often the "clear winner" rule asks on your real things. The size of the gap needed (0.04) is an estimate
  from the research notes. The closeness and the gap are now saved with every answer, so it can be tuned later.
- Tests: 30 new, 1 adjusted, using made-up fingerprints. I also ran the changed notebook steps on made-up data, not on Colab. All
  tests pass (396 passed, 2 skipped).

**Done: task 49, every named thing gets a box in the photos the detector learns from** (added on top of task 39, same PR)
- Why: for each thing in a walk, only its 8 best photos were kept. If your thermos was also visible in a photo kept for the lamp,
  that photo had no thermos box, and the grow notebook would have taught "no thermos here". In made-up walks with 3 things always
  in view, only about half of them had a box. And "look again" at a walk stored the same photos again on a new day, so one walk
  could look like several days of photos.
- **Boxes filled in.** After a walk is sorted, every thing that was recognised or asked about also gets a box in the other kept
  photos where it was seen. No extra photos are copied. For a question these boxes wait with it and are saved only if you answer
  with a name. They are marked `also` and never count towards "30 photos on 2+ days".
- **Each photo counts once.** The same photo with the same box (overlap 90% or more) is counted once, so looking at a walk again
  adds nothing. This also cleans up repeats already in your memory file; no conversion needed.
- **The grow notebook says how much it helped**: "boxes in the training photos: N, of which M were filled in from other photos'
  objects; K repeated ones ignored". The daily notebook's walk line also says how many boxes were filled in.
- Photos already in your memory stay as they are: the fill-in works while a walk is being processed, so only walks processed
  from now on get it.
- No notebook changes for this task.
- Tests: 8 new; 4 existing tests used the same photo several times to fake "more photos", so they now use different photos.
  All tests pass (404 passed, 2 skipped).

**Next**
- 40 (compare a second "same thing" fingerprint), then 41-51 in roadmap order, unless you choose otherwise below.

**For Alex to decide**
- **Do tasks 51, 47 and 48 next?** I would, in that order. 51: the learning loop probably throws away most of its good labels
  when your phone moves. 47 and 48: distances are off (upright iPhone photos come out about 13% too close; objects cut off by the
  photo edge get a wrong distance). Say "do 51, 47 and 48 first" if you agree; otherwise I keep the roadmap order.
- ~~Wait with the first real grow run until task 49 is done?~~ Task 49 is done (above), so this no longer applies.
- Merging also brings in your chat and language-model notebooks (#109, #110, #112, #113). If you do not want one of them in
  `main`, say so before merging.
- Still open from earlier: "use the credits file" for the photographer split (12-18), SigLIP 2 for naming objects
  (research 12-13).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub).

## 2026-12-28
**This includes everything from PRs #102, #103, #104, #105, #106, #107, #108, #109, #110, #111, #112, #113 and #114** (all 13
open pull requests). Merging this one is enough; the others will close automatically. Today's branch started from #114 (research
12-28), which already contains the detector and research work and the latest `main`. I then merged in your four chat and
language-model PRs (#109, #110, #112, #113). `main` has all the code the roadmap marks as done up to 29r and tasks 30-35; 29s,
37 and today's 38 come in with this PR.

**Done: task 38, learning new things now uses the main training recipe**
- Why: the "grow" notebook (which teaches the detector things you have named) had its own, simpler training code. It only
  mirrored photos, and if Colab disconnected, everything was lost.
- **Same training as the main detector now:** photos are also turned, zoomed, shifted and recoloured, the learning speed
  starts gently and then falls, and it uses the GPU's faster mode. It still starts from your current model, still practises on
  the original photos and still paints over spots it is unsure about (task 37).
- **It survives a disconnect.** Progress is saved in Drive after every round (`my_things/resume.pt`); "Run all" continues from
  there. The file is deleted once the new model is saved. If the photos or the list of objects changed, it starts fresh, so
  last week's run is never handed back as a new one.
- **Honest scores:** the photos held back for testing (each new thing's most recent day) are never used in training, not even to
  pick the best round. It keeps the last round.
- The scoring code now also works for models with more than three objects (before, it crashed on the fourth).
- **One side effect:** the main recipe leaves out a photo if more than 30% of it would be painted over. This now also applies to
  photos of your new things. The log says how many were skipped.
- The normal detector's training did not change: I trained the old and new code on the same photos and got exactly the same
  model. The rule for replacing a model (gold set) did not change either.
- **Not known yet:** whether new things are recognised better. That needs a real grow run on Colab.

**Also changed: your four chat/language-model notebooks (#109, #110, #112, #113)**
- This project has a rule, checked by a test: if downloading code or installing libraries fails, "Run all" must stop with a clear
  message. Those notebooks did not follow it, so two tests failed after merging. I added the same small helper to
  them; nothing else in them changed. I have not run them on Colab.

- Tests: 9 new, 1 rewritten, 1 adjusted. The full suite passes (366 passed, 2 skipped).

**Next**
- 39 (check automatic matches in the quiz), then 40-50 in roadmap order, unless you choose otherwise below.

**For Alex to decide**
- **Do tasks 47 and 48 next?** They fix faults in the distance estimates (upright iPhone photos come out about 13% too close;
  objects cut off by the photo edge get a wrong distance). They are about your main priority, so I would do them before 39. Say
  "do 47 and 48 first" if you agree; otherwise I keep the roadmap order.
- **Wait with the first real grow run until task 49 is done?** I would (same advice as 12-25): until then a named thing can be
  visible in a training photo without a box, and is taught as "nothing here".
- **#109, #110, #112 and #113 are included because of your "one PR covers everything" rule.** If you do not want one of them in
  `main`, say so before merging.
- Still open from earlier: "use the credits file" for the photographer split (12-18), SigLIP 2 for naming objects
  (research 12-13).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub).

## 2026-12-25
**This includes everything from PRs #102, #103, #104, #105 and #106.** Merging this one is enough; the others will close
automatically. Today's branch started from #106 (research 12-25), which already contains the other four and the latest
`main`. `main` has all the code the roadmap marks as done up to 29r and tasks 30-35; 29s (from #104), today's 37 and the
research notes for tasks 46-49 come in with this PR.

**Done: task 37, learning new things should no longer make it forget bottles, keys and shoes**
- Why: the "grow" notebook teaches the detector things you have named (a lamp, a mug). It trained only on photos of those new
  things. Any bottle, keys or shoes it wasn't sure about in them was taught as "nothing here", so it could unlearn them.
- **It now practises on the original photos too.** It takes some of the training photos the learning loop saved in Drive
  (`claudeknows_models/training_set/`): as many as there are new photos, but at least 100 and at most 600. Gold photos and the
  normal test photos are left out. If nothing is saved there yet, it says "no original photos to replay" and goes on without.
- **Each object has its own cut-off.** In the new photos, a bottle, keys or shoes found above that object's own saved cut-off
  counts as a label (before: 70% sure for all of them). If it is between 30% sure and the cut-off, that spot is painted over
  with the photo's average colour, so it is not taught as "nothing here". Labelled objects are never painted.
- The notebook prints one line saying how many photos and boxes were used, and it is saved in `my_things/versions.json`.
- **Two changes from the research plan.** (1) The plan said to take all keys photos first. In a small run (100 photos) that
  could leave no bottles or shoes at all, so photos are picked in turns: keys, bottle, shoes, and so on. (2) The grow
  notebook only reads the saved photo set. It never rebuilds or replaces it, which would be slow and would change what the
  learning loop trains on.
- Training can take up to about twice as long when the saved photos are used. The rule for replacing a model (gold set) is
  unchanged.
- **Not known yet:** whether this really stops the forgetting. That needs a real grow run on Colab with a gold set.
- Tests: 9 new, using small made-up photos. The full suite passes (355 passed, 2 skipped).

**Next**
- 38 (grow runs use the main training recipe), then 39-49 in roadmap order.

**For Alex to decide**
- **Which task next?** The research notes suggest two that could go before 38. Tasks **47 and 48** fix faults in the distance
  estimates (upright iPhone photos come out about 13% too close; objects cut off by the photo edge get a wrong distance). They
  are about your main priority, so I would do them next. Say "do 47 and 48 first" if you agree; otherwise I keep the roadmap order.
- **Wait with the first real grow run until task 49 is done?** I would. Today a named thing can be visible in a training photo
  without a box, and is then taught as "nothing here"; 49 fixes that. Everything else can be used as normal.
- Still open from earlier: "use the credits file" for the photographer split (12-18), SigLIP 2 for naming objects
  (research 12-13).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub).

## 2026-12-23
**This includes everything from PRs #102 and #103.** Merging this one is enough; the others will close automatically.
Today's branch started from #103 (research 12-23), which already contains #102 and the latest `main`. `main` has all the
code the roadmap marks as done up to 29r and tasks 30-35; today's 29s and the research notes for tasks 46-47 come in
with this PR.

**Done: task 29s, stop calling real small shoes and bottles "background"**
- Why: about half of the internet shoe photos also show small shoes (often other people's feet) that we leave out because
  they are tiny or boxed as a group. They stayed in the photo without a label, so a *correct* detection of one counted as
  a false alarm in the test, and training taught them as "nothing here".
- **The list:** the downloader now saves those left-out boxes in `web/ignore_boxes.json`. For photos downloaded earlier,
  `python -m claudeknows.detection_data ignore-boxes` makes the list (about 4 minutes, once). The spatial notebook and
  the learning loop run it by themselves when the list is missing. The learning loop keeps the list next to your saved
  training photos in Drive; the photos themselves don't change. If making it fails, the loop goes on as before.
- **Scoring (always on):** a detection at least half inside one of those boxes is now neither right nor wrong. This applies
  to the scores, the score cut-offs, the ranges and the mistake breakdown. `detector report` says how many boxes were
  ignored per object. Your gold set and the rule for promoting a new model are not changed. The learning loop picks its
  best training round and cut-offs with the new scoring too.
- **Scores before and after this change cannot be compared.** The report prints "scoring version 2", and saved experiment
  results count as out of date and run again.
- **Training option, off by default:** `--paint-ignored` paints those spots over with the photo's average colour, so they
  are not taught as background. Labelled objects are never painted; photos that would be painted more than 30% are left
  out. It is a new optional experiment (6g) in the spatial notebook, which says "turn it on" only if shoes or far objects
  clearly improve, shoes do not drop and validation does not drop.
- Checked on real data: in the first part of the real Open Images box file, 798 of 1,600 shoe photos had left-out boxes. On
  6 downloaded photos both ways of making the list agreed; I looked at 4 of them, and the painted spots sat on the small
  shoes. Whether painting helps the model is not known yet: that needs the experiment on Colab.
- Tests: 12 new. All 346 tests pass (2 skipped).

**Next**
- 37 (stop `grow.py` forgetting bottle/keys/shoes), then 38-47.

**For Alex to decide**
- The research notes (12-23) suggest doing **task 47** next instead of 37. It fixes two faults in the distance estimates:
  upright iPhone photos come out about 13% too close, and the distance check drops the lens information. It is small and
  about your main priority, so I agree. Say "do 47 first" if you want that; otherwise I keep the roadmap order.
- The optional experiments are now seven "Run all"s instead of six (one more: 6g).
- Still open from earlier: "use the credits file" for the photographer split (12-18), SigLIP 2 for naming objects
  (research 12-13).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub). After merging, you can run the notebooks from `main`.

## 2026-12-21
**This includes everything from PRs #89, #90, #92, #93, #94, #95, #96, #97 and #99.** Merging this one is enough; the
others will close automatically. Today's branch started from #99 (research 12-20), which already contains all the other
open pull requests and the latest `main` (with the Qwen helper, #98). `main` has all the code the roadmap marks as done
up to 29p and tasks 30-35; 29o, 29q, the research notes for tasks 37-45 and today's 29r come in with this PR.

**Done: task 29r, say what kind of mistakes the model makes (report only)**
- Why: the mAP score cannot tell "the model misses far keys" apart from "it draws sloppy boxes" or "it sees shoes in the
  carpet". Which of those is the real problem decides which experiment is worth a Colab session.
- New in `detector.py`: `error_breakdown` sorts every ground-truth box into **found / loose box / called another
  object / missed** (missed also counted by size), and every extra detection into **loose box / called another object /
  duplicate / on the background / other**, at each object's own saved cut-off. It reuses predictions already made, so
  it costs no extra time on the test or gold set.
- `detector report` now prints, for the test set and the gold set, one line per object, e.g.
  "keys (40 boxes): found 22, loose box 6, called another object 1, missed 11 (8 small/far) | extra: 3 on background",
  followed by "biggest problem: ..." with a hint of what would help (e.g. missed and mostly small -> 29m practise keys /
  `--zoom-crop-p`; on the background -> more background-only photos; the objects get confused -> tell Alex). Under 20
  boxes it says "(too few boxes to say)".
- `detector compare` (the experiments) shows both models' mistake counts side by side per object. Each model's
  predictions are now made once and reused across the rows, so compare is not slower.
- The learning loop's summary gets one line per object for the gold set from the model that is current after the run.
- Nothing about training, cut-offs or promotion changes.
- Tests: 8 new (each mistake type lands in the right bucket; a perfect set has no mistakes; a detection below the
  cut-off is ignored; every gt box is counted exactly once; the text names the biggest problem and says "too few boxes")
  plus checks that compare and the loop summary print it. All tests pass (see the PR for the count).

**Next**
- 29s (stop treating small unlabelled shoes in internet photos as background), then 37-45.

**For Alex to decide**
- Nothing new. Next time you run the spatial notebook, the report shows the mistake breakdown; if keys' biggest problem
  is "missed (mostly small/far)", the 29m "practise keys" experiment is the one to try first.
- Still open from earlier: "use the credits file" for the photographer split (12-18), SigLIP 2 for naming objects
  (research 12-13).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub). After merging, you can run the notebooks from `main`.

## 2026-12-18
**This includes everything from PRs #89, #90, #92, #93, #94 and #95.** Merging this one is enough; the others will
close automatically. Today's branch started from #95 (research 12-18), which already contains #94, #93 (yesterday's dev
work), #92, #90 and #89. `main` already has all the code the roadmap marks as done up to 29p and tasks 30-35; 29o and the
research notes for tasks 37-43 come in with this PR.

**Done: task 29q, keep each photographer's internet photos on one side of the split**
- Why: many Open Images photos come from the same Flickr photographer (same event, room or keyring, minutes apart). Until
  now every internet photo was split on its own, so about a third of the key test photos had a near-twin by the same
  photographer in training. That made the keys test and validation scores look better than they really are.
- The downloader now also writes `web/photographers.json` (which photographer took each photo), from the credits data it
  already reads, so nothing extra is downloaded. It logs per object how many photographers have 2+ photos.
- The train/test split (and the validation split) now keeps all photos by one photographer in the same object folder
  together, on one side. Range estimates (the "95% range" in reports) also resample them together.
- `detector report` prints "split version 2" and, e.g., "internet photos: 14 photographers with 2+ photos kept together
  (largest: 33 photos)". Every trained model records `split_version` in its training stats.
- **Scores before and after this change cannot be compared** (the test photos changed). Saved experiment results and
  the seed-noise file from 29o are therefore treated as out of date and run again on the next "Run all" ("out of date
  (other settings or photo split)"). This does not change the learning loop's recipe or the gold set.
- If `photographers.json` is missing (photos downloaded before today, or a frozen 29d photo set made before today), it
  prints once "no photographer list: internet photos split one by one (as before)" and splits exactly as before.
- Tests: 7 new (one photographer's 3 key photos are always on the same side for seeds 0-9, in validation splits too;
  without the file the split is identical to before; a photographer in two folders does not merge the folders; range
  resampling keeps them together; the downloader writes the file; old experiment results and seed-noise files are re-run;
  training records the split version). All tests pass (see the PR for the count).

**Next**
- 29r (what kind of mistakes the model makes), 29s (small unlabelled shoes), then 37-43.

**For Alex to decide**
- Your frozen training-photo set (if the notebook made one before today) has no photographer list, so the old split
  stays until the photos are downloaded fresh. I can make it read the photographer from the credits file that is already
  in that set instead (no download, takes effect immediately, but changes your test photos now). Say "use the credits
  file" if you want that; otherwise nothing to do.
- Still open: SigLIP 2 for naming objects (research 12-13).

## 2026-12-16
**This includes everything from PRs #89, #90 and #92.** Merging this one is enough; the others will close
automatically. Today's branch started from #92 (research 12-16), which already contains #90 (research 12-15) and #89
(robot wiring diagrams); I also merged the latest `main` (the phone-quiz update, #91) so nothing clashes. `main` already
has all the code the roadmap marks as done up to 29p and tasks 30-35; this PR adds the research notes for tasks 37-40, the
wiring diagrams from #89 and today's 29o.

**Done: task 29o, fair and affordable experiments in the spatial notebook**
- Why: the optional experiments (6b pasted objects, 6c phone-camera effects, 6d cool-down, 6e practise keys, 6f partly
  hidden) each cost a 45-60 minute training. With all of them on, one "Run all" needed about 5 hours of free Colab, and a
  disconnect lost a whole experiment. Also, "helped" was decided from a single pair of trainings, which can be luck.
- **One experiment per "Run all"** (with Drive): step 5 has a new setting `MAX_EXPERIMENTS_PER_RUN = 1`. The experiments
  are now listed once (new step 6a). Each "Run all" first prints every saved result, runs at most one experiment that has
  no result yet, saves its model and result in Drive `claudeknows_models/experiments/`, and ends with e.g. "4 experiments
  left (...); they run on your next Run all". Each experiment saves its progress after every epoch, so after a disconnect
  "Run all" continues it. A result is redone automatically if `EPOCHS` or the experiment's settings change. Without Drive,
  everything runs in one session as before and nothing is saved.
- **Seed twin (runs first):** trains the normal recipe again with a different random seed (`detector train --seed 1`; the
  train/validation photos stay exactly the same) and saves how much the two copies differ on each line (validation, your
  footage, blurred and partly hidden test photos, each object). Later experiments only count as "helped" on a line if
  they beat that difference; otherwise the line says "no clear difference (within the X-point gap between two seeds of the
  same recipe)". If that has not been measured yet, compare says "seed noise not measured yet" and judges as before.
- **Several experiments at once:** with 5 experiments, the ranges are widened from 95% to 99% (the first line says "99%
  range, 5 experiments"), so trying more ideas does not by itself give more lucky "helped" results.
- 6b (pasted objects) now also gets a paired comparison and a keep/turn-on line like the others (it used to print a
  report only).
- With no new options, `detector compare` prints exactly what it did before (checked line by line against the old code).
- Tests: 11 new (wider range for more experiments; a gain smaller than the seed gap is "no clear difference"; seed-noise
  file measured with other settings is ignored with the message; saved results are skipped and at most one runs; `--seed 1`
  keeps the same validation photos; the notebook runs only the seed twin on the first "Run all" and the next experiment on
  the second, and everything without Drive) and 2 updated notebook tests. All 306 tests pass (2 skipped).

**Next**
- 29q (keep each photographer's internet photos on one side of the split), 29r (what kind of mistakes), 29s (small
  unlabelled shoes), then 37-40 (discover-anything follow-ups).

**For Alex to decide**
- Nothing new. If you want the experiments, set `RUN_EXPERIMENTS = True` in step 5 of the spatial notebook; each "Run all"
  then takes about 1.5-2 hours (the normal training plus one experiment), six "Run all"s in total. Switch an option on only
  where its saved result says "turn it on".
- Still open: SigLIP 2 for naming objects (research 12-13); moving 29q/29s before 29o is now moot (29o is done).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub). After merging, you can run the notebooks from `main`.

## 2026-12-14
**This includes everything from PRs #55, #57-#85 (all 30 open pull requests), including #83 ("discover anything").**
Merging this one is enough; the others will close automatically. Today's branch started from #85 (research 12-14), which
already contained #82, #84 and everything older; I then merged #83 into it and fixed the clash the research notes warned
about, so you no longer need to merge #83 separately or ask your project thread to fix conflicts. `main` already contains
everything the roadmap marked as done up to 29b and the gold-set notebook; the rest (29c-29n, tasks 30-35 from #83, the
research notes up to 12-14 and today's 29p) comes in with this PR.

**Merging #83 in (what changed)**
- `ROADMAP.md`: kept every task from both sides (29c-29s from the dev branch, 30-36 from #83; 29c-29e stay checked).
- `tests/test_notebook.py`: kept both sides' tests.
- The three new #83 notebooks (`discover_room`, `daily_discovery`, `grow_detector`) did not have the 29h "a failing step
  stops Run all" helper, so the test that checks every notebook failed after the merge. They now have it: downloading
  the code and installing libraries stop "Run all" with a plain message if they fail, like the other notebooks.

**Done: task 29p, stop before training when Colab gave no GPU**
- Why: on free Colab a GPU is not guaranteed. Before, the training notebooks only printed "GPU available: False" and
  carried on, training for many hours on CPU (longer than the session lasts).
- Now: `spatial_colab`, `learning_loop` and `grow_detector` (it trains too) stop in their very first cell, before
  anything is downloaded or anything in Drive changes, with: "No GPU in this session ... Runtime -> Change runtime type
  -> T4 GPU, then Run all. If Colab says you have reached its usage limits, try again tomorrow." With a GPU they print
  its name and memory (e.g. "GPU: Tesla T4, 15.0 GB"). To run on CPU anyway, set `ALLOW_CPU = True` in that cell.
- `try_spatial`, `gold_set`, `discover_room` and `daily_discovery` don't train, so they only print "No GPU: this
  still works, just slower" and carry on.
- Every trained model now records what trained it: `train_stats["device"]` (GPU name or "cpu") and
  `train_stats["amp"]` (mixed precision on/off), saved in the checkpoint. `detector train` prints "trained on: ...",
  and the learning-loop summary has a line "trained on: Tesla T4" (adds "(no mixed precision)" on CPU). The device is
  not part of the "recipe", so your saved noise floor stays valid. Old checkpoints still load.
- Tests: 5 new (training notebooks stop without a GPU and before the clone cell, print the GPU with one, run with
  `ALLOW_CPU = True`; inference notebooks only warn; a tiny CPU training records "cpu" and no mixed precision and saves
  it; old checkpoints load; device not in the recipe) and one new check in the retrain end-to-end test. All 292 tests pass (2 skipped).

**Why 29p before 29o:** 29o (one experiment per Colab session) is large; 29p is small and protects it (without 29p a
CPU-only session would use up an experiment slot). 29o is next.

**Next**
- 29o (one experiment per Colab session, resumable, fair "helped" test), then 29q, 29r, 29s.
- After this PR is merged, the research routine will add its 12-13 and 12-14 tasks for the "discover anything" code
  (safer automatic "same object" matches; mix original training photos back into grow runs; grow runs use the main
  training recipe).

**For Alex to decide**
- Just merge this PR; it contains all 30 open ones, so the queue clears.
- Still open from the research notes: SigLIP 2 instead of SigLIP for naming objects (12-13; would rebuild the internet
  photo library once); moving 29q/29s before 29o (12-09).

Authorship check (`git log --format='%h %an <%ae> | %cn <%ce> | %s'` on `main` and this branch): all commits by Claude
(noreply@anthropic.com) or Alex (alexg-sketch, merged on GitHub). When you're ready, you can run the notebooks from `main`
after merging.

## 2026-12-11
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72,
#73, #74, #75, #76, #77, #78, #79, #80 and #81.** Merging this one is enough; the others will close automatically.
(#81, the newest, already contained all the others, so today's branch started from it.) `main` already contains
everything the roadmap marked as done up to 29b and the gold-set notebook; the rest (29c-29m, the 11-19 resume fix, the
research notes up to 2026-12-09, and today's 29n) comes in with this PR.

**Done: task 29n, teach the detector partly hidden objects (off by default)**
- Why: in your rooms and in the "partly hidden" videos, objects are often half behind something. In training, nothing
  ever covers part of an object (even pasted objects are placed so they don't overlap), so the model never practises it.
- Now: `python -m claudeknows.detector train ... --hide-p 0.3` paints, in 30% of the training photos, one random patch
  (random noise, or one flat colour) over part of some objects: each object of at least 32 pixels has a 50% chance,
  and the patch covers 10-35% of it (never more than 40%), always fully inside the object's box. Boxes are not
  changed. Objects smaller than 32 pixels (e.g. far keys) are never touched, so the model is never asked to find
  something that was painted away. Training photos only; validation, test and gold photos are never changed.
- New "partly hidden" view in `detector report`: the same test photos with a grey patch over a quarter of every
  object (32+ pixels), placed the same way every run. It prints the score overall and per object, and how much lower
  it is than on the normal photos. `detector compare --change hide` shows it too, per object.
- Spatial notebook: new optional step **6f** (only with `RUN_EXPERIMENTS = True`) trains a copy with `--hide-p 0.3`
  and compares it with step 5's model. Its last line says whether to turn it on: only if the partly hidden view
  clearly improves, validation does not drop and keys do not drop by more than 2 points on the normal photos.
- Learning loop: `retrain --hide-p 0.3` and `colab_retrain_fn(hide_p=0.3)` can use it. It counts as a new recipe only
  when on, so your saved noise floor stays valid while it is off. Old resume files still load, and "Run all again after
  a disconnect" gives the same model as an unbroken run.
- Tests: 14 new (off = exactly today's training; painted pixels only inside boxes of 32+ px, at most 40% of a box, a
  20 px box never touched, boxes/labels unchanged; a background-only photo passes through; save/restore of the random
  draws; the fixed grey view is identical every time; tiny training run, report lines, compare rows, decision rule,
  recipe and retrain flags, notebook step 6f; a disconnect mid-run gives the same final model). All 259 tests pass
  (1 skipped).

**Next**
- 29o (one experiment per Colab session, resumable, with a fair "helped" test), then 29p (stop when Colab gives no
  GPU), 29q, 29r and 29s.

**For Alex to decide**
- Nothing blocking. `RUN_EXPERIMENTS = True` now means five extra trainings (about 4-5 hours), more than a free Colab
  session reliably gives; 29o (next) will spread them over several sessions. Until then, leave it off.
- There are now 26 open pull requests waiting. This one contains all of them, so merging just this one clears the queue.
- Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub"), so
  running the notebooks is fine.

## 2026-12-09
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72,
#73, #74, #75, #76, #77, #78, #79 and #80.** Merging this one is enough; the others will close automatically. (#80,
today's research PR, already contained all the others, so today's branch started from it.) `main` already contains
everything the roadmap marked as done up to 29b and the gold-set notebook; the rest (29c-29l, the 11-19 resume fix,
the research notes up to today, and today's 29m) comes in with this PR.

**Done: task 29m, let the detector practise keys more (off by default)**
- Why: in every round of training each photo is shown once. There are only ~100-150 key photos against ~300 each for
  bottles and shoes, so keys get the fewest lessons. And when objects are pasted into photos (`--composite`), a random
  *box* was picked, so shoes (often 2+ boxes per photo) were pasted most and keys least.
- Now, two switches:
  - `--rfs-thresh 0.5` ("repeat factor sampling", the method detectron2 uses): photos with a rare object are shown up
    to 3 times per round. For each object it works out how many photos contain it; the rarer it is, the more often its
    photos are repeated (never more than 3x, never less than 1x). Each round always has the same number of photos, so
    the learning-rate schedule, the cool-down (29l) and "Run all again after a disconnect" all keep working. It prints
    one line, e.g. "repeat factors: keys in 18% of photos x1.67, water_bottle 40% x1.12, shoes 45% x1.05; epoch 412 ->
    468 photos", and saves it in the model file.
  - `--paste-balance`: when pasting is on, first pick the object (each equally often), then one of its crops. It prints
    how many crops of each object there are. Without `--composite` it does nothing (and says so).
- Spatial notebook: new optional step **6e** (only with `RUN_EXPERIMENTS = True`) trains a copy with both switches and
  compares it with step 5's model, photo by photo and per object (`detector compare --change balance`). Its last line
  says whether to turn it on: only if keys clearly improve, no object drops by more than 2 points and validation does
  not drop. Note: step 5 trains without pasting, so in 6e it is really the repeat sampling that is being tested;
  `--paste-balance` matters once pasting (step 6b) is turned on.
- Learning loop: `retrain --rfs-thresh 0.5 --paste-balance` and `colab_retrain_fn(rfs_thresh=0.5, paste_balance=True)`
  can use it. It counts as a new recipe only when on, so your saved noise floor stays valid while it is off; old resume
  files still load.
- Tests: 12 new (off = exactly today's training; a photo with keys in 1 of 10 photos gets factor 2.24 and every round
  has the same length; the cap of 3; balanced pasting picks keys about half the time from 9 shoe + 1 key crops, and off
  draws exactly as before; a disconnect mid-run gives the same final model; recipe, CLI and decision rules; notebook
  step 6e). All 245 tests pass (1 skipped).

**Next**
- 29n (teach the detector partly hidden objects, off by default), then 29o (one experiment per Colab session) and 29p
  (stop when Colab gives no GPU).

**For Alex to decide**
- Nothing blocking. `RUN_EXPERIMENTS = True` now means four extra trainings (about 3-4 hours), more than a free Colab
  session reliably gives; 29o will spread them over several sessions. Until then, leave it off.
- There are now 25 open pull requests waiting. This one contains all of them, so merging just this one clears the queue.
- Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub"), so
  running the notebooks is fine.

## 2026-12-07
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72,
#73, #74, #75, #76 and #77.** Merging this one is enough; the others will close automatically. (#77, today's research PR,
already contained all the others, so today's branch started from it.) `main` already contains everything the roadmap
marked as done up to 29b and the gold-set notebook; the rest (29c-29k, the 11-19 resume fix, and today's 29l) comes in
with this PR.

**Done: task 29l, an optional "cool-down" that lets the kept model settle (off by default)**
- Why: training keeps the epoch that scored best on the validation photos. Often that epoch is in the middle of
  training, while the model is still taking big learning steps (e.g. best at epoch 5 of 15 = 80% of the starting step
  size), so the model we keep never gets the final "small steps" phase that usually adds the last points of accuracy.
- Now: `python -m claudeknows.detector train ... --cooldown-epochs 2` does this after normal training: if the best
  epoch was still above 10% of the starting step size, it reloads that epoch's weights and trains 2 more epochs with the
  step size shrinking in a straight line to zero. After each of those epochs it checks validation, and keeps the
  "settled" weights only if validation is at least as good; otherwise the best epoch is kept exactly as today. If the
  best epoch was already near the end (small steps), it skips it and costs no time. It prints one line, e.g. "best
  epoch 8 was at 50% of the starting rate; cooled down 2 epochs: validation mAP 61.0% -> 62.3% (kept)", and saves the
  result in the model file.
- Safe with disconnects: the resume file in Drive also saves progress during the cool-down, so "Run all" again
  continues where it stopped. Old resume files still load.
- Learning loop: `retrain --cooldown-epochs 2` and `colab_retrain_fn(cooldown_epochs=2)` can use it. It counts as a new
  recipe only when it is on, so your saved noise floor stays valid while it is off.
- Spatial notebook: new optional step **6d** (only with `RUN_EXPERIMENTS = True`) trains a second model with the
  cool-down and compares it with step 5's model photo by photo. Its last line says whether to turn it on: only if
  validation does not drop AND your footage or the whole test set clearly improves.
- Tests: 9 new (off = exactly today's training; an early best epoch triggers a cool-down whose step size falls in a
  straight line to 0; a best last epoch skips it; no validation skips it; a worse cool-down keeps the best epoch's
  weights; a disconnect in the middle of the cool-down gives the same final model; old resume files load; recipe and
  decision rules). All 233 tests pass (1 skipped).

**Next**
- 29m (let the detector practise keys more, off by default), then 29n, 29o and 29p.

**For Alex to decide**
- Nothing blocking. Step 6d is a third optional experiment, so `RUN_EXPERIMENTS = True` now means about 2.5-3 extra hours of
  training; 29o (one experiment per Colab session) will fix that. Until then you can leave it off.
- Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub"), so
  running the notebooks is fine.

## 2026-12-04
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71, #72,
#73 and #74.** Merging this one is enough; the others will close automatically. (#74, the newest research PR, already
contained all the others, so today's branch started from it.) `main` already contains everything the roadmap marked as
done up to 29b and the gold-set notebook; the rest (29c-29i, the 11-19 resume fix, and today's 29j and 29k) comes in
with this PR.

**Done: task 29j, OWLv2's duplicate boxes are removed on walk frames too**
- Why: OWLv2 often draws two or three overlapping boxes on the same object. For your own videos and the internet photos
  these were already merged, but on walk frames they were not. A second box on a bottle that both "labellers" (your
  model and OWLv2) already agreed on became an extra "only OWLv2 saw it" review question: it used up one of your 20
  questions per walk, kept that frame out of training until answered, and made OWLv2 look less in agreement with your
  model than it really is.
- Now: before the two labellers are compared, OWLv2's overlapping boxes with the same name are merged (the best one is
  kept), exactly as for the training photos. One place in the code, so the learning loop, the `selflabel` command and
  the labeller check all get it. Two different objects far apart, or a different name on the same spot, are never merged.
- You have no labelled walks yet, so nothing needs redoing.
- Tests: 4 new (duplicates on an agreed box ask no question; the lower-scored duplicate is the one dropped; far-apart
  boxes and different names stay; a fake 5-frame walk gives no extra question).

**Done: task 29k, the gold-set notebook asks why a photo is "No"**
- Why: the gold boxes all come from OWLv2, so a plain "No" hid whether OWLv2 drew a wrong box or missed an object
  completely. "Missed keys" is the number that decides whether a lower OWLv2 keys cut-off is worth trying.
- Now the No button is two buttons: **"No: a box is wrong"** and **"No: something has no box"** (if both, click the
  second). Yes is unchanged. Each answer is saved to Drive with the reason, the object folder and the scene. The
  notebook also saves, per folder, how many of your video frames OWLv2 found nothing in. When the gold set is frozen it
  prints per object, e.g. "keys: OWLv2 got 6 of 10 photos fully right; 3 had an object with no box; 1 had a wrong box;
  4 footage frames where it found nothing". The labeller check (29f) already reads this format.
- Only Yes photos ever become gold, as before. Answers saved in the old yes/no format still load.
- Also fixed on the way: freezing would have treated any new-format answer (even a No) as Yes; it now reads the answer
  properly (tested).
- Tests: 5 new (new and old formats load; counts per folder and reason; frames-found-nothing count; frozen gold holds
  only Yes photos; the notebook has both No buttons). All 224 tests pass (1 skipped).

**Next**
- 29l (let the kept model settle at a low learning rate, off by default), then 29m and 29n.

**For Alex to decide**
- Nothing blocking.
- Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub"), so
  running the notebooks is fine. If you have not made the gold set yet, the gold-set notebook now has the two No buttons.

## 2026-12-02
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70, #71 and
#72.** Merging this one is enough; the others will close automatically. (#72 already contained all the others, so today's
branch started from it.) `main` already contains everything the roadmap marked as done up to 29b and the gold-set
notebook; the rest (29c-29g, the 11-19 resume fix, and today's 29h and 29i) comes in with this PR.

**Done: task 29h, a failing notebook step now stops "Run all"**
- Why: in Colab, a line like `!python -m claudeknows ...` that fails only prints an error and the notebook carries on,
  which is why your 11-18 crash only showed up much later, at the save step.
- Now every notebook (spatial, learning loop, gold set, try-it, and the two older classifier notebooks) defines a small
  helper `step(command, what)` in its first code cell. Every download, install, import, auto-box, training, report and
  comparison line uses it. If one fails, the notebook stops right there with e.g. "Step 'train the detector' failed
  (exit code 1), so the notebook stopped here. The lines just above say why. Fix or retry, then Runtime -> Run all
  again." Training still resumes from Drive when you press Run all again.
- Purely informational lines (`git log`, `ffmpeg -version`) stay as they were. Folder names are quoted safely.
- Tests: no notebook has a bare `!python`, `!pip`, `!git clone` or `!git fetch` line left; the helper passes on success
  and stops (naming the step) on failure.

**Done: task 29i, walk frames at full detection size, fairer blur check, sharpest frame per half-second**
- Why: walk-video frames were saved at 256 px (the old classifier size), while every other detection photo is 960 px.
  Small or far keys were only a few pixels wide before OWLv2 and the detector even looked.
- Now:
  - Walk frames are saved at 960 px (never enlarged if the video is smaller). `python -m claudeknows.walks` has
    `--max-side` and `--best-of`.
  - The blur check always looks at a 256 px copy, so "blurry" means the same at any saved size (a big sharp frame
    would otherwise look blurrier than a small one).
  - For each kept frame, 3 neighbouring frames are read and only the sharpest is kept (a moving phone blurs many
    frames). Same number of frames as before (~2 per second), just sharper ones. Also used for your own object videos.
  - Walks imported before this change keep their frames (labels and your answers point to them). The loop summary
    says "walk X: frames stored at 256 px (imported before 2026-11-22)" for each such walk.
  - The saved training-photo snapshot in Drive (task 29d) will be rebuilt once on the next loop run, because the way
    frames are made changed (photo pipeline version 2). Expect that run to take longer (photos re-downloaded and
    auto-boxed once).
  - ffmpeg frames are now read one at a time, so a long 4K walk no longer has to fit in Colab's memory.
- Tests: 7 new (made-up videos, no real footage): big video -> 960 px frames, small video not enlarged; blur score
  the same at any size; a video where only every 3rd frame is sharp keeps only sharp frames; `best_of=1` gives
  byte-identical frames to the old code; old 256 px walks are named in the summary; the snapshot rebuilds.
- Tests for both tasks: 10 new. All 233 tests pass.

**Next**
- 29j (remove OWLv2 duplicate boxes on walk frames, the last one before your first real walk), then 29k, 29l, 29m.

**For Alex to decide**
- Nothing blocking.
- Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub"), so
  running the notebooks is fine.

## 2026-11-30
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67, #68, #69, #70 and #71.**
Merging this one is enough; the others will close automatically. (#71, the newest research PR, already contained all the
others, so today's branch started from it.) `main` already contains everything the roadmap marked as done before #55; the
rest (29c, 29d, 29e, 29f, the 11-19 resume fix, and now 29g) comes in with this PR.

**Done: task 29g, OWLv2 "text + examples" mode** (with the 11-28 research refinement). **Off by default.**
- Why: OWLv2 alone decides which key boxes exist (the internet photos have no key boxes), and today it is asked with one
  sentence ("a bunch of keys"). It can also be shown example pictures. The examples are the boxes you said "yes" to in
  the review questions (the only checked key boxes from your own rooms) plus internet boxes of bottles and shoes from the
  training photos. Gold photos and test photos are never used as examples.
- Three modes: `"text"` (sentence only, exactly as before; checked by a test against the old code), `"mix"` (half
  sentence, half pictures) and `"examples"` (pictures only). Up to 20 examples per object; an object with fewer than 3
  stays text-only and the log says so.
- Picking the right spot in each example photo follows Google's own reference code: among the spots whose box matches
  the example box well, take the one least like the average spot (the others are mostly background). Examples whose box
  OWLv2 cannot match at all are skipped and counted.
- Saved once in Drive (`claudeknows_models/owl_queries.pt`, with the example files, their fingerprints and the model
  name) and reused. It is rebuilt (version + 1) only while an object has fewer than 20 examples and a new example
  exists, e.g. after you answer "yes" to new key questions. The loop summary says e.g. "OWLv2 queries version 2, mode
  mix (keys: 7 examples; ...)" so a change of labeller is never silent.
- How to judge it (report only, never switches by itself):
  - In the labeller check on your gold photos (29f), one row per mode with precision/recall at cut-offs 0.15-0.6, with
    a note that "text" is favoured there (OWLv2 text mode drew the gold boxes).
  - Optional notebook step (`RUN_OWL_COMPARE = True`): the same table on ~120 held-out Open Images *validation* photos
    (never trained on). Small change from the plan: the validation set has only 2 photos labelled "water bottle", so any
    "Bottle" box counts there. Checked here: the downloader fetches validation photos fine.
  - If a mode finds clearly more boxes at similar precision it prints a suggestion; you decide.
- Where: notebook `learning_loop.ipynb` settings `OWL_MODE = "text"` and `RUN_OWL_COMPARE = False`; command line
  `python -m claudeknows.autobox run --owl-mode mix --queries .../owl_queries.pt`; `python -m claudeknows.owlquery
  show|compare`. Code: `owlquery.py` (new), `autobox.load_owl/make_detect/modes_detect`, `loop.owl_queries`,
  `colab_label_fn(owl_mode=...)`, `colab_labeller_fn(owl_mode=...)`, `drift.run_labeller_check(modes_fn=...)`.
- Tests: 18 new, using a tiny randomly made OWLv2 (no download). All 223 tests pass.

**Next**
- 29h (failing notebook steps stop "Run all"), 29i, 29j (all three before your first real walk), then 29k, 29l, 29m.

**For Alex to decide**
- Nothing blocking. Keep `OWL_MODE = "text"` for now: "mix" can only help keys once you have answered some key
  questions after a walk. After that, try one loop run with `OWL_MODE = "mix"` and `RUN_OWL_COMPARE = True` and look at
  the OWLv2 table in the summary.
- Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub"), so
  running the notebooks is fine.

## 2026-11-27
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64, #65, #66, #67 and #68.** Merging this
one is enough; the others will close automatically. (#68, the newest research PR, already contained all the others, so
today's branch started from it.) `main` already contains everything the roadmap marked as done before #55; the rest
(29c, 29d, 29e, the 11-19 resume fix, and now 29f) comes in with this PR.

**Done: task 29f, the "labeller check" on the gold set** (with the 11-25 and 11-26 research refinements)
- Why: the learning loop trusts two "labellers" (the current model and OWLv2). Nobody had measured how good they are on
  your own rooms, especially whether keys are being missed.
- What it reports, per object, on your gold photos:
  - **current model**: precision (how many of its boxes are right) and recall (how many gold boxes it finds), each with a
    95% range;
  - **"both agree"** (the rule that makes training labels), the same two numbers, measured photo by photo before the
    steadiness check.
  - Fewer than 10 gold boxes of an object: it says "too few gold boxes for <object>" instead of numbers.
  - A caveat line: these are measured on photos OWLv2 already got fully right, so real recall in your rooms is probably
    lower.
- **OWLv2 is deliberately NOT scored against the gold boxes**: OWLv2 drew those boxes and you only kept photos it got
  right, so it would always look perfect. Instead it shows **"OWLv2 on your footage"** from your Yes/No clicks in the
  gold-set notebook: per folder, "N of M photos fully right" with a range, plus how many footage frames OWLv2 found
  nothing in (when that information is on disk). If OWLv2 gets fewer than 70% of a folder right it writes a plain
  **suggestion** for you (e.g. "a lower OWLv2 cut-off for keys may find more"). It never changes a setting by itself:
  not the cut-offs, not the agreement rule, not the promotion gate.
- Where you see it: in the learning-loop summary and `drift_report.txt` in Drive, every run once you have a gold set.
  The two labellers only run again when the gold set or the current model changed (saved in Drive
  `claudeknows_models/labeller_check.json`), so normal runs cost no extra time. If the check fails for any reason the
  loop carries on and says "labeller check skipped: <reason>".
- Code: `drift.labeller_check`, `match_gold`, `labeller_lines`, `owl_footage`, `owl_footage_lines`,
  `run_labeller_check`; `loop.colab_labeller_fn`; `run_loop(labeller_fn=...)`; one line in `learning_loop.ipynb`. It
  already reads the richer answer format planned in 29k (Yes / "a box is wrong" / "something has no box") as well as
  today's true/false answers. No new library. 14 new tests; all 205 tests pass.

**Next**
- 29g (OWLv2 "text + examples" queries, off by default), then 29h, 29i, 29j (needed before your first real walk), 29k, 29l.

**For Alex to decide**
- Nothing blocking. Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by
  "GitHub"), so running the notebooks is fine. The labeller check shows up automatically the next time you run the
  learning-loop notebook with a gold set in Drive.

## 2026-11-25
**This includes everything from PRs #55, #57, #58, #59, #60, #61, #62, #63, #64 and #65.** Merging this one is enough;
the others will close automatically. (#65, the newest research PR, already contained all the others, so today's branch
started from it.) `main` already contains everything the roadmap marked as done before #55; the rest (29c, 29d and the
11-19 resume fix) comes in with this PR.

**Done: task 29e, "phone camera" effects for training** (with the 11-24 research refinements)
- Why: walk videos from a phone are blurry when you move, compressed, and grainy in dim rooms. The training photos are
  mostly sharp internet photos, so the model never practised on that kind of picture.
- What it does: with a chosen chance per training photo (`--degrade-p`, e.g. 0.3) it applies ONE of these, picked at
  random: motion blur (a streak 0.5-1.5% of the photo's short side, any direction; 40% of the time), slight focus blur
  (20%), grain/noise (20%) or heavy JPEG compression (20%). The boxes do not move. Only training photos; never
  validation, test or the gold set.
- **It is OFF by default** (`--degrade-p 0`). Nothing changes in any notebook run unless it is turned on.
- How we decide whether to keep it: the spatial notebook has a new optional step **6c**. It trains a second model with
  the effects on and runs `detector compare`, which compares the two photo by photo (the same paired method as before) on
  (1) validation photos, (2) your own footage in the test set and (3) a new "stress test": the test photos again with a
  fixed motion blur. Its last line says plainly whether to turn it on: only if validation does not get worse AND your
  footage or the stress test clearly improves. Every `detector report` now also prints the stress line.
- Built to last: JPEG uses OpenCV (torchvision's JPEG tool is being removed), and all random choices come from the
  transform's own saved random generator, so a training run that resumes after a Colab disconnect continues exactly.
  Older resume files still work.
- If it is ever turned on in the learning loop, it becomes part of the training "recipe", so the noise floor is measured
  again automatically. While it is off, the saved noise floor stays valid.
- Code: `detector.motion_blur`, `jpeg_roundtrip`, `degrade`, `stress_image`, `format_stress`, `compare_checkpoints`,
  `degrade_decision`; `train_transform(degrade_p=...)`, `train_detector(degrade_p=...)`, `--degrade-p`, new
  `detector compare` command; `retrain.recipe_of`. No new library. 20 new tests; all 191 tests pass.

**Review note (2026-11-25):** in `spatial_colab.ipynb` the optional experiments 6b and 6c now run only when
`RUN_EXPERIMENTS = True` (step 5, default `False`). Each is a whole extra training (about 45-60 minutes), and step 8
saves the model to Drive only after them, so with both on by default "Run all" took about three times as long and
a disconnect during an experiment lost the main model. Keep new experiments behind this switch.

**Next:** 29f (how good the two labellers are, measured on the gold set; report only), then 29g, 29h, 29i, 29j.

**Authorship check:** all commits on `main` and on this branch are by Claude or Alex (GitHub web merges as committer).

**For Alex to decide:**
- Optional: next time you run the spatial notebook, step 6c tries the phone-camera effects (it adds one extra
  training, so roughly doubles the time of that run). Tell me if you'd rather skip it for now.
- Still open from 11-23: should 29h (failed notebook steps stop "Run all") and 29i (sharper walk frames) jump ahead of
  29f/29g? Research recommends them before your first real walk. If you say nothing, I keep roadmap order.

## 2026-11-23
**This includes everything from PRs #55, #57, #58, #59, #60, #61 and #62.** Merging this one is enough; the others will
close automatically. (#62, the newest research PR, already contained all the others, so today's branch started from it.)
`main` already contains everything the roadmap marked as done before today.

**Done: task 29d — the original training photos are saved once in Drive and reused** (with the 11-23 research refinement)
- Before: every time the learning loop retrained, Colab rebuilt the ~1,000 original training photos from scratch: streamed
  ~5 GB of Open Images files, downloaded the photos again (a timeout quietly swapped in a different photo) and ran OWLv2
  twice. Slow, and each retrain learned from a slightly different "original" set.
- Now: the first retrain builds them as before and then saves them in Drive `claudeknows_models/training_set/` as ONE file
  (`training_set.tar`, roughly 0.2-0.4 GB) plus `manifest.json` (every file with a checksum, counts per object and source,
  date, code version, and the settings used). Later retrains copy that one file to Colab's disk, check every checksum and
  skip downloading and OWLv2 completely.
- It is rebuilt automatically, with the reason in the loop summary, when:
  - your own photos/videos in `claudeknows_photos/` change (new, removed or changed files; `walks/` does not count),
    e.g. "training photos rebuilt: your own photos/videos changed (1 new, e.g. keys/b.MOV)";
  - any setting for how photos, frames or boxes are made changes (number of photos, frames per second, photo size, blur
    limit, OWLv2 model and thresholds, or `PHOTO_PIPELINE_VERSION`, a number the code bumps when it changes how photos
    are made). An older manifest missing one of these settings counts as changed, so it rebuilds once;
  - a saved file is missing or damaged.
  When reused, the summary says "training photos: snapshot <id> (N photos) reused".
- Safety: the snapshot is written under a temporary name and renamed at the end, so a Colab disconnect never leaves half
  a snapshot. A damaged snapshot never replaces the photos on disk; it just triggers a rebuild.
- Fair comparisons: the snapshot id is now part of the training "recipe", so a new snapshot automatically re-measures the
  noise floor. Each new model version records which snapshot it was trained on (`training_set`). The first loop retrain
  says "the current model was trained on a different set of original photos, so this comparison is not yet like-for-like"
  (true for the model from the spatial notebook).
- Code: `loop.prepare_training_photos` (now with `snapshot_dir`), new `photo_settings`, `footage_list`, `write_snapshot`,
  `restore_snapshot`, `PHOTO_PIPELINE_VERSION`; `retrain.recipe_of / retrain / measure_noise_floor / save_version` take the
  snapshot id. Standard library only. Nothing goes into git. 7 new tests; all 173 tests pass.

**Next:** 29e ("phone camera" blur/noise augmentation), then 29f, 29g, 29h, 29i. Research suggested doing 29h (failed
notebook steps stop "Run all") and 29i (sharper walk frames at full size) before your first real walk; when 29i is done it
will bump `PHOTO_PIPELINE_VERSION` so the snapshot rebuilds once with the better frames.

**Authorship check:** all commits on `main` and on this branch are by Claude or Alex (GitHub web merges as committer).

**For Alex to decide:**
- Should 29h and 29i jump ahead of 29e-29g? Research (11-21, 11-22) recommends them before your first real walk; the
  roadmap order puts them last. If you say nothing, I keep roadmap order.
- Nothing changes in how you run the learning-loop notebook. The first retrain after this will take as long as before
  (it builds and saves the snapshot); later ones start sooner. It uses about 0.2-0.4 GB of your Drive.

## 2026-11-20
**This includes everything from PRs #55, #57 and #58.** Merging this one is enough; the others will close automatically.
Everything the roadmap marks as done is already on `main` (checked).

**Done** (roadmap task 29c, from research 2026-11-16): **one question per object, not one per photo.**
- Before: if only one of the two labellers (say OWLv2) saw a key on the table, and the key was in 6 photos of the walk in
  a row, you got 6 separate "Is this keys?" questions. They used up 6 of your 20 places per walk.
- Now: questions about the same object in neighbouring photos are joined into one. Rule: same object, photos at most 2
  apart in the walk, boxes overlapping (more than 30%), at most 8 photos per question (about 4 seconds of walking) so it
  cannot slide onto a different object. You see one photo (the one where the labeller was surest) with its box, exactly
  as before. "Yes" adds the box to every photo in the group (each photo gets its own box); "no" clears them all.
- The limit of 20 now counts these grouped questions, so the same 20 answers can unlock several times more photos.
  Each walk's log says how much it helped: "N per-frame questions grouped into M questions".
- Spot checks of agreed labels (task 29) are never grouped.
- Risk and guard: one wrong "yes" on a group adds up to 8 wrong boxes. Those boxes are marked `alex-track`, and the
  drift report now shows the "no" rate of grouped questions on its own line, so we can see if they behave differently.
- Code: `selflabel.link_tracks` (new), `label_walk`, `apply_answers`; `drift.answered` counts a grouped answer once.
  8 new tests; 3 older tests now use a moving object so they still test one-question-per-photo cases. All 166 tests pass.
- Older `review.json` files (from walks labelled before today) still work: a question without a group is treated as one
  photo.

**Next:** task 29d (keep the original training photos frozen in Drive and reuse them, so retrains are faster and
fairer), then 29e, 29f, 29g.

**Authorship check:** all commits on `main` and on this branch are by Claude or Alex (GitHub web merges as committer).

**For Alex to decide:** nothing new. When you next run the learning-loop notebook, nothing changes for you except that
there may be fewer questions. Still open from earlier research: fresh gold photos when the wear warning appears,
RF-DETR / DEIMv2, Depth Anything V3 Small, SAM 3 as a third labeller.

## 2026-11-19
**Fix: a broken progress file no longer stops training, and a crash at the end no longer loses a run**
- Alex's run on 11-18 stopped at the save step with "No such file: detector.pt". The real cause was earlier: training
  crashed in its first seconds because `resume_detector.pt` in Drive was empty (left from an earlier cut-off run), and a
  failed `!python` line does not stop Run all, so only the save step showed an error.
- `train_detector` now moves an unreadable resume file aside to `resume_detector.pt.broken` and starts fresh.
- The `train` command deletes the resume file only after `detector.pt` is saved (`keep_resume=True`), so a crash in the
  cut-off step after training can be resumed instantly instead of retraining 60-90 minutes.
- `spatial_colab.ipynb`: step 5 stops with a plain message if no model was made (and says whether Run all will continue
  from saved progress); an older `detector.pt` is moved to `detector_previous.pt` first so it can't be mistaken for a new
  one; step 8 runs from the repo folder and explains a missing model instead of a FileNotFoundError.

## 2026-11-18
**This includes everything from PRs #42, #43, #45, #46, #47, #48, #49, #50, #51, #52 and #53.** Merging this one is enough;
the others will close automatically. It also contains everything already on `main`. Note: tasks 26, 27 and 28 are marked
done in the roadmap but are **not on `main` yet**; this PR brings them in.

**Done** (roadmap tasks 29 and 29b, with the research refinements from 11-12 and 11-15)
- **Spot checks of the automatic labels** (`selflabel.py`): each walk, 3 boxes that both labellers agreed on are picked at
  random (the same 3 every time for the same walk) and put among your yes/no questions. They look exactly like the other
  questions. They never hold a photo back. "No" removes that box from the photo's labels, "yes" keeps it. They count toward
  the limit of 20 questions per walk. Your answers are logged in Drive `claudeknows_models/audit.json`.
  Why: until now nobody ever looked at the labels the two labellers agreed on, so a steady shared mistake (say, both calling
  a thermos a water bottle) would never show up. After about 7 walks there is a first honest estimate of how often the
  automatic labels are wrong.
- **Drift report** (new `claudeknows/drift.py`), added to every loop summary and saved as `drift_report.txt`. It shows:
  - gold-set scores of the current model and each candidate, run by run (`drift_history.json`);
  - for each object, how many spot checks were wrong, with a 95% range. It warns when the automatic labels are clearly
    wrong more than 1 in 20 times, and says "too few checks yet" under 20 checks;
  - the "no" share of the ordinary questions, kept separate (those are the uncertain boxes, not the accepted ones);
  - for each object, how often the detector and OWLv2 agree on a walk. It warns only if the last 3 walks are each 15+
    points below the earlier walks (walks with fewer than 10 boxes of that object are ignored), a hint that new rooms or
    lighting are harder;
  - self-labelled boxes per object in the latest walks. It warns if an object disappears for 3 walks in a row.
  It never blocks anything. The gold-set check is still the only thing that decides on a new model.
- **Keys first when self-labels are capped** (task 29b, `cap_self_share`): when there are more self-labelled walk photos
  than the 30% limit allows, photos with the rarest object (probably keys) are kept first, instead of a random pick that
  would mostly keep shoes and bottles. The summary now says e.g. "self-labelled boxes used: keys 40 of 40, water_bottle 150
  of 300, shoes 150 of 620". Under the limit nothing changes.
- Notebook intro and README mention the spot checks and the drift report.
- 14 new tests (same walk gives the same spot checks, which are always accepted boxes; a "no" removes the box; spot checks
  count toward the limit; the 0-of-20 range is about 0-16%; warning and "too few" rules for spot checks and for agreement;
  per-object agreement counts are saved; gold drop warning; missing object warning; keys kept first under the cap; same
  seed gives the same pick; nothing changes under the limit; the loop shows spot checks and the report). **150 tests pass.**

**Next:** 29c (one question per object instead of one per photo), then 29d (keep the original training photos in Drive),
29e (phone-camera blur/noise augmentation).

**For Alex to decide**
- Authorship check: every commit on `main` and on this branch is by Claude or by you (your web-merges show GitHub as
  committer), so it is fine to run code from it.
- Still open from 11-16: should I add a short "make the gold set" notebook (show candidate photos, you tick the good ones)?
  Without a gold set no new model is ever promoted automatically. Say so in Cowork and I'll do it next, before 29c.
- Still open from research: RF-DETR vs current detector (10-16), Depth Anything V3 Small vs V2 Small (10-19).

## 2026-11-16
**This includes everything from PRs #42, #43, #45, #46, #47, #48, #49 and #50.** Merging this one is enough; the others
will close automatically. It also contains everything already on `main`. Note: tasks 26 (auto-labelling) and 27 (retrain +
quality gate) are marked done in the roadmap but are **not on `main` yet**; this PR brings them in.

**Done** (roadmap task 28, the learning-loop notebook, with the research refinements from 11-06, 11-12 and 11-14)
- New notebook `notebooks/learning_loop.ipynb`: one **Run all** that
  1. turns new videos in Drive `claudeknows_photos/walks/` into photos (task 24),
  2. auto-labels them with the current detector + OWLv2 (task 26),
  3. counts the **new** approved boxes; with fewer than 30 it does **not** retrain and the summary says
     "not enough new data (N boxes); kept current model" (those photos stay for next time),
  4. otherwise downloads/boxes the training photos again (Colab's disk is new every session), retrains one candidate
     and runs the gold-set check from task 27,
  5. writes a plain-language summary to Drive `claudeknows_models/loop_summary.txt` (plus one dated copy per run),
  6. shows the yes/no questions **last**: each one is just the photo, one box and "Is this a water bottle?" (no score,
     no "which labeller saw it", so the answer isn't nudged). Each click is saved to Drive immediately and counts in the
     **next** run; nothing in the run waits for clicks (Colab can't do that during "Run all").
- New `claudeknows/loop.py` does the work (the notebook just calls it). `loop_state.json` in Drive remembers which walk
  photos earlier retrains already used, so "new boxes" really means new. Walk photos and your answers live in Drive
  `claudeknows_models/walk_frames/`, never in GitHub.
- Optional setting `MEANT_TO_COVER` (empty by default): objects every walk should show, e.g. `("keys",)`; then a retrain
  also needs 10 new boxes of each of them.
- **Steadier noise floor** (`retrain.py`, research 11-14): measured with 5 seeds instead of 3, floor = 2.5 x their standard
  deviation instead of max - min. Each seed is saved the moment its training ends, so a Colab disconnect costs one training
  at most and the next run trains only the missing seeds. Until all 5 exist the gate does not promote and says
  "noise floor: 3 of 5 seeds measured". An old 3-seed file is topped up with seeds 3 and 4, not redone. The loop notebook
  measures it automatically the first time it retrains with a gold set.
- 8 new tests (29 new boxes -> no retrain, 30 -> retrain; the loop finishes with no answers; "yes" answers saved after a run
  make those photos count in the next run; nothing new since the last retrain -> skipped; the question view shows no
  score; floor = 2.5 x sd; resume after a stop at seed 2 trains only seeds 3-4; 3-of-5 seeds never promotes; old file
  topped up; notebook check). **137 tests pass.** Also ran the loop end to end on CPU with a tiny made-up walk and a real
  (tiny, untrained) retrain: it labelled, retrained, kept the current model ("not enough evidence") and listed 1 question.

**Next:** task 29 (drift report + spot checks of auto-labels + agreement-rate warning), then 29b (keys not crowded out),
29c (one question per object instead of per photo).

**For Alex to decide**
- Authorship check: every commit on `main` and on this branch is by Claude or by you (your web-merges show GitHub as
  committer), so it is fine to run code from it.
- You can try the loop after merging: film a short walk, put it in Drive `claudeknows_photos/walks/`, open
  `notebooks/learning_loop.ipynb` in Colab with a GPU and press Run all. It needs `claudeknows_models/detector.pt` from the
  spatial notebook. A first walk will probably say "not enough new data" or "kept the current model" - that's expected.
- **No new model will be promoted until there is a gold set** in Drive `claudeknows_models/gold/` (with 5+ different rooms).
  Building it (`python -m claudeknows.gold review` / `build --save-to ...`) is not in any notebook yet. Should I add a short
  "make the gold set" notebook (show candidate photos, you tick the good ones) as the next task, before 29? Say so in Cowork.
- Retraining inside the loop is not resumable after a disconnect yet (the spatial notebook's training is). Fine for now;
  tell me if Colab cuts you off mid-run.
- Still open from research: RF-DETR vs current detector (10-16), Depth Anything V3 Small vs V2 Small (10-19).

## 2026-11-13
**This includes everything from PRs #42, #43, #45 and #46.** Merging this one is enough; the others will close
automatically. It also contains everything already on `main` (including #44, "always test on one of your own videos").
Note: task 26 (auto-labelling, PR #43) is marked done in the roadmap but is **not on `main` yet**; this PR brings it in.

**Done** (roadmap task 27, retrain + quality gate)
- New `claudeknows/retrain.py`. One loop run trains **one** new candidate model and decides whether it replaces the current one.
- **What it trains on:** your original training photos (Open Images + your checked footage) plus self-labelled walk frames
  from task 26, with self-labelled frames capped at 30% (so the original photos are always the majority). Gold photos are
  refused, as before. The validation photos (used to pick the best epoch and the score cut-offs) are original photos only.
- **Fresh start every time:** each candidate starts from the standard pretrained (COCO) weights, not from the current
  model, so the current model's mistakes can't sneak back through its weights. `--init current` exists for a later comparison;
  the choice is saved in each model file.
- **The gate (when a candidate replaces the current model):** both are scored on the gold set, and the difference is
  resampled 5000 times by whole video. It is promoted only if
  (1) it is clearly better overall (the low end of the 95% range is above 0),
  (2) no object may have got worse by more than 2 points,
  (3) the gain is bigger than the "noise floor" (how much the score moves just by changing the random seed), and
  (4) the gold set covers at least 5 different scenes. Otherwise it says why, e.g. "not enough evidence: the gold set shows
  only 3 scenes". A promotion is reported honestly as "at least +X points (middle estimate +Y)".
- **Keeping the gold set honest:** only one candidate may meet the gold set per run (a second one is refused); every look at
  the gold set is logged in `gold_log.json`; the summary prints "gold set used N times since <date>" and, after 20 promotion
  checks, warns that the gold scores are getting optimistic and fresh checked photos would help.
- **Every version kept:** each candidate is saved dated in `claudeknows_models/` (`detector_2026-11-13.pt`, `_2`, ...), and
  `detector.pt` is always a copy of the current model (what the notebooks already load). The `detector.pt` you have from
  before is kept as `detector_original.pt` on the first promotion. **One-line rollback:**
  `python -m claudeknows.retrain rollback --models-dir <Drive>/claudeknows_models`. `... status` lists versions and gold uses.
- **Noise floor:** `python -m claudeknows.retrain noise-floor ...` trains the recipe with 3 seeds once and saves the spread.
  Until it has been measured, nothing is promoted automatically (it says so). Changing the training settings means re-measuring.
- Also: `detector.paired_differences` (per-object paired comparison; `compare_runs` now uses it) and an `init_state`
  option in `train_detector`.
- 9 new tests (identical models not promoted; better overall but worse on one object not promoted; gain below the noise floor
  not promoted; second candidate refused; one log row per check; warning at 20 checks not 19; fresh vs current start;
  versions + rollback; a tiny end-to-end run). **129 tests pass.** Also checked the command line on a tiny made-up dataset
  (first run becomes the current model, second run is kept out because there is no gold set).

**Next:** task 28, the learning-loop notebook: one "Run all" that imports a walk, auto-labels it, retrains + gates, and shows
your yes/no review questions last (answers count next run).

**For Alex to decide**
- Nothing new needed to continue. Nothing to run yet: this is the engine; the notebook that uses it is the next task.
- Before the gate can ever promote a model it needs (a) a gold set with 5+ different places/scenes and (b) one noise-floor
  run (3 short trainings in Colab, part of the task 28 notebook). If your gold set has fewer than 5 scenes, the loop will keep
  the current model and say "not enough evidence"; filming the gold footage in more rooms fixes that.
- Still open from research: RF-DETR vs current detector (10-16), Depth Anything V3 Small vs V2 Small (10-19).

## 2026-11-11
**This includes everything from PR #42** (the only open `claude/*` PR: research 2026-11-11).
Merging this one is enough; #42 will close automatically. `main` is contained in the branch.

**Done** (roadmap task 26, auto-labelling of walk frames)
- New `claudeknows/selflabel.py`. For each walk (the frames made by task 24), two "labellers" look at every frame:
  the current detector and OWLv2. What happens to each box:
  - **Both agree** (same object, boxes overlap, both confident) **and the object is also seen in at least 2 of the
    4 neighbouring frames** -> it becomes a training label.
  - **Agreed but flickers** (only in one frame): if both were very sure (>= 0.6) it becomes a question for you, otherwise dropped.
  - **Only one labeller saw it** (confidently) -> a question for you.
  - Boxes neither labeller was confident about are ignored.
- **No half-labelled frames:** a frame is only used for training when every confident box in it is settled (agreed,
  or answered by you). Otherwise it is held back, so a real object is never taught as "background".
  Frames where nothing was found are not used either.
- **Your review batch:** at most 20 yes/no questions per walk ("is this a shoe?"), the ones the current model disagrees
  with most come first. `python -m claudeknows.selflabel questions <walks folder>` lists them,
  `... answer <walks folder> --yes walk1:3 --no walk1:5` records answers; a "yes" adds the box, a "no" removes it.
  (The buttons for this come with the learning-loop notebook, task 28.)
- **Limit:** `cap_self_share` keeps self-labelled frames at most 30% of a training set; `self_samples` leaves out any gold walk.
- Each walk folder gets `selflabels.json` and `review.json` next to its frames (on Colab/Drive, never committed).
- 11 new tests (fake 5-frame walk: steady box kept, one-frame box dropped; held-back frame becomes usable after a "yes";
  questions sorted and capped at 20); 118 tests pass.

**Notes**
- One change from the research plan: to order the questions, the plan said to use the detector's training loss in
  "train mode". In tests that mostly measured the random background samples the detector picks, so it did not rank a
  wrong box above a right one. Instead the proposed box is fed straight into the detector's box head and scored with
  the same two losses ("is this that object?" + "would you move the box?"). Same idea, deterministic, and the test shows a
  wrong box scoring far higher. It is only used for ordering; nothing is deleted because of it.
- Nothing here needs a GPU except the real OWLv2 run, which happens in Colab (task 28 notebook).

**Next**
- Task 27 (retrain from a fresh start + the honest quality gate on the gold set), then 28 (the one-click notebook).

**For Alex to decide**
- Nothing blocking. There is nothing new for you to run yet: this step gets its notebook in task 28.
  Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges by "GitHub").

## 2026-11-09
**This includes everything from PRs #25-#40** (all open `claude/*` PRs, including research PRs #37, #38 and #40).
Merging this one is enough; the others will close automatically. `main` is contained in the branch.

**Done** (roadmap task 25b, making the gold test set really fixed and really checked)
- **Kept safe in Drive:** `gold copy` logic (`copy_gold`) saves the gold photos plus `gold.json` to a folder you choose (e.g. Drive `claudeknows_models/gold/`) and never overwrites what is already there. `detector train` / `detector report` take `--gold-dir` to read the gold set from that copy, so a new Colab session no longer loses it.
- **A person must check it:** `python -m claudeknows.gold review` makes one picture of candidate photos with their boxes and file names. You say which ones are right; `gold build --confirm <file names>` (or `--confirm-file`) freezes only those, stamped `by="checked"`. Machine-drawn (OWLv2) boxes are refused.
- 107 tests pass (2 new). Nothing is committed from your footage.

**Next**
- Task 26 (auto-labelling walk frames with a review batch), then 27-29.

**For Alex to decide**
- Nothing blocking. Gold set is still not used by any notebook; it needs your first look at the contact sheets.
- Branch note: this session was assigned `claude/practical-babbage-8vd63x`; the work is on `claude/2026-11-09` as the routine requires.

## 2026-11-06
**This includes everything from PRs #25-#38** (all open `claude/*` PRs, including research PRs #37 and #38).
Merging this one is enough; the others will close automatically. The merges had no conflicts and `main`
is contained in the branch.

**Done** (roadmap task 25, the "gold" test set)
- New `claudeknows/gold.py`. The gold set is a fixed list of Alex's own checked photos/frames. Each file
  is stamped with a fingerprint (SHA-256), and the list is saved once to `data/detection/gold.json`
  (git-ignored, so Alex's footage is never committed).
  - `python -m claudeknows.gold build` freezes it (own footage only, up to 60 per folder, plus the
    `distance/` photos). It refuses to overwrite an existing gold set unless `--force`.
  - `python -m claudeknows.gold check` says if any gold file went missing or changed.
  - Training can't touch it: `detector train` removes gold images from the pool before splitting, and
    `train_detector(..., gold=manifest)` stops with an error if any gold image (even a renamed copy)
    is in the training data.
  - `detector report` now also prints a "GOLD SET" section (with score ranges) after the normal test report.
- Tests in `tests/test_gold.py`. Nothing needs a GPU.

**Next**
- Task 26 (auto-labelling walk frames, with the review batch), then 27-29.
- Build the gold set only after Alex has looked at the footage boxes (contact sheets); until then no
  gold file exists and everything works as before.

**For Alex to decide**
- When you're happy with the checked footage, run the gold build once. Until a gold set exists the
  Phase 2 loop can't judge new models.

**Review notes (2026-11-06, Cowork Claude)**
- Fixed: a gold video's OTHER frames could still be trained on (only the exact frozen
  frames were excluded, and frames are re-extracted each Colab session so bytes may
  differ). `is_gold` now keeps the whole video/photo out. Test added.
- Not fixed here, added as task 25b: the gold manifest lives on Colab's temporary disk
  (lost every session), and "checked" currently means OWLv2's machine boxes, not Alex's.
  The gold set is not used by any notebook yet, so nothing is affected today.

## 2026-11-04
**This includes everything from PRs #25, #26, #27, #28, #29, #30, #31, #32, #33, #34 and #35.** Merging this one is enough; the others will close automatically. (Branch started from #35, which already contained all the others; `main` is contained in it.)

**Done** (roadmap task 24, first step of Phase 2)
- Walk import (`claudeknows/walks.py`, `python -m claudeknows.walks <walks folder> <output folder>`): takes every NEW video in `claudeknows_photos/walks/`, turns it into frames (same ~2 per second, blurry ones skipped, iPhone .MOV supported, via the existing frame code), then throws away near-identical frames (e.g. while you stood still) using a "perceptual hash" (a tiny fingerprint of how a picture looks). A `manifest.json` remembers each processed video by its content, so running it again only handles new videos, even if you rename one. A missing or empty `walks/` folder just does nothing.
- 3 new tests (fingerprint similar vs different, duplicate dropping, "processed once"). Footage stays private: nothing is committed.

**Next**
- Task 25 (gold test set), then 26-29.

**For Alex to decide**
- Nothing blocking. The notebook for walks comes with task 28.
- Branch note: today's work is on `claude/practical-babbage-9xejcc` rather than `claude/2026-11-04` (the session was assigned this branch).

## 2026-11-02
**This includes everything from PRs #25, #26, #27, #28, #29, #30, #31, #32, #33 and #34.** Merging this one is enough; the others will close automatically. (`main` is contained in it; no conflicts.)

**Done** (roadmap tasks 23l and 23m)
- 23l - better metres from two guesses: the distance shown is now a blend of the depth model and the object-size estimate in "log space" (default 50/50 = geometric mean, so 1 m and 4 m give 2 m; the constant is `BLEND_W`). The distance check on your tape-measured photos also scores that mix and fits the best blend weight leave-one-out, and tells you plainly when there are fewer than 10 photos (too noisy, keep 0.5). New: when one photo shows 2+ bottles/shoes, the depth model's scale is corrected from them and applied to everything in that photo, so keys get a better number too (flagged `calibrated_by_photo`). Near/far order is untouched.
- 23m - separate score cut-offs per object: OWLv2 auto-boxing now has a cut-off per object (all still at today's 0.3 / 0.4, so nothing changes until we lower keys). After training, the detector picks a cut-off per object on the validation photos (best balance of missed vs. false boxes; objects with fewer than 20 validation boxes keep 0.5), saves it in the model file, and `detect` uses it automatically. The report prints cut-off, precision and recall per object. Older model files still load and use 0.5.
- 98 tests pass (6 new). The zoom/Colab-only parts (real depth models, real training) still need your first real run.

**Next**
- Phase 2 (tasks 24-29) is next; Everything else still waits for your first real spatial-notebook run.

**For Alex to decide**
- Nothing blocking. Once the first real run exists, tell me if keys boxes look lost on the contact sheet and I'll lower the keys cut-off.
- Authorship check: all commits on main and on this branch are by Claude or Alex.

## 2026-10-30
**This includes everything from PRs #25, #26, #27, #28, #29, #30, #31, #32 and #33.** Merging this one is enough; the others will close automatically. (`main` is contained in it; no conflicts.)

**Done** (roadmap tasks 23n and 23o)
- 23n - training that survives a Colab disconnect: after every round the whole training state is saved to a file (written safely, then renamed). If you press "Run all" again after a disconnect, training continues from the last finished round instead of starting over. If the settings changed, it says so and starts fresh; the file is deleted when training finishes. The spatial notebook now keeps this file in Drive `claudeknows_models/resume_detector.pt`. Option: `--resume PATH`. Test: 2 rounds + resume + 2 rounds gives the same weights as 4 straight.
- 23o - faster photo loading: `--workers` (default 2) loads photos in extra processes so the GPU waits less. Each worker gets its own random draws (otherwise the random zooms/pastes would repeat). The notebook prints how long training took, so you can compare with `--workers 0`. Test covers both.
- 92 tests pass (4 new).

**Next**
- 23l (better metres from two guesses), 23m (per-object score cut-offs), then Phase 2.

**For Alex to decide**
- Nothing blocking.
- Authorship check: all commits on main and on this branch are by Claude or Alex (GitHub web-merge committer only for Alex's merges).

## 2026-10-28
**This includes everything from PRs #25, #26, #27, #28, #29, #30 and #31.** Merging this one is enough; the others will close automatically. (`main` is contained in it; no conflicts.)

**Done** (roadmap tasks 23j and 23k)
- 23j - zoomed-window training: new option `--zoom-crop-p` (default 0 = off). With that chance, a training photo is cut down to a window 50-70% of its size that fully contains at least one object, then scaled back up, so objects look in training like they do inside a zoomed tile at test time (`--tta tiles`). Boxes that stay at least 60% inside are kept and clipped. Test: a box inside the window keeps exact shifted coordinates.
- 23k - averaged weights: new option `--ema-decay` (default 0 = off; try 0.995). The training keeps a smoothed average of the weights; that average is what gets scored each round, kept as "best" and saved. Test: decay 0 changes nothing, with 0.9 the weights differ from the plain ones.
- 88 tests pass (4 new). Both are off by default. The "does it help" comparison (`--zoom-crop-p` 0 / 0.25, `--ema-decay` 0 / 0.995, judged with `compare_runs`) needs real training in Colab, so it waits for your first real run.

**Next**
- 23l (better metres) and 23m (per-object score cut-offs), then Phase 2.

**For Alex to decide**
- Nothing blocking.
- Authorship check: all commits on main and on this branch are by Claude or Alex.

## 2026-10-26
**This includes everything from PRs #25, #26, #27, #28 and #29.** Merging this one is enough; the others will close automatically. (`main` is contained in it.)

**Done** (roadmap tasks 23d and 23h)
- 23d - "nothing here" photos: the downloader now also fetches ~120 Open Images photos that people checked contain no bottle, key, keychain or shoe (`python -m claudeknows.detection_data download --negatives 120`; credited in CREDITS.md). Your own `claudeknows_photos/empty/` folder (optional) is picked up too. Training mixes in a fresh random pick of them each round, at most 15% of the photos (`--neg-frac`, 0 turns it off). These photos are never counted as test "positives". The report now has a line "false alarms per background-only photo (score 0.5)" next to the scores. Fixed along the way: tilting/turning a photo with no boxes crashed the augmentation.
- 23h - same-room videos stay together: `scene_groups` merges videos with a similar background (average small thumbnail); the train/test split keeps each scene wholly on one side so two videos of one room can't flatter the scores. It prints which videos were merged; if everything looks like one scene it falls back to the by-video split and says so. The report shows how many different scenes the own-footage test set has.
- 84 tests pass (6 new).

**Next**
- 23j (zoomed-window training), 23k (averaged weights), 23l (better metres), then Phase 2. All still wait for your first real spatial-notebook run for tuning.

**For Alex to decide**
- Nothing blocking. The scene-matching sensitivity (0.08) is a guess; if the printout shows videos from different rooms merged (or the same room not merged), tell me.
- Authorship check: all commits by Claude or Alex (checked below in the PR).

**Fix after review (2026-10-26, Cowork Claude)**
- The background-only photo finder required all five target labels to be checked absent on
  one photo. No Open Images photo has that (at most four), so it found **0** photos. It now
  takes photos with no target present and at least one checked absent, best-checked first
  (most labels checked, then shoe/footwear checked). Real run: 110,725 candidates, 12 of 12
  sampled photos downloaded and looked object-free.

## 2026-10-21 (evening, with Alex)
- Alex merged everything up to PR #21; `main` is up to date and all tests pass.
- **Alex's decision on task 23 (web page): option (a).** Done:
  - `web/spatial.html`: a short page that explains what the spatial model does and links to
    the two notebooks, plus what to film.
  - `notebooks/try_spatial.ipynb`: quick "try it" notebook (a few minutes). It loads a
    detector you already trained (from Drive `claudeknows_models/detector.pt`, or you upload
    the file) and lets you upload photos to see boxes, labels and distances. No training.
  - `notebooks/spatial_colab.ipynb` now saves the trained detector to Drive
    `claudeknows_models/` (a dated copy and `detector.pt`) as well as downloading it.
- The full in-browser version is task 23i, parked until we see real results.

**Next**
- Alex runs the spatial notebook (first real training of the detector). Then 23c/23d/23g/23h,
  and Phase 2.

## 2026-10-21
**This includes everything from PRs #12, #13, #14, #15, #16, #17, #18, #19 and #20.** Merging this
one is enough; the others will close automatically. (They merged into this branch with no
conflicts, and `main` is contained in it.)

**Done** (roadmap tasks 23e and 23f)
- Task 23e - gentler "any angle" training (`claudeknows/detector.py`): random tilts are now
  at most 8 degrees (was 20) because tilted photos make the boxes sloppy. In their place the
  training now sometimes (15%) turns a photo exactly 90 degrees either way, as phone photos
  often are, which keeps boxes exact, and rarely (10%) flips it upside down. Switch them with
  `--rot-degrees` and `--rot90-p`. A test checks a 90-degree turn gives exactly the right box.
  The "try 0 / 8 / 20 degrees and keep the best" comparison needs real training, so it is for
  the Colab run (use the new comparison below to judge it).
- Task 23f - honest score ranges: `bootstrap_ci` re-draws whole videos/photos 1000 times and
  gives a 95% range for the overall and per-object scores; `python -m claudeknows.detector
  report` now prints it next to each score, e.g. "(range 40-70%)". Few videos means a wide
  range. `compare_runs` takes two runs on the same test photos and says "helped", "hurt" or
  "no clear difference"; use it for 23b/23e and later the task 27 quality gate. Tests: ranges
  are wider with 3 videos than 30, and the three verdicts.
- Not done: task 23 still waits on your answer below; 23c, 23d, 23g, 23h are still open.

**Next**
- 23c / 23d (cleaner labels), 23g (test-time augmentation), 23h (scene-aware split), then Phase 2.

**For Alex to decide**
- Task 23 (web page): OK for it to be a simple "how to try it" page linking to the Colab
  notebook (my suggestion), or do you want an in-browser version (much more work)?
- Authorship check: all commits on main and on this branch are by Claude or Alex.

## 2026-10-19
**This run builds on the open PR #14** (which itself includes #12 and the research PR #13), so
merging this one brings in tasks 19-22 too. Nothing from those was on `main` yet.

**Done** (roadmap tasks 23a and 23b)
- Task 23a - better detector training (`claudeknows/detector.py`): the learning rate now
  eases in over the first 200 steps and then eases down; large bumps in learning are
  clipped; the GPU uses half-precision maths (faster, same results; CPU is unchanged).
  15% of the training photos/videos (chosen by video, never by frame) are held back; after
  every epoch the model is scored on them, the best epoch's weights are kept, and training
  stops after 4 epochs with no gain. The real test photos are still untouched until the
  final report. The best epoch and per-epoch scores are saved inside `detector.pt`.
- Task 23b - mixing objects into photos (`claudeknows/composite.py`, off by default;
  `--composite 0.3` turns it on): with 30% chance it pastes 1-3 objects cut from OTHER
  training photos into a photo, with soft edges, never overlapping something already
  there, and adds their boxes. Meant to teach "bottle next to shoes" since most internet
  photos show only one kind of object. Added a step 6b to `notebooks/spatial_colab.ipynb`
  that trains a second detector this way and prints the same report, so the `together/`
  rows can be compared with step 6. Keep it only if it helps there.
- 64 tests pass on CPU (new: `tests/test_composite.py` and more detector tests). Nothing
  was trained for real here (no GPU, pretrained weights blocked), so there are no
  accuracy numbers yet.
- Authorship check: every commit on `main` and on this branch is by Claude
  <noreply@anthropic.com> or alexg-sketch (merges by GitHub), so running the notebook
  is fine.
- Note: I started this run by re-doing tasks 19-20 before noticing PR #12 already had
  them; I threw that duplicate work away, so nothing is doubled.

**Next**
- Task 23 (web page for the spatial model) needs your choice below. After that, Phase 2.
- Open research PRs #15-#17 add more ideas (cleaner labels, honest scores, merging boxes
  from several views); they are not merged into this branch.

**For Alex to decide**
- Task 23: the detector is too big to run comfortably inside a web page. OK to make the
  page a simple "how to try it" page that links to the Colab notebook (my suggestion),
  or do you want me to attempt an in-browser version (much more work, slower)?
- Please merge this PR, then run `notebooks/spatial_colab.ipynb` in Colab with "Run all"
  (about 10 epochs on a GPU) and tell me the numbers in the step 6 and 6b reports.

## 2026-10-16
**This includes everything from PR #12 (tasks 19-20) and PR #13 (research notes).**

**Done** (roadmap tasks 21 and 22)
- Task 21 - `claudeknows/distance.py`: how far away is each found object. No training.
  - Two independent estimates per object: (1) Depth Anything V2 **Small** (the relative
    model gives the near -> far order, the metric-indoor Small model gives rough metres);
    (2) the research idea: the object's known real size (bottle 22 cm, shoe 28 cm, keys
    8 cm) plus the photo's EXIF focal length. The second one only works for photos with
    EXIF (phone photos yes; video frames and downloaded photos no, then the depth model is
    used alone).
  - The number shown is the mean of the two; if they differ by more than 1.5x the output
    says "the two estimates disagree". Keys are always flagged as rough.
  - `python -m claudeknows.distance check` scores both against your tape-measured
    `distance/` photos in plain words: typical error in metres and %, how often the
    near/far order is right, and the error after a scale fix fitted leave-one-out (never
    on the photo being scored; those photos stay test-only).
  - `draw_results` draws boxes with "1. keys ~1.2 m" labels (nearest = 1).
- Task 22 - `notebooks/spatial_colab.ipynb`: one "Run all" notebook: Open Images photos with
  boxes -> your Drive footage (optional) -> OWLv2 auto-boxes + contact sheets -> train
  detector -> report (per object / size / position / video) -> distance check -> upload
  a photo and see boxes + distances -> download `detector.pt`.
- 56 tests pass on CPU (new: `tests/test_distance.py`, a notebook test). Depth models and
  OWLv2 are blocked in the sandbox, so tests use fake depth maps; nothing here has run on
  real models or data yet.
- Authorship check on main and this branch (`git log`): all commits are by Claude
  <noreply@anthropic.com> or alexg-sketch (merges by GitHub), so running the notebook is fine.

**Next**
- Task 23 (web page for the spatial model), and the research tasks 23a (training recipe:
  warm-up, best-epoch pick) and 23b (paste objects into training photos). Phase 2 after that.

**For Alex to decide**
- Please run `notebooks/spatial_colab.ipynb` in Colab (GPU) once; it is the first time the
  detector, OWLv2 and the depth models run for real, so send me the scores and the distance
  report (or let Cowork Claude read the output). It works without your Drive footage, but
  distance can only be checked once `distance/` photos exist.
- Still open from the research PR: try RF-DETR Nano later if the first detector scores on
  your own videos are weak?

## 2026-10-14
**Done** (roadmap tasks 19 and 20)
- Task 19 - `claudeknows/autobox.py`: draws boxes on photos nobody has boxed yet
  (Open Images keys and all of your footage) with OWLv2 using text prompts. Only
  confident boxes are kept (score 0.3 or more, overlapping duplicates merged). In a
  single-object folder only that object's boxes are kept; `together/` keeps all
  three. Photos with nothing confident are marked "rejected" and left out of
  training. `contact_sheet` makes a grid of photos with boxes drawn so you can
  glance over them. OWLv2 downloads in Colab only; tests use a fake detector.
- Task 20 - `claudeknows/detector.py`: Faster R-CNN (MobileNetV3) with a new head
  for water_bottle / keys / shoes. Training augmentation moves the boxes with the
  photo: flips, rotation up to 20 degrees, zoom 0.5x-1.5x, shifts, perspective,
  colour. The report gives mAP@0.5 per object, per source (internet vs your
  footage), by box size in the photo (far/middle/near), by position (centre/edge)
  and per video/photo of yours. `python -m claudeknows.detector train|report`.
- 49 tests pass on CPU (new: `tests/test_autobox_detector.py`, including a tiny
  2-batch training run). Nothing was run against real models or data here:
  pretrained weights and OWLv2 are blocked in the sandbox.
- Authorship check: all commits on main and this branch are by Claude
  <noreply@anthropic.com> or alexg-sketch (merges by GitHub), so running
  notebooks is fine. (No notebook changes yet: task 22 will add the one for this.)

**Next**
- Task 21 (distance with Depth Anything V2 Small), then task 22 (the Colab
  notebook that runs download, auto-box, train, evaluate and distance).

**For Alex to decide**
- Nothing blocking. Rotated boxes come out a bit loose (the box around the
  rotated corners); I kept the 20-degree limit from your notes.

## 2026-10-12 (later, with Alex)
**Alex's decision:** the long-term goal is a robot that walks around, collects
data and retrains itself. Added **Phase 2: phone as the robot's eyes** to
`ROADMAP.md` (tasks 24-29, starting after task 23). Alex films a walk, and the
rest is automatic: frames, labelling (two labellers must agree), retraining,
and a quality check against a fixed, human-checked test set before any new
version replaces the old one. Phases 3 (wheeled robot) and 4 (training on a
schedule) are noted but not planned in detail yet.

## 2026-10-12 (evening, with Alex)
- Alex ran `notebooks/objects_colab.ipynb` in Colab. Result: **95.5% of the
  133 held-out test photos right** after 8 rounds (91.7% after round 1). About
  665 photos in total, which matches internet photos only (keys have far fewer
  than bottles and shoes).
- Added the trained model as `models/objects_mobilenet.pt` (6 MB). It holds
  only the weights, the 3 object names and the accuracy history; no file names
  or personal data.
- Spot check: internet photos of keys, shoes and bottles come out 99-100% sure.
  A cat photo came out "shoes, 62.5%": like the first model, it must always
  pick one of its objects, even when the photo is none of them.

## 2026-10-12
**Done** (roadmap tasks 16 and 18)
- Task 16 - `notebooks/objects_colab.ipynb`: one "Run all" notebook that downloads
  the internet photos, adds your Drive footage if the folders exist (otherwise
  internet only), shows sample photos per object, trains, prints accuracy per
  object and per source, shows the photos it got wrong, lets you upload a photo to
  try, and downloads the model (`objects.pt`).
- Task 18 - `claudeknows/detection_data.py` (whole photos with boxes):
  - `download`: whole Open Images photos (max side 640 px, not crops) with EVERY
    bottle / footwear box in them (tiny boxes under 3% of the photo are ignored),
    saved with a `boxes.json` per object folder, plus credits. Key photos have no
    boxes in Open Images, so they are marked "pending" (task 19 will box them).
  - `import`: your Drive footage, now including `together/` (several objects in
    one shot) and `distance/` (photos named like `keys_1.0m.jpg`, read into
    `distances.json`, **test only, never trained on**). Videos become frames at
    640 px. Missing folders are fine. Everything unboxed stays "pending" and is
    not used for training until task 19 boxes it.
  - Splits are by video/photo, never by frame. `DetectionDataset` hands out
    images + boxes in the format PyTorch detectors expect (a test runs a tiny
    detector on it). `python -m claudeknows.detection_data summary` shows counts.
  - Small supporting change: the frame/photo importers accept a bigger `max_side`.
- All tests pass on CPU (new: `tests/test_detection_data.py`, notebook test).
  Your photos/videos still cannot be committed (`.gitignore` + test).
- Authorship check on main and this branch: all commits are by Claude
  <noreply@anthropic.com> or alexg-sketch (merges by GitHub), so running the
  notebook is fine.
- Not checked against the real internet this time (only the fake-data tests ran).

**Next**
- Task 19: auto-boxing with OWLv2 in Colab for key photos and all of your footage
  (plus a contact sheet to glance over), then task 20 (detector + training).

**For Alex to decide**
- Nothing blocking. Optional: run `objects_colab.ipynb` to see how well the plain
  classifier does on your footage; the spatial work does not wait for it.

## 2026-10-10 (with Alex)
**Alex's decision:** the main priority is now **spatial recognition**: (1) find
where each object is in a photo and box it, (2) say how far away it is, and
(3) recognise objects from any angle or position. Wrote the plan into
`ROADMAP.md` ("Notes from Alex" and tasks 18-23). The classifier notebook
(task 16) is still next, because it tests the photo/video pipeline that the
spatial model reuses. Task 17 is replaced by task 23.

**For Alex**
- Extra things to film (details in `ROADMAP.md`): walk toward/away from each
  object, put it off-centre and partly hidden, film 2-3 objects together in one
  shot (`together/`), and take a few tape-measured distance photos
  (`distance/keys_1.0m.jpg` etc.).

## 2026-10-09
**Done** (roadmap tasks 14 and 15)
- Task 14 - getting the photos:
  - `claudeknows/openimages.py` downloads internet photos for water bottle,
    keys and shoes, crops them to the object's box (bottle boxes / footwear
    boxes; keys use the whole photo), skips the ones that no longer exist
    (404), caps at 300 per object and writes `CREDITS.md`.
  - `claudeknows/frames.py` turns videos into photos: ~2 per second, blurry
    ones skipped, ffmpeg when installed (handles iPhone .MOV/HEVC and phone
    rotation), otherwise OpenCV.
  - `claudeknows/objects.py` imports your folder
    (`claudeknows_photos/water_bottle|keys|shoes`; missing/empty folders are
    fine), combines it with the internet photos, and splits train/test **by
    video**, never by frame. If an object has only one video there is nothing
    to hold out, so all of it is used for training and the report says "no
    test photos" for it.
  - Your photos/videos can never be committed: `claudeknows_photos/`, `data/`
    and video/HEIC files are in `.gitignore`, and a test checks that.
- Task 15 - the model: `claudeknows/transfer.py` + `train_objects.py` use a
  small pretrained network (MobileNetV3-small) with a new last layer for the
  3 objects. Class names are saved inside the checkpoint, so
  `python -m claudeknows.predict` and `python -m claudeknows.evaluate` work with
  it unchanged. Training first trains only the new layer, then fine-tunes all.
  The report gives accuracy per object, per source (internet vs your footage),
  a confusion matrix and the photos it got wrong.
- 33 tests pass on CPU (tiny fake data and a generated mini video).
  The CIFAR-10 model and web page are untouched.
- Authorship check on main and this branch: all commits are by Claude
  <noreply@anthropic.com> or alexg-sketch (merges by GitHub), so running the
  Colab notebook is fine.

**Checked against the real internet:** ran the downloader for real (cap 6 per object, 3 minutes, mostly scanning the huge label files): got 6 photos for each object, credits written. Bottles and keys look right; shoe crops are the weakest (many are blurry close-ups of a foot), so shoes may need a stricter size filter after the first Colab run.

**Next**
- Task 16: Colab notebook for the new objects (download photos, mount Drive
  for your videos, train, show accuracy and mistakes, download the model).
- Task 17: web page for the new model.

**For Alex to decide**
- Nothing blocking. Please don't run anything yet: the notebook for this
  (task 16) comes next run. When it is merged, upload your videos to
  `claudeknows_photos/` in Google Drive (a few videos per object, different
  places and angles; at least 2 videos per object so one can be held out for
  testing).

## 2026-10-07 (with Alex)
**Done**
- Alex ran the Colab notebook: **87.8% accuracy** on the 10,000 CIFAR-10 test
  photos after 20 epochs (61% after epoch 1, 84% after 10, still rising slowly
  at the end).
- Task 12 - added the trained model as `models/cifar10_smallcnn.pt` (1.2 MB).
- Task 13 - web page `web/index.html`: choose a photo (or take one on a phone)
  and it shows the guess, how sure it is, all 10 scores, and the 32x32 image
  the model actually sees. The network runs in plain JavaScript inside the
  page (`web/classifier.js`, batch-norm folded in by
  `claudeknows/export_web.py`), so it needs no server and the photo never
  leaves the device. Tests check the JavaScript gives the same answers as
  PyTorch. A real cat photo comes out "cat, 99.4%".
- Fixed: PRs #2-#4 had been merged into a side branch, not `main`. PR #5 was
  retargeted to `main`, and all PRs now target `main`.

**Noticed**
- A photo of a rocket comes out "ship, 98.4% sure". The model has to pick one
  of its 10 things and can be very confident even when the answer is
  none of them.

**Next**
- Nothing left on the roadmap except the parked decision layer (tasks 7-8).

**Alex's decision:** next, teach it 3 new objects (water bottle, keys, shoes)
using photos from the internet. Checked Google's Open Images: plenty of water
bottles and shoes, but they're often tiny in the photo, so the plan crops to the
object. Keys are thin: only ~100-150 downloadable, often cluttered. Added tasks
14-17 to `ROADMAP.md`. Friday: tasks 14 and 15.

**For Alex to decide**
- Optionally add ~30 of your own photos of your keys to make keys more reliable.

## 2026-10-07
**Done**
- Task 11 - wrote `README.md`: install, train (incl. fake-data smoke run and
  the Colab notebook), evaluate, predict on one image, tests, and layout.
  The "customise actions" part is left out because the decision layer is parked.
- Checked the README commands against the real CLIs; all 12 tests pass on CPU.

**Next**
- All non-parked tasks are now done. Remaining: tasks 7-8 (decision layer, CLI), parked.
- The real CIFAR-10 accuracy is still unknown: it needs a Colab run of
  `notebooks/train_colab.ipynb`.

**Notes**
- PRs #2-#4 were merged into the branch `claude/2026-09-29`, not into `main`,
  because each one was stacked on the previous one. This PR now targets `main`
  directly and includes all of that work, so merging it brings `main` fully up
  to date. From now on every PR targets `main`, so they can be merged in any order.

**For Alex to decide**
- Run the Colab notebook and share the accuracy, or tell me to start the
  decision layer (tasks 7-8) or to try improving the model.

## 2026-10-05
**Done**
- Task 10 - `notebooks/train_colab.ipynb`: Colab notebook that clones the repo,
  installs deps, trains on CIFAR-10 (20 epochs), evaluates, lets you upload an
  image to classify, and downloads `checkpoint.pt`.
- Task 9 - tests already cover model, training step, evaluation and prediction
  (tasks 3-6); added `tests/test_notebook.py` checking the notebook is valid.
  All 12 tests pass on CPU.

**Next**
- Task 11 (README: install, train, predict). Tasks 7-8 stay parked.

**Notes**
- Builds on PR #3 (branch `claude/2026-10-02`), which builds on #2; merge those first.
- The notebook clones `main` by default, so it only works fully once the PRs
  are merged (or change `BRANCH` in the first code cell).

**For Alex to decide**
- Please run the notebook in Colab (GPU) and tell me the accuracy; that tells us
  whether the model needs to be bigger.

## 2026-10-02
**Done**
- Task 5 - `claudeknows/evaluate.py` (`python -m claudeknows.evaluate --checkpoint checkpoint.pt`):
  loads a checkpoint, prints overall accuracy, per-class accuracy and a confusion matrix.
- Task 6 - `claudeknows/predict.py` (`python -m claudeknows.predict IMAGE`):
  classifies one image file (any size, resized to 32x32) and prints the label,
  confidence and top-3 guesses. Also usable from Python via `predict_image`.
- `tests/test_evaluate_predict.py`: 3 new tests; all 11 tests pass on CPU.
  Smoke-ran train + evaluate with fake data.
- Decision layer (tasks 7-8) still parked per Alex's note.

**Next**
- Task 10 (Colab notebook for GPU training) and task 9 (fill any remaining test gaps), then README (11).

**Notes**
- Builds on PR #2 (branch `claude/2026-09-30`, itself on PR #1's work); merge #2 first.
- The real CIFAR-10 accuracy is still unknown: it needs the Colab run.

**For Alex to decide**
- Nothing blocking.

## 2026-09-30 (run 2)
**Done**
- Task 3 - `claudeknows/model.py`: `SmallCNN` (3 double-conv blocks with
  batch-norm, dropout, linear head; ~0.3M params) plus `count_parameters`.
- Task 4 - `claudeknows/train.py`: `python -m claudeknows.train` with
  `--epochs/--lr/--batch-size/--max-batches/--fake/--checkpoint`, GPU
  auto-detect, AdamW + cosine schedule, saves checkpoint (weights + history).
- `tests/test_model_train.py`: shape, param-range and a 2-batch smoke train.
  All 8 tests pass; a fake-data smoke run of the CLI works.
- Decision-layer tasks 7-8 remain parked per Alex's note.

**Next**
- Task 5 (evaluation: per-class accuracy, confusion matrix) and task 6
  (single-image prediction helper).

**Notes**
- Builds on PR #1 (branch `claude/2026-09-29`); merge that first.

## 2026-09-30
**Alex's decision:** for now the goal is just getting the model to understand
what it's looking at. I've recorded that under "Notes from Alex" in
`ROADMAP.md` and parked the decision-layer tasks (7 and 8). The next runs
focus on classification: CNN, training, evaluation, single-image prediction,
and the Colab notebook.

## 2026-09-29
**Done**
- Created `ROADMAP.md` (11 tasks) and this log.
- Task 1 – project setup: `claudeknows/` Python package, `requirements.txt`
  (torch, torchvision, pytest), `pytest.ini`, `.gitignore` (ignores `data/`,
  checkpoints, caches).
- Task 2 – dataset loader (`claudeknows/data.py`):
  - `get_dataloaders(...)` returns CIFAR-10 train/test loaders. Training images
    get random crop + horizontal flip; both splits are normalised with the
    standard CIFAR-10 mean/std.
  - `fake=True` swaps in torchvision's synthetic `FakeData` with the same
    shape (3x32x32, 10 classes), so tests and smoke runs need no download.
  - `CIFAR10_CLASSES` lists the 10 label names (airplane … truck).
  - 5 tests in `tests/test_data.py`, all passing on CPU.

**Notes**
- The CIFAR-10 download server is blocked from Claude's sandbox, so the real
  dataset has not been downloaded here. Tests use the fake mode. The real
  download will happen in the Colab notebook (task 10), where it works normally.

**Next**
- Task 3 (small CNN) and task 4 (training script with a tiny smoke run).

**For Alex to decide**
- What actions should the decision layer pick? Right now the plan is
  CIFAR-10's 10 labels (airplane, automobile, bird, cat, deer, dog, frog,
  horse, ship, truck). If you have a real use case in mind (e.g. "animal ->
  alert, vehicle -> log"), add it under "Notes from Alex" in `ROADMAP.md`.
  Otherwise I'll use a simple placeholder mapping.

## 2026-10-23
**Done** (tasks 23c and 23g; this PR also carries PR #25 and PR #26 - merging this one is enough)
- Task 23c - `python -m claudeknows.autobox fill data/detection`: for photos that already have boxes
  (including Open Images ones), look for the OTHER objects with OWLv2 and add a box (marked
  `owlv2-extra`) only if that object has no box yet, is >= 0.4 confident and does not overlap an
  existing box. Existing boxes are never changed; each photo is checked once. Reason: a bottle photo
  with shoes in the background used to teach the detector that those shoes are "nothing". The
  spatial Colab notebook now runs it right after auto-boxing; contact sheets show the added boxes.
- Task 23g - `detect_tta` in `detector.py` and `python -m claudeknows.detector report --tta flip|tiles`.
  `flip` = photo + mirrored + 1.3x bigger; `tiles` also runs four zoomed-in tiles to catch far-away
  (small) objects. Results are merged with `ensemble-boxes` (added to requirements.txt). The report
  prints the scores with and without it, with the usual confidence ranges. Off by default.
- 5 new tests (fill rules, tiles find a small object at the right place, mirror is exact); 80 pass.

**Next**
- 23d (background-only photos), 23h (scene-aware split), 23j (zoomed-window training).

**Notes**
- Tiles use "max" instead of "average" scores in the merge: otherwise an object seen by one tile
  only would be averaged down below the 0.5 cut-off.
- Whether to KEEP TTA/tiles needs a real trained detector: run the report with and without and
  look at the far-bin numbers.

**For Alex to decide**
- Nothing blocking. When you next run the spatial notebook, it will also run the new "fill" step.
  Authorship check: every commit on main and on this branch is by Claude or Alex (GitHub web-merges
  by "GitHub"), so running the notebook is fine.
