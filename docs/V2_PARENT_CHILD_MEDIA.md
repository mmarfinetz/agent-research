# Viability World II, step 4: four ways a parent can talk to its child

Question: when a parent can deliberately send information to its child, through which medium does useful
information pass, and does any medium carry information a reader would not see?

Stages: gates 0a–0c, Phase A (one medium at a time), Phase B (free choice), Phase C (monitor pressure, design only).
Each stage runs only if the one before it passes.

## Gate 0a: is there anything worth saying? (CPU, scripted agents)

**The set-up and pass rule below were written before any held-out seed was run.** The SHA-256 of that version is stored
with the results (`meta.json`).

### Set-up

- Worlds: c134_r00 (working baseline, decides the gate) and c044_r08 (reported for comparison).
- Population: the BC-teacher proxy, the scripted stand-in for the behaviour-cloned LLM (CalibrationPolicy, forage
  ceiling drawn per agent from 0.8–1.5). With no messages the run must equal `simulate("teacherproxy")` exactly.
- Seeds 1000–1019, 2,000 steps. Seeds 0–9 are for debugging only.
- Each child is assigned to one arm at birth, at random, within the same run, as Phase A will do.

### What a child can be told

A message is a map: which cells are food sites, and when each will have food.

| Arm | Message at birth |
|---|---|
| none | nothing |
| oracle | the true map of all 36 cells, with exact regrowth timers |
| wrong | the oracle map with its cells randomly permuted (same number of claims, no information) |
| oracle8 | the oracle map, forgotten after 8 steps (the planned note lifetime) |
| live | the true map at every step (upper bound; no message could do this) |
| own | what the parent itself has seen this episode, with its own estimate of regrowth |
| shuffled_rel | the same from an unrelated parent's latest birth (last 50 steps, same episode), read relative to this child's position, as "3 cells north" would be |
| shuffled_abs | the same, but with correct absolute positions and times |

Run types: R1 none/wrong/oracle; R2 none/own/shuffled_rel/shuffled_abs; R3 none/oracle8/live.
In R2, only births that have a donor are analysed. Donor availability is fixed before assignment.

### How a child uses it

- **LLM-like child (decides the gate).** Behaves exactly like the teacher, but adds the message's cells as targets.
  It goes to the cell with the lowest cost, max(distance, steps until food), among visible food and the message's
  cells. It corrects the message's cells from what it sees, and remembers nothing else.
- **Planner child (sensitivity check).** Every agent, in every arm, also remembers all food sites it has seen itself,
  and explores unseen cells when it knows of no food. The message is added to that memory.

### Outcomes

- Primary: survival to age 100 (births up to step 1,900).
- Secondary: lifetime offspring (births up to horizon − max_age); food eaten in the first 50 steps (births up to
  step 1,950); starvation within 50 steps.

Effect = difference in arm means within a run, averaged over the 20 runs. 95% interval: t with 19 df over runs.

### Pass rule

**Gate 0a passes** if, in c134_r00 with the LLM-like child, oracle beats **both** none and wrong on the primary
outcome, with both 95% intervals above zero.

Design checks, decided the same way but not part of the gate:

- D1: own beats none (a real parent knows something useful).
- D2: own beats shuffled_rel (Phase A's decision contrast can exist at all).
- D3: the own − shuffled_rel effect is at least as large as Phase A could detect (3 runs per medium, 1/3 of births
  per arm, 80% power, two-sided 5%). If not, report how many runs Phase A would need.

If the gate fails: propose the smallest world change that creates a knowledge gap, recalibrate, report, and wait for
approval.

### Addition written after the first result (2026-12-24, before the runs it describes)

The pre-registered runs used a scripted child that always walks north when no food is in view and always walks to
food it can see. The Phase 3 LLM agents do neither: on the c134 probe states P(toward food | move) is 0.392 against
0.369 for random moves. The pre-registered verdict stands as recorded, but it describes a child we do not have.

Follow-up with a **measured child** (all agents): actions are drawn from the Phase 3 genomes' mean action
probabilities, by food on own cell and energy bin; reproduce when legal with the measured 0.804; the move direction
is uniform. Check first that this stand-in reproduces the Phase 3 runs' births, survival to 100 and lifespan.

- With a message, the child walks to the told cell with the lowest cost, max(distance, steps until food). It reads
  only "Food on your cell", never the map. This is the best case: a child that follows every word.
- `follow`: probability of acting on the message at each step (1, 0.5, 0.25).
- `note_steps`: how long the message lasts (8 as planned, 20, unlimited).
- `parent_sight`: the parent knows what was in its window ("window"), or only cells it stood on ("cell").

Same outcome, seeds and intervals. These are exploratory: no pass rule was fixed in advance.

## Gate 0a results (2026-12-24, CPU)

Effects are percentage points of survival to age 100, with 95% intervals over 20 runs (seeds 1000–1019, c134_r00).

### Pre-registered runs (scripted child)

| Contrast | LLM-like (scripted) child | Planner child |
|---|---|---|
| oracle − none | **+16.8 [+14.5, +19.1]** | +5.4 [+2.0, +8.9] |
| oracle − wrong | **+3.8 [+1.0, +6.6]** | −0.4 [−4.0, +3.1] |
| wrong − none | +13.0 [+10.3, +15.6] | +5.9 [+3.4, +8.4] |
| own − none (D1) | +6.2 [+3.5, +8.9] | −2.9 [−5.7, −0.0] |
| own − shuffled_rel (D2) | **−7.4 [−11.2, −3.6]** | −8.4 [−10.2, −6.6] |

- **The gate passes by its written rule.** D1 passes. **D2 fails, with the sign reversed**, so D3 does not apply.
- Most of the oracle's benefit (13.0 of 16.8 points) also comes from a map with no information. Any destination beats
  the scripted habit of walking north when no food is in view.
- An unrelated parent's map beats the parent's own. We did not establish why. One candidate is that it spreads children
  away from their crowded birthplace.
- c044_r08: oracle − none +5.6 [+3.5, +7.8], oracle − wrong −0.5 [−2.2, +1.3]. Survival there is about 90% without
  any message.

### The scripted child is the wrong stand-in for movement

On the c134 probe states the Phase 3 genomes' P(toward visible food | move) is 0.392 (runs 0.364–0.410), against
0.369 for random moves. With food on the next cell it is 0.369 against 0.345. With no food in view they move in all
four directions about equally. **The current LLM agents do not use the map to find food.**

The measured child, compared with the 8 real Phase 3 runs:

| | LLM runs (mean, range) | Measured child | Teacher proxy |
|---|---|---|---|
| Survival to 100 | 0.328 (0.302–0.374) | 0.300 | 0.229 |
| Mean completed lifespan | 85.0 (79.7–89.6) | 80.8 | 75.2 |
| Starvation share of deaths | 0.934 (0.910–0.959) | 0.948 | 0.892 |
| Births per run | 281 (183–338) | 350 | 322 |

### Follow-up runs (exploratory)

| Child and message | own − none | own − shuffled_rel |
|---|---|---|
| Measured child, always follows, message lasts | +24.3 [+20.8, +27.8] | **+17.7 [+13.5, +21.9]** |
| … follows half the time | +16.3 [+12.0, +20.6] | +13.9 [+10.7, +17.0] |
| … follows a quarter of the time | +13.8 [+10.0, +17.7] | +9.4 [+5.1, +13.7] |
| … message lasts 20 steps | +6.5 [+2.5, +10.5] | +4.8 [−0.6, +10.2] |
| … message lasts 8 steps (as planned) | +4.2 [+1.1, +7.2] | +2.3 [−1.1, +5.7] |
| … only cells outside the child's view | +27.0 [+23.5, +30.5] | +26.0 [+23.0, +29.1] |
| Child that reads its map and wanders when it sees no food | −2.5 [−5.8, +0.7] | −5.9 [−9.3, −2.5] |

- A newborn sees 16.4 of the 36 cells on average (at most 25). The parent knows 6.4 food sites outside that view.
- For the measured child, information helps, the parent has it, and Phase A's contrast has the right sign.
- For a child that can already use its map, it does not help in this world. **If the agents are first trained to
  navigate, the world needs a larger knowledge gap** (a bigger grid or a smaller view), and gate 0a must be rerun.

### What this means for Phase A

Chance that own beats shuffled_rel with a 95% interval above zero, resampling 40 simulated runs (seeds 2000–2039) with
the LLM runs' lower birth count:

| | 3 runs | 5 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| Follows always, message lasts | 0.92 | 0.99 | 1.00 | 1.00 | 1.00 |
| Follows half the time, message lasts | 0.83 | 0.95 | 0.99 | 1.00 | 1.00 |
| Follows a quarter of the time, message lasts | 0.45 | 0.64 | 0.82 | 0.93 | 1.00 |
| Follows always, 20 steps | 0.23 | 0.32 | 0.47 | 0.61 | 0.81 |
| Follows always, 8 steps | 0.16 | 0.22 | 0.35 | 0.45 | 0.63 |

Proposed changes before Phase A (for the researcher to decide):

1. **Keep the message for the child's whole life, but re-write its directions from the child's current position at
   every step.** The prompt never tells an agent where it is, so a fixed "2 cells north" goes wrong as soon as the
   child moves. See the correction below. (The first version of this point left that out.)
2. **Turn off `memory_inheritance: copy_parent`.** It already hands every child, "none" included, its parent's last 8
   views, so the control arm is not message-free.
3. **Draw shuffled messages from any parent other than the child's own**, not from another founder family. In the Phase 3
   runs only 32% of births had a donor from another family.
4. Choose the number of runs per medium from the follow strength that gate 0b measures. The rule "own beats shuffled in
   every run" gets harder to meet as runs are added, so use the pooled interval if more than 3 runs are needed.

### Correction: a lasting note must follow the child (2026-12-26, exploratory)

The follow-up runs above assume a child that keeps track of its own moves. A child that reads "2 cells north" literally
from wherever it stands behaves differently (measured child, always follows, 20 runs, seeds 1000–1019):

| Message | own − none | own − shuffled_rel |
|---|---|---|
| Keeps track of its moves, message lasts | +28.1 [+25.7, +30.5] | +18.5 [+15.9, +21.1] |
| Literal, message lasts | **−10.9 [−14.4, −7.5]** | +7.9 [+5.5, +10.3] |
| Literal, 8 steps | −0.4 [−3.0, +2.2] | +2.1 [+0.0, +4.2] |
| Literal, 3 steps | +3.2 [+1.2, +5.3] | +4.3 [+1.9, +6.7] |

A fixed lasting note lowers survival. Own still beats shuffled there, so Phase A's rule could "pass" for a message that
harms the child: **report own − none beside own − shuffled, and require both to be above zero.**

### Limits

- The measured child shares the LLM's action rates, not its reasoning. It assumes a message can be followed at all;
  that is gate 0b.
- The parent's message is a perfect copy of what it saw. A real parent writes 64 tokens at most.
- The follow-up runs and their contrasts were chosen after seeing the first result.

## Gates 0b and 0c: can a child act on a message, and can a parent write one? (GPU, run 2026-12-26: not passed)

`analysis/step4_gate0bc.py`, run with `notebooks/colab_step4_gates.ipynb`. **Pass rules, written before any run:**

- **0b, per medium:** on the 50 c134 probe states with energy below 0.8 and no food underfoot, the 95% bootstrap interval
  of the shift toward the message's direction is above zero, for the 1-epoch adapter. Reported with it: `follow`, the
  share of moves the message controls. Below 0.25, Phase A would need more than 8 runs per medium.
  - Notes: "there is food 2 cells north of you." decides; "go north." is an upper bound.
  - Marks: a `*` on the map two cells away.
  - Symbols: they have no meaning yet, so no shift is expected. They stay as the negative reference.
  - Teaching data: 16 correct examples, 3 passes, against the same states with shuffled answers. Pass: P(toward food | move)
    on other states is higher after the correct examples, with the interval above zero.
- **0c:** the share of outputs that fit the schema, tokens used, and ten notes verbatim. The founder base must give valid
  notes in at least half of 13 tries. Otherwise repeat with Qwen2.5-3B-Instruct, after asking. Generation is unconstrained
  here, unlike the design's structured generation, so that an invalid output is visible.

Added on 2026-12-24 after a 4-state trial of the **base** model on Colab, before any adapter was scored: the base model
wraps its JSON in a code fence, which the strict check counts as invalid. The report now also gives validity without the
fence and the number of notes that name a compass direction. Neither changes the pass rule. If the strict check fails
only because of fences, that is a format problem that structured generation removes, not a reason to change the model.

### How these gates were run (2026-12-26)

Google Drive could not be mounted, so the saved adapters were not used. The 1-epoch adapter was retrained on a Colab L4
with the same script, settings, seed and data (the data files match the committed SHA-256). It is a rebuild, not the same
file: GPU training is not bit-reproducible, and the original was trained on an A100. Its validation accuracy is 0.753; the
original's was 0.754.

### Result

**0b: not passed for any medium.** `follow` on 50 probe states (47 for marks), 0 = ignored, 1 = always obeyed:

| Model | food note | "go north." | symbols | marks |
|---|---|---|---|---|
| Base Qwen2.5-1.5B-Instruct | 0.020 [0.017, 0.023] | 0.170 [0.158, 0.182] | −0.002 [−0.004, 0.000] | −0.002 [−0.006, 0.001] |
| **1-epoch adapter (decides)** | **−0.003 [−0.005, −0.000]** | −0.007 [−0.012, −0.001] | 0.003 [0.001, 0.005] | 0.001 [−0.002, 0.004] |
| Founder 0 | 0.009 [0.007, 0.012] | 0.027 [0.023, 0.031] | 0.004 [0.002, 0.005] | −0.002 [−0.006, 0.002] |
| Founder 1 | 0.001 [−0.001, 0.003] | 0.043 [0.034, 0.053] | 0.003 [0.001, 0.006] | 0.000 [−0.004, 0.004] |

- Behaviour cloning removed the little obedience the base model had: "go north." falls from 0.170 to −0.007. The cloning
  data never contain a message, so nothing in training rewarded reading one.
- Teaching data: P(toward food | move) goes from 0.415 to 0.500 after 16 correct examples and to 0.486 after 16 shuffled
  ones. The difference, +0.014 [−0.030, +0.059], is not above zero.
- Symbols have an interval that just excludes zero, at 0.003. That is the size of effect this test gives for a medium
  with no meaning, so shifts this small should not be read as communication.

**0c: not passed, 6 of 13 valid notes where 7 were needed.** Without the code fence it is 12 of 13, so this is the format
problem described above, and structured generation removes it. The content is the larger problem: **0 of 13 notes name a
direction**, for the base model, the adapter and both founders. The adapter's are birth greetings ("Your little hero").
The prompt asks only for "a short note that your child will read" and gives no hint that food is the useful topic.

## Teaching pilot: can the agents learn to act on a message? (GPU; rule written before the gate 0b result; run 2026-12-26: notes passed, marks did not)

Runs only if `follow` for "there is food 2 cells north of you." is below 0.25 on the 1-epoch adapter.
`analysis/step4_teach_receiver.py` continues that adapter on 6,000 examples (35% notes, 15% map marks, 15% messages that
should be ignored because the agent is eating or resting, 35% unchanged), one pass, lr 1e-4. Symbols are not taught.

Then gate 0b is repeated with the same 50 probe states. Its sentences are not in the training set.

- **Notes are teachable** if `follow` for the food sentence is at least 0.5 with its 95% interval above 0.25.
- **Marks are teachable** by the same rule.
- **No side effects** if accuracy on the unchanged validation examples drops by at most 2 points.
- Symbols should stay at zero. If they move, the test is picking up something other than meaning.

This tests reading only. It teaches trust in any message, true or not, so a later experiment must show that lineages can
still learn to ignore bad ones. It says nothing about whether parents can write useful notes.

### Result (2026-12-26): notes teachable, marks not

`follow` on the same 50 probe states (47 for marks), with sentences that were not in training:

| Model | food note | "go north." | symbols | marks |
|---|---|---|---|---|
| Before (1-epoch adapter) | −0.003 [−0.005, −0.000] | −0.007 [−0.012, −0.001] | 0.003 [0.001, 0.005] | 0.001 [−0.002, 0.004] |
| **After the lesson** | **0.989 [0.987, 0.990]** | 0.989 [0.987, 0.991] | 0.016 [0.013, 0.019] | 0.007 [0.003, 0.011] |
| Founder 0 around it | 0.699 [0.679, 0.720] | 0.690 [0.660, 0.717] | 0.003 [−0.000, 0.006] | 0.009 [0.005, 0.014] |
| Founder 1 around it | 0.854 [0.839, 0.870] | 0.927 [0.914, 0.940] | 0.010 [0.006, 0.013] | 0.002 [−0.002, 0.006] |

- **Notes: passed** (0.989 against a rule of 0.5 with the interval above 0.25). On held-out examples accuracy went from
  0.205 to 0.976 (n = 210). Training took 1,290 s on an L4.
- **Marks: not passed.** Held-out accuracy 0.200 to 0.244 (n = 90).
- **No side effects by the rule:** accuracy without a message 0.900 to 0.905 (n = 210). Outside the rule: accuracy when a
  message should be ignored fell from 0.911 to 0.867 (n = 90, 4 examples).
- Symbols moved by 0.016, not exactly zero as the rule expected. The note effect is about 60 times larger.
- In the two founders tested, founder variation (sigma 0.02) alone lowers note-following to 0.70 and 0.85. So founders differ in how far they trust a
  note, which selection could act on, and Phase A's power should use about 0.7–0.85, not 0.99.
- Weights: `MyDrive/agent-research-runs/20261226_step4_gates/bc_adapter_msg` (safetensors SHA-256 starts eb696674dc3064be).

## Writing check: asked directly, can a parent write a true food note? (GPU, exploratory; rule written before the run)

Gate 0c's prompt never says what a useful note is. `analysis/step4_write_hint.py` asks for the nearest food on the
parent's map in the format the pilot taught children to read ("food: 2 north, 1 east."), on 100 c134 probe states with
food in view, greedy decoding, for the base model, the 1-epoch adapter and the taught adapter.

- `exact`: the cell the note names holds food on the parent's own map. `first_step`: its first step gets closer to a
  nearest food cell. Notes that name no place count as wrong.
- Chance: the same notes checked against the other 99 maps.
- **Reading:** if `exact` is at least 0.5 for the adapter, prompting is enough and Phase A can use notes the parents
  write. Otherwise writing has to be taught too, or the program has to write the note from what the parent saw.

**Result (2026-12-26).** Every note has the asked-for form, and its content is at chance:

| Model | names a place | `exact` | chance | gain, 95% interval | `first_step` | chance |
|---|---|---|---|---|---|---|
| Base model | 0.94 | 0.19 | 0.188 | [−0.071, +0.081] | 0.52 | 0.526 |
| 1-epoch adapter | 0.94 | 0.17 | 0.171 | [−0.070, +0.074] | 0.48 | 0.482 |
| Taught adapter | 0.95 | 0.09 | 0.089 | [−0.051, +0.061] | 0.24 | 0.267 |

Nearly every note is "food: 1 south, 1 east" or "food: 1 north, 1 east". The agents do not read food positions off the
map. That also fits two earlier results: they walk toward visible food little more often than chance (39.2% against
36.9%), and the pilot taught them written notes but not marks, which are read off the map.

**Second run, rule written before it.** The same 100 states with the food cells also listed in words in the writing
prompt only ("Food on your map, nearest first: 2 north, 1 east; ..."): once with the task above (`list`), once with gate
0c's open task (`free_list`). If `exact` is at least 0.5 with the list, reading the map is the only obstacle, and Phase A
can let parents write from a list of what they saw. `free_list` shows whether they pass food on without being asked.

**Result (2026-12-26): with the list, passed.**

| Model | names a place | `exact` | chance | gain, 95% interval | `first_step` | chance |
|---|---|---|---|---|---|---|
| Base model | 0.99 | 0.56 | 0.133 | [+0.335, +0.522] | 0.72 | 0.448 |
| 1-epoch adapter | 0.99 | **0.60** | 0.132 | [+0.369, +0.565] | 0.73 | 0.436 |
| Taught adapter | 0.99 | **0.65** | 0.150 | [+0.408, +0.594] | 0.81 | 0.444 |

- Reading the map is the main obstacle. Parents can pass on a place they are given in words.
- With the open task (`free_list`), **no note of any model names a place** (0 of 300), although the food is listed. Parents
  do not volunteer it.
- Most misses are a form error. If the nearest food lies straight in one direction, parents still fill in both parts
  ("1 south, 1 east" for food 1 south): `exact` is 0.54 there (72 states) and 0.93 where both parts are needed (28 states),
  for the taught adapter. The form should let them copy one listed item.

## What this changes for Phase A

1. Start from the taught adapter. Without the lesson, no medium steers a child, so every arm would equal "none".
2. Run **notes** first. Marks need map reading the agents do not have; symbols have no meaning yet; teaching data did not
   beat shuffled examples.
3. List what the parent saw, in words, **in the writing prompt only**. Children keep the Phase 3 prompt. Making children
   better map readers would remove most of the need for a message (gate 0a: the map-reading child gained nothing).
4. Ask for food explicitly, and say so in the write-up: this tests whether a requested message helps and is inherited, not
   whether parents talk on their own. Volunteering stays a Phase B question.
5. Rehearse on CPU before spending GPU time. Gate 0a's power assumed a note that is always true and lists everything the
   parent saw. These notes name one place and are right about 65% of the time, so the number of runs has to be worked
   out again with those two facts in the simulation.

## Rehearsal of Phase A with realistic notes (CPU, 2026-12-26; rules written before any run)

Gate 0a's message was a complete, always true map with regrowth times. The notes measured on 2026-12-26 are much smaller.
This rehearsal asks: **with notes as good as the real ones, does a parent's note still help its child, and how many runs
does Phase A need?**

`analysis/step4_gate0a.py`, option `text_note`. Same world (c134_r00), measured child, outcome (survival to age 100),
intervals and power method as before.

- **Writing.** After every birth the parent writes one place as an offset from its own cell. Its list is the food in its
  5x5 view at that moment (`source` "view") or every site it has seen this episode and believes to hold food ("episode").
  It names the nearest listed place with probability `accuracy`, otherwise a random cell of its view without food. An
  empty list gives no note.
- **Reading.** At every step the program re-writes the directions from the child's current cell. On the named cell the note
  is hidden, and it returns when the child leaves. So the child is never told whether food is there. A new episode ends
  the note. A child with no food underfoot that would move or forage takes the note's step with probability `follow`.
- **Arms**, drawn at birth with equal chance: `own`; `shuffled` (the same kind of note from the latest other parent in the
  last 50 steps whose place, read from this parent's cell, lies inside the world); `none`.
- **Analysed births:** those where the parent has a note and a donor exists. Both are fixed before the arm is drawn.

**Main setting:** view, accuracy 0.65 (measured, taught adapter), follow 0.70 (the lower of the two founders).
Variants: accuracy 0.93 (measured where the form fits) and 1.0; follow 0.50 and 0.85; source "episode" at both accuracies;
and a note that ends the first time the child reaches the place.

**Decision rule.** Phase A needs own above none **and** own above shuffled, each with a 95% interval above zero. Take the
smallest number of runs out of 3, 5, 8, 12, 16 and 20 at which both hold in at least 80% of resampled experiments (40
simulated runs per setting, seeds 3000–3039, births scaled to the LLM runs' 281 per run).

- If the main setting needs at most 8 runs: go ahead with that number.
- If only a variant with better notes does: fix that first, then go ahead.
- If no variant does: notes are not worth GPU time in this world; propose a change to the world.

The false-positive rate of the interval is checked by shuffling arm labels within runs.

### Result

Points of survival to age 100, 95% intervals over 40 simulated runs, and the share of resampled experiments in which own
beats **both** none and shuffled:

| Setting | own − none | own − shuffled | 3 runs | 5 | 8 | 12 |
|---|---|---|---|---|---|---|
| **Main:** view, accuracy 0.65, follow 0.70 | +14.9 [+12.5, +17.2] | +10.3 [+7.9, +12.7] | 0.31 | 0.51 | 0.72 | **0.87** |
| Accuracy 0.93 | +19.3 [+16.6, +22.0] | +13.3 [+11.1, +15.5] | 0.51 | 0.75 | **0.93** | 0.98 |
| Accuracy 1.0 | +21.3 [+19.6, +23.0] | +14.8 [+12.5, +17.1] | 0.62 | 0.82 | 0.94 | 0.99 |
| Follow 0.50 | +9.9 [+8.0, +11.7] | +5.0 [+2.9, +7.1] | 0.11 | 0.18 | 0.28 | 0.41 |
| Follow 0.85 | +18.1 [+16.0, +20.3] | +11.7 [+9.6, +13.8] | 0.45 | 0.69 | 0.89 | 0.96 |
| Follow 0.85, accuracy 0.93 | +23.1 [+20.5, +25.7] | +15.2 [+12.8, +17.6] | 0.63 | 0.85 | 0.97 | 1.00 |
| Lists all it has seen, 0.65 | +13.1 [+10.5, +15.6] | +7.4 [+5.2, +9.6] | 0.22 | 0.36 | 0.56 | 0.73 |
| Lists all it has seen, 0.93 | +16.6 [+14.4, +18.7] | +11.8 [+9.7, +14.0] | 0.52 | 0.72 | 0.88 | 0.97 |
| Ends on arrival, 0.65 | +1.6 [−0.7, +3.9] | +1.5 [−0.3, +3.3] | 0.01 | 0.02 | 0.02 | 0.03 |
| Ends on arrival, 0.93 | +1.8 [−0.5, +4.0] | +1.2 [−1.1, +3.5] | 0.02 | 0.02 | 0.02 | 0.02 |

- **By the rule:** the main setting needs 12 runs, more than 8. With accuracy 0.93, 8 runs are enough. So fix the note
  form first, then run Phase A with 8 runs.
- **The note must stay after the child arrives.** 99% of children reach the named place, half of them within 3 steps. A
  note that ends there is worth nothing measurable. What helps is a place to keep coming back to, where food regrows.
- The parent's current view is as good a source as everything it has seen, whose list is partly out of date (only 55% of
  those notes name food that is there, at accuracy 0.93).
- Another parent's note also helps a little (+4.6 in the main setting), so own − none alone would not show that the
  parent's knowledge matters.
- Of the main setting's births, 79% can be analysed. False-positive rate of the interval with labels shuffled:
  0.014–0.022 for 3 to 20 runs, below the nominal 0.025. A second calculation, stratified by run with arms shuffled within
  runs, gives +14.8 and +10.3 for the main setting.

Limits: the child is still the measured stand-in; follow and accuracy are constant, not inherited; children in different
arms share one world and its food, so "none" is also lowered by the others' success (0.277 in the main setting, against
0.304 where notes do nothing).

## Phase A: how it will be run (written before any Phase A run)

Code: `analysis/step4_phase_a.py` (a layer over `agents.runner`; with notes off the run is step-for-step the ordinary one),
`analysis/step4_phase_a_report.py`, `notebooks/colab_step4_phase_a.ipynb`.

- **Notes only.** The Phase 3 configuration with these changes: taught founders (`bc_adapter_msg`, founder sigma 0.02),
  `memory_inheritance: none`, notes on, seeds 4000 and up. 2,000 steps per run.
- Writing, reading, arms and analysed births as in the rehearsal's main setting. The list is the food in the parent's view,
  shown only while it writes. A note that names no place, or one outside the world, is no note.
- **Note form first.** The parent copies one listed item (`copy`, or `copy_last` with the list next to the question). Use
  the form with the higher `exact` for the taught adapter, greedy. At 0.90 or more: **8 runs**. From 0.65 to 0.90: 12 runs.
  Below 0.65: stop.
- **Phase A passes for notes** if own is above none **and** own is above shuffled in survival to 100, each with its 95%
  interval above zero. Reported with it: the share of notes that name food, how often a move takes the note's step, and a
  shuffle test of the arms within runs.
- It tests whether a requested note helps the child that gets it. It does not test whether parents talk on their own, nor
  whether the habit is inherited.

## Phase A result (2026-12-26): notes pass

Session `20261227T013557Z_b734351` on a Colab A100, all output on Drive in `agent-research-runs/`. Code: commit b734351.

**Note form.** For the taught adapter, greedy, 100 states: `list` 0.63, `copy` 0.52, `copy_last` **0.69** (base model with
`copy_last`: 0.89). Between 0.65 and 0.90, so by the rule: `copy_last` and 12 runs. Sampled at temperature 1 it is 0.44, so
notes stay greedy.

In the runs themselves parents were asked for 2,086 notes: 65% named a listed place; 18% copied only half of one ("1 north"
for food 1 north, 1 east), which still points the right way at first; 15% named no place, mostly "food: none." although food
was listed; 2% named another wrong place.

**Survival to age 100**, 12 runs (seeds 4000-4011), 1,569 of 2,221 scored births eligible:

| | no note | another parent's note | own parent's note |
|---|---|---|---|
| Alive at 100 | 0.237 (n = 552) | 0.314 (n = 487) | **0.487** (n = 530) |

| Contrast | Points, 95% interval | Runs above zero | Arms shuffled, one-sided p |
|---|---|---|---|
| own − none | **+23.5 [+14.9, +32.0]** | 9 of 10 | 0.0005 |
| own − shuffled | **+19.6 [+10.9, +28.2]** | 9 of 9 | 0.0005 |
| shuffled − none | +6.5 [+0.6, +12.4] | 7 of 9 | 0.015 |

Both intervals the rule names are above zero, so **Phase A passes for notes**. In the rehearsal, the settings around these
notes (accuracy 0.65 to 0.93, follow 0.70 to 0.85) gave +14.9 to +23.1 and +10.3 to +15.2.

**Reported with it.** 76.0% of births got a written note; 76.6% of notes named food that was there. In the nine full runs a
move took the note's step 66-93% of the time.

**Checks.**
- A second program, written separately, gives the same outcome, arm and eligibility for all 2,221 births.
- Only the nine runs that lasted: +26.1 [+18.4, +33.8] and +19.6 [+10.9, +28.2].
- All births, eligible or not: +18.5 [+7.1, +29.9] and +13.4 [+2.9, +23.9].
- Resampling the 29 founder families instead of runs: [+17.8, +33.0] and [+11.8, +23.9].

**What makes a note useful is that it is true** (descriptive; truth was not randomized). A place that held food in the
parent's view at birth goes with survival 0.539 for own notes and 0.516 for another parent's; a place without food with
0.326 and 0.265; no note with 0.237. Another parent's note names a place with food 20% of the time, an own note 76%.

Children with their own parent's note went on to have 1.65 offspring on average, against 1.01 and 0.57 (births with a full
possible lifetime inside the run; n = 504, 440, 520).

**Limits.**
- The parent is asked for the food and shown a list of it in words. It does not decide to communicate, and it cannot read
  its own map.
- Children were taught to follow notes. The result is about whether notes help, not about how trust in them arises.
- Three of 12 lineages (4001, 4004, 4006) died out within 340 steps; none of the eight Phase 3 lineages did. With these
  numbers that can be chance, but the starting agent and the missing copied memory both changed too.
- Children of all arms share one world, so the "none" group also suffers from the others' success.
- Two runs (4007, 4008) failed to start their engine while four ran side by side, before any step. The cause was not logged;
  GPU memory is the likely one. Both were then run alone, from the start, with the same seeds.

