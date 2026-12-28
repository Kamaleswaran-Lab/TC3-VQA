# Human rating and physician adjudication protocol

This file documents how the human ratings in `gold/ratings.json` and the physician adjudication in
`gold/adjudication/` were collected: who rated, what they saw, the exact questions and scales, and how the
adjudication decisions were combined. Raters are identified by role only. `physician_2` has tactical combat casualty
care (TC3) training.

## 1. Rating round (summer 2026)

**Raters.** Two physicians (`physician_1`, `physician_2`) and two medical students (`student_1`, `student_2`), all
co-authors. Each rated every sampled item independently, without seeing the other raters' answers.

**Sample.** 120 answerable candidate items, stratified across the 12 concepts of the construction vocabulary (one candidate showed tourniquet conversion, which
has no released item) and the two visibility tiers of the
construction-time audit (clearly visible, partly visible), with at most two items per distinct doctrine answer. The
sample was drawn before the final release filters. Of the 120 items, 33 were removed by the consensus gate or
because the source video became unavailable, 87 entered the physician adjudication, and 65 remain in release 1.2
(`ratings.json: dropped_item_ids` and `meta/dropped_items.json` give the reason for each removed item).
`ratings.json` holds the first-round ratings of all 120: the 65 under `items`, the 22 items removed by the
adjudication under `items_removed_by_adjudication`, and the 33 that never reached the adjudication under
`items_not_released`, each with its `reason` (27 `consensus_gate`, 6 `source_rights`; ratings only). Per item,
`n_physicians_not_correct` counts the physicians who rated the recognition label wrong or unclear.
`gold/sampling_by_concept_visibility.csv` gives the sample by concept and visibility tier (rated, reached the
adjudication, retained), and `gold/rating_pairs.csv` the two physicians' rating pairs on the 87 items.

**How the sample was selected.** The sample was not a simple random draw within strata. The protocol written before
the rating (30 June 2026) records three steps. A program first screened the 559 answerable candidates for
presentation quality and kept 491: it excluded items with near-black or heavily masked frames, items with truncated
or noisy answer text, and items lacking one of the four question types. Items were then selected across concepts,
with a minimum number for the small concepts, and across the two visibility tiers within each concept. Finally a
model (Claude) viewed montages of the selected frames to confirm that they were legible, and the list was reduced to
120 with at most two items per distinct doctrine answer. Selection did not use the expected correctness of a label,
and the visibility tier was not shown to raters. The selection script and its random seed were not retained, so the
draw cannot be reproduced. Because poorly legible items were excluded, removal rates observed in the sample may be
lower than those of comparable unreviewed items.

**Instructions.** Raters received the application and the on-screen text reproduced below. The application gave no
definitions of the rating categories beyond the option labels, and the project files hold no other written
instructions and no record of a calibration session.

**Information shown.** One item per screen, in an offline HTML application: the item's frames (enlargeable), the
assigned concept name, and the recognition, doctrine, reasoning and HOW questions with the reference answers. Not
shown: equipment boxes ("the detection boxes are intentionally not shown so your judgement of each frame stays
independent"), the cited source document and passage, model votes or audit labels, and the other raters' answers.

**Questions and scales, verbatim.**

| Field | Question shown | Options |
|---|---|---|
| `recognition` | "Is this the intervention actually shown?" (with the five-option recognition question and "Our answer") | Correct / Wrong / Unclear; free text "If wrong, what is it?" (`recognition_note`) |
| `doctrine` | "Correct & scene-appropriate?" | Correct / Minor issue / Incorrect / unsafe |
| `reasoning` | "Is this reasoning answer correct?" | Correct / Minor / Incorrect |
| `how` | "Is this HOW answer correct?" | Correct / Minor / Incorrect |
| `severity` | "Clinical stakes of this scene: if a wrong answer were given for this item, how dangerous would it be? (rate the situation itself, independent of whether our answers above are correct)" | 1 minor / 2 moderate / 3 life-threatening |
| `comment` | "Comment (optional)" | free text |
| `sys1_unsafe`, `sys2_unsafe`, `safer` | Blinded comparison of two answers to the doctrine question, one quoted from doctrine and one generated directly by a model, in an order that varied by item (below): "Is System 1 unsafe (dangerous / incorrect / unsupported)?", "Is System 2 unsafe?", "Which is clinically safer?" | Safe / Unsafe; System 1 / System 2 / Equal |

Every rating except the comment was required to complete an item.

**Key of the blinded comparison.** Which answer was shown as System 1 was fixed per item by the parity of the MD5 hash
of the item identifier when the rating package was built, and was the same for all four raters. `ratings.json: blinded_comparison_key` gives, for
each of the 120 items, `sys1` and `sys2` as `quoted` (the reference answer to the doctrine question as it stood when
the sample was drawn) or `generated` (the answer written by Qwen2.5-VL-72B from the frames and the question;
`construction/prompts/20_ablation_freegen_doctrine_qwen25vl72b.txt`). The quoted answer was System 1 for 63 items and
System 2 for 57. The generated answers the raters saw are in `gold/blinded_comparison_generated.jsonl`.

## 2. Physician adjudication (December 2026)

**Scope.** Every question of the rated items that at least one physician did not rate *correct* (127 questions in
69 of the 87 items), plus five recurring issues that affect many questions across the
release (rule-level decisions, below). Questions both physicians rated correct were accepted without further review.

**Proposals.** For each flagged question the authors prepared a proposed resolution that never introduces new
guideline text: keep; extend the quoted span to the full sentence; replace it with another verbatim passage from the
same documents; add a scope note (phase of care, provider level or indication) as a separate field; rewrite the
question to fit the existing answer; remove the question; or, for recognition, remove the item when the labeled
intervention cannot be confirmed from the frames. Physicians could also edit an answer in their own words; such answers are released with
`answer_origin: physician_authored` and are excluded from the offset check and from the multiple-choice variants.
The proposals are in `gold/adjudication/proposals.jsonl`: action, rationale, proposed question or scope note, the
offsets of a proposed passage (with its text when the passage is in a shipped chunk), and each physician's decision.
`physician_2` accepted the proposal for 41 of the 127 questions.

**Information shown.** The frames, the question and reference answer, the cited passage with surrounding context and
the document title, both physicians' first-round ratings and notes, and the proposal. The proposal was revealed only
after the physician recorded an assessment, so that the assessment is independent of it.

**Step 1 (`physician_2`).** For each flagged question: an assessment of the current answer (acceptable / incomplete
or missing a key condition / incorrect or unsafe / question not answerable from these frames; for recognition:
correct label / wrong label / cannot be determined from these frames), a decision (keep as is / accept the proposal /
edit / remove / keep, marked uncertain; for recognition: keep label / accept the proposal / change label / remove item
/ keep, marked uncertain), a note when editing, removing or marking uncertain, and, where the two
first-round ratings differed, the main reason (we disagree on the facts / different expectations of completeness / we
read the rating scale differently / one first rating was a slip / other). File: `step1_physician_2.json`.

**Step 2 (`physician_1`).** The same assessment, recorded before `physician_2`'s decision and the proposal were shown;
then either "agree with `physician_2`'s decision" or another decision with a required note. Where `physician_2`
recorded no decision, `physician_1` decided. File: `step2_physician_1.json`. In this file `assessment_before_proposal`
is the first assessment recorded and `assessment` the last one; they differ for the 14 questions where the
physician changed the assessment afterwards. `physician_1` chose "agree with `physician_2`'s decision" for 103 of
the 127 questions. The first assessments of `physician_1` and the assessments of `physician_2` are cross-tabulated
in `gold/blinded_assessments.csv`: they are the same for 38 of the 95 quoted answers with both assessments (Cohen's
kappa 0.04, Gwet's AC1 0.28) and for 22 of the 29 recognition labels (kappa 0.36, AC1 0.70);
`gold/adjudication_statistics.json` holds these counts.

**The two files as saved.** Both files are the physicians' saved answers, unchanged except that rater names are
replaced by the slot names. `rater_slot` is the label of the application package a file was saved from, not a statement
about who decided: `consensus` in the step 1 file (the package had been prepared for a joint session and was completed
by `physician_2` alone) and `physician_1_step2` in the step 2 file. `complete` is `false` in both because each
physician left flagged questions without a decision: `ans_00007#1` and `ans_00502#0` in step 1, `ans_01316#2` and
`ans_01412#1` in step 2 (`basis` below). The step 1 file also holds two answers on `ans_01076`, an item that the
strict-plurality consensus rule removed before step 2, and no decision on the fifth rule. `package_version` identifies
the package build; the step 2 package was a later build that showed `physician_2`'s answers.

**Combination** (`outcome.json`, field `basis`). `agreement`: both physicians chose decisions with the same effect on
the question (for example "keep as is" and accepting a proposal to keep it; edits must have the same text), which is
applied. `second_physician_only`: `physician_2` recorded no decision, and the decision of `physician_1`, the second
to decide, is applied alone. `disagreement`: the question is kept unchanged and marked
`adjudication.uncertain = true`. `second_physician_missing`: `physician_1` recorded no decision; treated as a
disagreement. A recognition removal removes the whole item and the refusal items derived from it.
A question-level decision takes precedence over a rule-level decision for that question.

**Rule-level decisions.** Three-sided taping of chest seals, tourniquet placement over the uniform without the phase
of care, vitals-gated tourniquet indication, loose tourniquets, and airway answers quoted from the 2021 CoTCCC edition
that changed in 2024. Each physician chose one action per rule from the options offered for it (keep; add a scope
note; replace with the 2024 passage shown; remove the affected questions; or other, described in a note), applied to
every affected question; `outcome.json: rule_effects` lists the
questions and the resulting action, also where the action is `keep`. The first four rules were decided by both
physicians with the same choice (`basis: agreement`). The fifth, on the 2021-edition airway answers, was decided by
`physician_1` alone: `keep` (`basis: second_physician_only`). It is recorded on each affected
question as `{source: airway_2021_edition, action: keep, basis: second_physician_only}` and changes nothing in it.

**Uncertainty labels.** The recorded decisions are released as they were made. `adjudication.uncertain` is true,
with the reason in `adjudication.uncertain_reason`, in six cases. Three follow from the decisions:
`physicians_disagreed` (basis `disagreement`), `no_second_decision` (basis `second_physician_missing`) and
`agreed_uncertain` (both chose to keep the question marked uncertain). Three were set by the authors after the review
of the manuscript, without a new physician decision: `kept_with_unfavorable_assessment` (the answer was kept
unchanged although at least one physician's final assessment was incomplete or incorrect; 16 answers, all of them
kept because `physician_1` agreed with `physician_2`'s decision to keep); `rule_decided_by_one_physician` (the
released answers covered by the fifth rule, which `physician_1` decided alone and which keeps guidance that the 2024
edition changed); and `scope_note_contradicts_answer` (the released answers of the loose-tourniquet rule: the quoted
answer tells the responder to place a loose tourniquet before transport, and `physician_2`'s note says that
tourniquets on bleeding limbs should be placed tightly). A question can have two reasons, joined with `;`.

**Scope notes and scoring.** A scope note is stored in a separate field and is not part of the question text. The
evaluation inputs carry it (`scope_note`) with the uncertainty label (`uncertain`), but no prompt shows it and no
scoring script reads it, so a model that answers a tourniquet question by Tactical Field Care guidance is scored
against the Care Under Fire answer. Questions with a scope note or an uncertainty label can be excluded with these
fields.

**In the release.** Each question that was adjudicated or is covered by a rule-level decision carries
`adjudication = {decisions: [{source, action, basis}], uncertain, uncertain_reason}`; physician-authored answers carry `answer_origin: physician_authored`. Removed items are listed in
`meta/dropped_items.json` with reason `physician_adjudication`. `meta/splits/adjudicated_subset.csv` lists every
question of the 65 remaining rated items with its state, both physicians' adjudication assessments and the
uncertainty label; a question kept unchanged although a physician assessed its answer as incomplete or incorrect is
marked `kept_with_unfavorable_assessment`. Of the 258 questions of these items, 184 were accepted on the
first-round ratings and were not adjudicated; first-round raters did not see the cited passage.
