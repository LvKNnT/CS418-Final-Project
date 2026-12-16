# Presentation plan: LM46, Sparse Adapter Fusion (SAFM) for continual learning

**Constraints** (from `LM-code_requirements.pdf`, seminar part): at most **20 slides**, including the title and references slides.
Favour pictures, diagrams and tables over text and formulas, and credit every borrowed figure or table.

**Target length:** about 15 minutes of talk plus Q&A, roughly 45–60 s per slide. Slide count: **18**.

**Single message to leave with the audience:** SAFM does save parameters (17% fewer than ACM on our runs). On a short, easy task sequence, though, that saving did not come with higher accuracy, and this matches what the method's design predicts.

Every number below comes from `runs/logs/safm_4task_test.log`, `runs/logs/acm_4task_test.log` and the `rst.json` files of runs 101 (SAFM) and 102 (ACM). Figures marked *(report)* already exist in `latex/` and can be exported as images.

---

## Part A: Motivation and problem (slides 1–5, about 4 min)

| # | Title | Content | Visual | Notes for the speaker |
|---|---|---|---|---|
| 1 | Title | "Sparse Adapter Fusion for Continual Learning: A Small-Scale Replication". Topic LM46, group members, course CS418. | Clean title | — |
| 2 | Why continual learning? | A dialogue assistant gains new domains over time (restaurant → hotel → laptop). Retraining on everything is expensive, and fine-tuning only on the new domain forgets the old ones (catastrophic forgetting). | Cartoon: one model, a timeline of domains, old skills fading | Use the dialogue-assistant story; it is also the data we use. |
| 3 | Problem statement | Input: a stream of tasks T1..TN that arrive one at a time, with no access to old data. Goal: one model that still works on every task seen so far. Constraints: small memory and few added parameters. | Task-stream diagram (report Fig. 1, top half) | State what is out of scope: dissimilar tasks, 14-task sequences, other baselines. |
| 4 | Input / output example | MR `inform_all(type=laptop; batteryrating=standard; family=satellite pro)` → "based on the criteria all laptops with a standard battery rating belong to the satellite pro family". A good output covers every slot and invents none. | Example box (report Fig. 1, bottom half), with slot values highlighted in the output | The audience should understand the task before any method appears. |
| 5 | How we evaluate | BLEU per task, collected in a matrix R[i, j] (model after task i, tested on task j). AVE = mean of the last row. BWT = how much old tasks changed (positive means improved). FWT = zero-shot score on the next task. Parameter count. | A 4×4 matrix sketch with the last row and the diagonal highlighted | Explain BWT carefully; the talk's conclusion relies on it. |

## Part B: Related work and method (slides 6–9, about 4 min)

| # | Title | Content | Visual | Notes for the speaker |
|---|---|---|---|---|
| 6 | Three families of CL methods | Regularisation (EWC), rehearsal (LAMOL pseudo-replay), architectural (adapters: AdapterCL, ACM, SAFM). One line each: idea, strength, weakness. | 3-column comparison table | Keep it to one slide. |
| 7 | Adapters and ACM | A frozen GPT-2 with small adapters in each layer. AdapterCL adds one adapter per task, so parameters grow linearly. ACM chooses per layer: **reuse** an old adapter or add a **new** one. | Diagram: a GPT-2 layer stack with adapter slots, coloured by task | Credit Zhang et al. 2022 if adapting their figure. |
| 8 | SAFM: what it adds | (1) A third choice, the **empty** adapter (no adapter at all), favoured at initialisation (α = 0.11 > β = 0.08). (2) A **layer-wise loss** (cosine similarity of adjacent adapters) during tuning. Two stages: decision (warm-up 3 epochs plus architecture search 3 epochs), then tuning (12 epochs with pseudo-replay). | SAFM Figure 1 (cite Zeng et al. 2026), or a redrawn simplified version | Show the softmax initialisation as a picture with three bars (empty, reuse, new), not as a formula. |
| 9 | Paper's claims | On 14 similar tasks: SAFM 44.55 vs ACM 41.84 average score, with 14.88M vs 25.06M learnable parameters (59%). | Small table copied from paper Table 2, with the source credited | "We set out to test this claim on a smaller scale." |

## Part C: Our setup (slides 10–11, about 2 min)

| # | Title | Content | Visual | Notes for the speaker |
|---|---|---|---|---|
| 10 | Data | L2KD release: E2E (6,000 train / 2,000 test, 1 reference), RNNLG restaurant (6,228 / 1,039), hotel (6,446 / 1,075), laptop (7,944 / 2,649), the last three with 2 references each. Order E2E → rest → hotel → laptop. There is no dev split. | Report Table 1 plus one example per domain | Mention that E2E repeats each MR about 3.4 times with a different single reference; this matters on slide 14. |
| 11 | Experimental design | Same code, seed (777), learning rate, epochs and replay ratio for both methods. ACM = SAFM with the empty option disabled (logit −20), no layer-wise loss, and no forced layer. GPT-2 small on an RTX 4060 8 GB; 8–9 h per run. Our engineering: Windows fixes, a resume-bug fix, and exact-resume checkpointing (verified bit-identical). | Two-column "SAFM vs ACM" switch table | Stress that this is a **controlled** comparison: only SAFM's two additions differ. |

## Part D: Results and analysis (slides 12–16, about 4 min)

| # | Title | Content | Visual | Notes for the speaker |
|---|---|---|---|---|
| 12 | Main result | ACM: AVE 69.19, BWT +2.27, FWT 31.62, 3.58M params. SAFM: AVE 68.11, BWT +0.75, FWT 29.46, **2.98M params (−17%)**. | Report Table 3, plus a 2-bar chart of AVE against parameters | Lead with the honest finding: efficiency is reproduced, the accuracy gain is not. Single seed. |
| 13 | Where the gap comes from | The BLEU matrix: SAFM is better on the newest tasks (hotel +0.37, laptop +1.34) and worse on the oldest (E2E −2.12, restaurant −3.90). SAFM's restaurant score drops 83.33 → 81.17 while it learns laptop; ACM's rises 82.89 → 85.07. | Report Table 2 as a heat-map | Point at the last row, then at restaurant's column. |
| 14 | Where the parameters go | SAFM never places adapters in layers 1–3. New adapters per task: SAFM 6/5/3/6, ACM 12/4/0/8 (ACM gave hotel exactly restaurant's path). Both methods add new adapters mainly in layers 8–12. | Report Fig. 2 (adapter grid), the most important visual of the talk | Interpretation: lower layers are shareable, upper layers are domain-specific. |
| 15 | Qualitative / error analysis | Slot-missing rate per task and method (from `runs/analyze_predictions.py`), with 2–3 example pairs where SAFM and ACM differ (from `runs/logs/case_examples.txt`). | A table of missing-slot rates plus examples with missing values in red | Choose one example where SAFM wins and one where ACM wins. |
| 16 | Why is E2E BLEU low? | E2E is around 22–26 BLEU while RNNLG is 80–85. Each E2E row has 1 reference and the same MR appears with different single references, so even a perfect sentence cannot match them all. | One MR with three different references and one prediction | This shows we understand the metric and are not just reporting numbers. |

## Part E: Wrap-up (slides 17–18, about 1 min)

| # | Title | Content | Visual | Notes for the speaker |
|---|---|---|---|---|
| 17 | Conclusion and future work | Reproduced: parameter saving and positive BWT. Not reproduced: the accuracy gain over ACM, though a single seed cannot rule it out. Next steps: 3–5 seeds and 14-task orders; multi-reference E2E evaluation and slot error rate; an ablation of the layer-wise loss alone; Vietnamese data-to-text with a Vietnamese GPT-2. | 3 checkmarks or crosses, then a bullet list | Tie each future step to an observation on slides 12–16. |
| 18 | References | Zeng et al. 2026 (SAFM); Zhang et al. 2022 (ACM); Sun et al. 2020 (LAMOL); Chuang et al. 2020 (L2KD); Houlsby et al. 2019; Madotto et al. 2021; Novikova et al. 2017; Wen et al. 2015/2016; Radford et al. 2019; Papineni et al. 2002; Dušek et al. 2020. Also the code link. | — | Same list as `latex/references.bib`. |

Slides 19–20 are left free on purpose, as a buffer or backup (for example, the checkpoint verification or the per-epoch loss curves), or simply unused.

---

## Visual assets to prepare

1. **Task-stream + example figure.** Export it from the report (`latex/main.tex`, Fig. 1), or redraw it larger for slides 3–4.
2. **Adapter allocation grid.** Regenerate it with `.conda-safm/python.exe latex/figures/make_adapter_fig.py` and compile it standalone. This is the key slide, so make it full-width.
3. **BLEU heat-map** for slide 13: the 4×4 matrices for both methods, side by side.
4. **AVE against parameters**: a scatter or bar chart with 2 points (ACM and SAFM).
5. **SAFM architecture figure.** Take it from the paper with the source credited, or redraw it.
6. **Example pairs** for slide 15, from `runs/logs/case_examples.txt`.

## Speaker split (suggested, 3 members)

- **Member 1:** slides 1–5 (motivation, problem, evaluation)
- **Member 2:** slides 6–11 (related work, method, setup)
- **Member 3:** slides 12–18 (results, analysis, conclusion)

## Likely questions and short answers

- **Why not use the official ACM code?** So that only SAFM's two components differ; a separate code base would also change data loading, replay and decoding. We state this as a limitation.
- **Is a 1-BLEU gap meaningful?** Not with a single seed. That is why it is the first item of future work.
- **Why only 4 tasks?** One run takes 8–9 hours on an 8 GB laptop GPU, while the paper used an H800 and 14 tasks.
- **Why is BWT positive?** Replay updates every adapter on an old task's path, so old tasks keep training on pseudo-samples, and the tasks are similar.
- **Why did ACM's FWT come out higher?** FWT here is the raw zero-shot score on the next task. ACM's hotel model had more capacity on laptop before training on it (22.96 vs 17.31).
