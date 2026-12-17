# Presentation plan: LM46, Sparse Adapter Fusion (SAFM) for continual learning

This plan follows the group's outline: **Intro → Literature → Dataset → Method → Eval results → Discussion**.

**Constraints** (`LM-code_requirements.pdf`):
- At most **20 slides**, including the title and references slides.
- Use pictures, diagrams and tables rather than formulas and text.
- Credit every borrowed figure or table.

**Plan:** 20 slides, at the limit, about 15 minutes plus Q&A.

**Message to leave the audience with:** SAFM reuses adapters, and can skip them entirely, to save parameters. In our replication it did not beat ACM: the official ACM code reused even more aggressively, ending with 30% fewer parameters than SAFM and 0.8 BLEU higher. But BLEU hides real differences: both ACM runs, which share one adapter path between restaurant and hotel, talk about a *hotel* in about 2.5% of restaurant outputs, while SAFM almost never does.

**Naming used on the slides:** **ACM** = the official ACM code (run 103); **ACM-re** = ACM rebuilt inside the SAFM code with SAFM's two additions switched off (run 102), the controlled comparison.

## Where the numbers come from
- Our runs: `runs/logs/{safm,acm}_4task_test.log` and the `rst.json` files of runs 101 (SAFM) and 102 (ACM-re); `runs/logs/acm_official_4task_test.log` and the `metrics.json` files under `runs/models_acm_official` for run 103 (official ACM).
- Error analysis: `runs/logs/prediction_analysis.txt` and `runs/logs/case_examples.txt`, produced by `runs/analyze_predictions.py`.
- Order 1 check: `runs/logs/safm_order1_4task_results.md` (run 104, SAFM) and `runs/logs/acm_official_order1_4task_results.md` (run 105, official ACM).
- Paper numbers: Zeng et al. 2026, Tables 1–2.

---

## 1. Intro (slides 1–3)

| # | Title | Content | Visual |
|---|---|---|---|
| 1 | Title | "Sparse Adapter Fusion for Continual Learning in NLP: study and replication". LM46, members, CS418. | — |
| 2 | What is continual learning (CL)? | **Definition:** a single model learns tasks T1, T2, … one after another; once a task is done its data is gone, yet the model must still handle every task so far. **Motivation:** real assistants keep gaining domains, retraining on everything is too costly, and plain fine-tuning forgets (*catastrophic forgetting*). **Example:** a dialogue NLG system learns restaurant, then hotel, then laptop. Input `inform(name=marlowe; near=mission bay)` → "marlowe is near mission bay". | A timeline of domains above one model, with old skills fading under fine-tuning |
| 3 | Three CL settings | **TIL** (task-incremental): the task ID is given at test time. **DIL** (domain-incremental): same output space, new input distributions, no task ID. **CIL** (class-incremental): new classes keep arriving and the model must pick among all of them. **SAFM, ACM and AdapterCL are TIL:** a task token tells the model which task (and adapter path) to use. | 3-column table with a mini example per setting (van de Ven et al., 2022) |

## 2. Literature (slides 4–8)

| # | Title | Content | Visual |
|---|---|---|---|
| 4 | Naive baseline: fine-tuning | Keep fine-tuning on each new task. It is simple and adapts well, but it overwrites old knowledge. In the SAFM paper, fine-tuning scores only 15.7 on the similar 14-task sequence (BWT −33.4) and 7.4 on the dissimilar one. | Accuracy on task 1 dropping as tasks 2, 3, … arrive |
| 5 | Regularisation-based | Protect the weights that matter for old tasks. **EWC** (Kirkpatrick 2017) adds a penalty on changing important weights. **O-LoRA** (Wang 2023) learns each task in a LoRA subspace orthogonal to earlier tasks. Pros: no extra data or modules. Cons: too much constraint blocks new learning; weak on long sequences (EWC 18.2, O-LoRA 25.9 on 14 similar tasks). | Loss landscape with an "elastic band" tying the weights, and an orthogonal-subspaces sketch |
| 6 | Replay-based | Re-train on old tasks alongside the new one. **Generative replay:** LAMOL (Sun 2020) lets the LM itself generate pseudo-samples of old tasks, so no data is stored. **Selective replay:** InsCL (Wang 2024) picks which old data to replay using task similarity and instruction quality. Pros: strong and simple. Cons: needs memory, or relies on pseudo-sample quality (LAMOL 38.4, InsCL 42.0). | Data stream with a small replay buffer, or a generator box feeding pseudo-samples back in |
| 7 | Architecture-based | Give tasks their own parameters. At inference, the task ID selects the modules to run. **AdapterCL** (Madotto 2021): one adapter set per task, no forgetting, but parameters grow linearly. **ACM** (Zhang 2022): per layer, reuse an old adapter or add a new one. **SAPT** (Zhao 2024): per-task adapters plus shared attention. Pros: little or no forgetting. Cons: parameter growth. | GPT-2 layer stack with coloured adapter slots per task: AdapterCL all new, ACM some reused |
| 8 | How methods are compared | Usual protocol: run the baselines on the same task orders. **Fine-tune** is the lower reference and **multi-task joint training** (all data at once) the upper bound (47.7 similar / 54.2 dissimilar in the SAFM paper). Metrics: **Average score** after the last task, **BWT** (how old tasks changed: negative means forgetting, positive means old tasks improved), and **learnable parameters**. | Number line from Finetune (lower bound) to Multi-task (upper bound), with methods placed between |

## 3. Dataset (slides 9–10)

| # | Title | Content | Visual |
|---|---|---|---|
| 9 | Data and metrics in the SAFM paper | Two scenarios, each with 4 task orders. **Similar:** 5 datasets, 14 domains, same task pattern (E2E NLG, RNNLG, SGD, TaskMaster 2019 and 2020). **Dissimilar:** 7 datasets, including WikiSQL (SQL generation) and CNN/DailyMail (summarisation). Metric per task type: intent detection uses accuracy; dialogue state tracking uses joint goal accuracy; NLG and summarisation use BLEU; SQL uses exact match. | Table: task type, example dataset, metric |
| 10 | Our subset: 4 NLG tasks | From the L2KD release: E2E (6,000 train / 2,000 test), RNNLG restaurant (6,228 / 1,039), hotel (6,446 / 1,075) and laptop (7,944 / 2,649), in that order. One example per task: MR (slot–value pairs) → sentence. Caveat: E2E has 1 reference per row, so its BLEU is low; RNNLG has 2. **Relation to the paper's Order 1** (E2E → rest → hotel → SGD_hotel → laptop → …): we use tasks 1, 2, 3, 5, because SGD is not in the L2KD release. Check runs (104 SAFM, 105 official ACM) use the exact first four, with SGD_hotel_nlg rebuilt from the raw Schema-Guided Dialogue data (1,997 / 597 train/test, the sizes SAFM's code expects); example `CONFIRM(where_to="Sydney", number_of_adults="1", …)` → "Alright. So you'd like to make a reservation for 1 in Sydney…" | Report Fig. 1 (task stream plus example) and Table 1 |

## 4. Method (slides 11–13)

| # | Title | Content | Visual |
|---|---|---|---|
| 11 | SAFM in one line | An architecture-based TIL method built on ACM. Per layer and per new task it picks **reuse** an old adapter, add a **new** one, or use **nothing** (the empty adapter). The new choice is "nothing", which cuts parameters further. The search is biased toward empty and reuse: initial logits α = 0.11 (empty), β = 0.08 (reuse), −β (new). | Three bars (empty / reuse / new) at initialisation; frozen GPT-2 with adapter slots |
| 12 | Pipeline | **Decision stage:** 3 warm-up epochs train the new adapter, then 3 epochs learn the softmax mixture weights with an entropy penalty, and each layer keeps the top choice. **Tuning stage:** 12 epochs on new data plus LAMOL pseudo-samples (20%) of every old task sharing an adapter. | SAFM Figure 1 (credit Zeng et al. 2026) or a simplified redraw |
| 13 | Layer-wise loss | During tuning, a cosine-similarity penalty between adjacent layers' adapter outputs pushes adapters in neighbouring layers to learn different things, with weight 0.4 for the similar scenario. **Our baselines:** the official ACM code (run 103), and ACM-re, the same SAFM code with the empty option and this loss off, so that comparison is controlled. | Two adjacent adapters with a "push apart" arrow |

## 5. Eval results (slides 14–17)

| # | Title | Content | Visual |
|---|---|---|---|
| 14 | Paper's results | Similar scenario: SAFM 44.55 (BWT +0.60, 14.88M params) vs ACM 41.84 (−3.37, 25.06M) and AdapterCL 44.03 (25.06M). Dissimilar: SAFM 51.38 vs ACM 49.07. SAFM is the only method with positive BWT and uses under 60% of the parameters. | Excerpt of paper Table 1, source credited. Keep the paper's claim in mind for slide 15: better *and* smaller than ACM |
| 15 | Our replication: numbers | AVE / BWT / adapter params: **ACM (official)** 68.95 / +2.87 / **2.09M**; **ACM-re** 69.19 / +2.27 / 3.58M; **SAFM** 68.11 / +0.75 / 2.98M. SAFM is 17% smaller than ACM-re but 43% larger than official ACM, and about 1 BLEU below both. Per task, SAFM is best on the newest task (laptop 81.79) and worst on the oldest two (E2E, restaurant); its restaurant score drops 2.2 points while learning laptop, whereas both ACM runs gain about 2. **Neither of the paper's claims over ACM is reproduced** on this short sequence; one seed, so read 1 BLEU as indicative. | Report Table 3 plus a BLEU heat-map (report Table 2) |
| 16 | Where the parameters go | New layer-adapters per task: SAFM 6/5/3/6 (never uses layers 1–3); ACM-re 12/4/0/8; **official ACM 12/0/0/2**: restaurant and hotel reuse E2E's adapters in all 12 layers, laptop adds only layers 9–10. Both ACM runs serve hotel with **exactly restaurant's adapters**. Why official ACM shares so much: its mixing initialisation (0.15) favours reuse, and four similar tasks barely need separate adapters. **Exact Order 1 prefix (run 104):** SAFM gave SGD_hotel only 2 adapters (new in layer 5, E2E's in layer 6, 10 layers empty): 15 layer-adapters in total (2.24M), AVE 54.01 (SGD_hotel itself 22.14 BLEU, conversational replies), BWT +1.83: old tasks all improved, hotel 84.28 → 87.14. | Report Fig. 2 (adapter grid, 3 panels), the key visual |
| 17 | Qualitative: reading the outputs | Pairs on the same input (from `case_examples.txt`, which has SAFM vs ACM-re and SAFM vs ACM sections): (a) `inform(name=sanjalisco; goodformeal=breakfast)` → SAFM matches the reference exactly. (b) `?select(food='chinese or singaporean')` → SAFM "would you like a chinese or singaporean restaurant" vs ACM-re "what food would you like" (drops the options). (c) `inform(name='the good hotel'; hasinternet='yes')` → ACM-re correct, SAFM "thank you and have a nice day" (wrong dialogue act). | 3 example cards with missing or invented content in red |

## 6. Discussion (slides 18–19)

| # | Title | Content | Visual |
|---|---|---|---|
| 18 | Hallucination | BLEU rewards overlap, not faithfulness. Types we found: **(1) invented attributes (E2E, all methods):** `name[Blue Spice], eatType[coffee shop], area[city centre]` → ACM-re "…has Japanese food"; SAFM adds "with a cheap price range". **(2) Contradictions:** `area[riverside]` → SAFM "Loch Fyne is a pub in the city centre". **(3) Polarity flips:** `?confirm(kidsallowed=no)` → ACM-re "…where children are allowed…", which then loops. **(4) Cross-domain leakage:** on the restaurant test set the model says "hotel" in **25/1,039 outputs for official ACM (2.4%) and 29 for ACM-re (2.8%), vs 1 for SAFM (0.1%)**; the references do so twice. E.g. "did you say you are looking for a *hotel* near potrero hill" (both ACMs), "let me confirm you are looking for a *hotel* that serves comfort food" (ACM). Both ACM runs give hotel restaurant's exact adapter path, leaving only the task token to separate them; that it happens with the official code too makes this the most robust finding. **(5) Rare names:** "hayuga terrace" for "cayuga terrace" (SAFM). **Counts:** slot values missing from the output run 2–10% per task and are higher for SAFM than ACM-re on every task (official ACM misses fewest on E2E, 5.8% vs SAFM 9.6%); invented venue names are rare (0.46% of SAFM's E2E outputs, 0.11% of ACM's restaurant outputs). | One example per type; a bar chart of leakage for the three systems |
| 19 | Takeaways and future work | **Reproduced:** no forgetting (positive BWT), also on the exact Order 1 prefix with SGD_hotel, where SAFM and official ACM tie on average BLEU (54.01 vs 54.09); fewer parameters than ACM *with SAFM's initialisation*. **Not reproduced:** higher accuracy than ACM, or fewer parameters than the official ACM, which shares even more on these similar tasks. **Beyond BLEU:** sharing one adapter path between domains causes domain leakage in both ACM runs, while SAFM's separate paths avoid it. **Next:** more seeds and the paper's 14-task orders, where tasks differ more and sharing is riskier; a faithfulness metric (slot error rate) next to BLEU; ablate the layer-wise loss; Vietnamese data-to-text. | Checkmark / cross list plus a future-work list |
| 20 | References | Zeng et al. 2026 (SAFM); Zhang et al. 2022 (ACM); Madotto et al. 2021 (AdapterCL); Zhao et al. 2024 (SAPT); Sun et al. 2020 (LAMOL); Wang et al. 2024 (InsCL); Kirkpatrick et al. 2017 (EWC); Wang et al. 2023 (O-LoRA); van de Ven et al. 2022 (three types of incremental learning); Houlsby et al. 2019; Chuang et al. 2020 (L2KD); Novikova et al. 2017 (E2E); Wen et al. 2015/2016 (RNNLG); Radford et al. 2019 (GPT-2); Papineni et al. 2002 (BLEU). Also the code link. | — |

That totals 20 slides with references, at the limit. If space is needed, merge slides 4 and 8 into the literature overview.

---

## Visual assets to prepare
1. **CL timeline cartoon** (slide 2) and **TIL/DIL/CIL table** (slide 3).
2. **Three literature sketches** (slides 5–7): elastic weights, replay buffer or generator, adapter stacks.
3. **Paper excerpts:** SAFM Fig. 1 and Table 1, credited.
4. **Report figures:** task stream (Fig. 1), adapter grid (Fig. 2, regenerate with `latex/figures/make_adapter_fig.py`), results tables.
5. **Example cards** for slides 17–18, from `runs/logs/case_examples.txt`.
6. **Leakage bar chart:** ACM 25, ACM-re 29, SAFM 1, references 2 (out of 1,039 restaurant outputs).

## Speaker split (suggested, 3 members)
- **Member 1:** Intro and Literature (slides 1–8)
- **Member 2:** Dataset and Method (slides 9–13)
- **Member 3:** Results and Discussion (slides 14–20)

## Likely questions
- **Why is this TIL and not CIL?** The task token at test time picks the adapter path, so the model is always told which task it is doing.
- **Is a 1-BLEU gap meaningful?** Not with one seed. The leakage gap (25–29 vs 1) is clearer, and it shows up with both ACM implementations.
- **Why does official ACM end up smaller than SAFM?** Its mixing initialisation favours reuse, and on four similar tasks reusing E2E's adapters almost everywhere costs little BLEU. The paper's 14-task sequences are more varied, where this would hurt more.
- **Why is BWT positive?** Replay updates every adapter on an old task's path, so old tasks keep training on pseudo-samples, and the tasks are similar.
- **Why not the paper's exact task order?** The L2KD data lacks SGD/TaskMaster. We rebuilt SGD_hotel_nlg and ran both methods on the exact first four tasks of Order 1. SAFM (run 104): AVE 54.01, BWT +1.83, one new layer-adapter for SGD_hotel, old tasks improve. Official ACM (run 105): AVE 54.09, BWT +0.18, reuses E2E's adapters in all 12 layers (12 adapters total); better on SGD_hotel (27.95 vs 22.14) but restaurant drops 1.25.
- **Why two ACM runs?** The official code (`runs/run_acm_official_4task.sh`, patched only to run on Windows with 8 GB and to score NLG with BLEU) is the faithful baseline; ACM-re isolates SAFM's two additions, since everything else is the same code.
- **How was hallucination measured?** A slot value counts as missing when it appears verbatim in a reference but not in the output. Name hallucination is a venue name from the test set that is not in the MR. Leakage is an output that names another domain. Everything else was read by hand.
