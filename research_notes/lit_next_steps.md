# Literature check: next steps for the HotpotQA open-QA pipeline (2026-11-30)

Scope: five targeted questions arising from the pilot/tune findings. Every number below was read from the paper text I opened in this session, either the arXiv/ACL PDF (converted with pdftotext) or the abstract page. "unverified" marks anything I did not open. **[bib]** means the paper is already in `literature_review/reading_notes/references.bib`. Where the earlier reports already hold verified numbers, I point to them instead of repeating them.

Caveat on settings: no paper below uses our 509k pooled corpus. Fullwiki numbers (~5M paragraphs) are harder than ours, and NQ-open numbers are single-hop.

---

## Q1. Second hop when one gold paragraph is already found

| Paper | Link | What they did | Numbers (as read) | Implication for us |
|---|---|---|---|---|
| **GoldEn Retriever**: Qi et al., EMNLP-IJCNLP 2019 (NEW, not in bib) | https://arxiv.org/abs/1910.07000 | Iterative retrieve-read. At each hop a query generator picks a **span of the question + retrieved context** as the next query for off-the-shelf Elasticsearch. Oracle queries are the spans with the highest overlap with the gold paragraph, which in practice is usually the bridge entity name (Table 1). | Fullwiki dev, 10 paragraphs: both-gold retrieved **36.91% for single-hop ES R@10 vs 61.01%** for GoldEn (5+5 from two hops). On non-comparison questions, recall of the hard paragraph d2 goes **27.88% → 53.23%**. Ans F1 49.79 vs 38.19 (single-hop query, same reader). Ablation: oracle hop-2 query alone raises F1 52.53 → 62.32, so **hop-2 query quality is the bottleneck** (G2 is worse than G1). | Strongest evidence for "use the found paragraph to name the bridge entity, then do a plain lexical lookup". This is our title-mention hop with an *extracted* query instead of a graph edge. It also needs no LLM if the query is a title/entity string. A short LLM "name the missing entity" call is the cheap learned-free analogue of G2. |
| **Entity-centric IR**: Godbole et al., arXiv 2019 **[bib: godbole2019entity]** | https://arxiv.org/abs/1909.07598 | BM25 top-k → link entity mentions in the retrieved paragraphs to their intro paragraphs (alias table + string matching) → BERT **chain** reranker over (p1, p2) pairs. | Fullwiki (>5M paras), both-gold acc@2/5/10/20: BM25 .093/.191/.259/.324; **PRF query expansion does not help** (PRF-TFIDF .204, PRF-RM .242, PRF-TASK .267 @10); single-paragraph BERT re-ranker .347@10; QUERY+E-DOC .301@10; **entity links + chain reranker .612@10, .674@20**. The chain reranker needed about 2 weeks of training (footnote). Zero-shot on WikiHop: acc@5 .30 → .41. | Directly supports the title-mention graph. Two cautions: (1) bag-of-words PRF from the found paragraph is a **negative** result, so don't do RM3-style expansion; (2) the gain comes from **pair/chain scoring**, and single-paragraph scoring of the expanded pool gains much less. We can't train a 2-week reranker, so use an off-the-shelf cross-encoder on `q ⊕ p1` vs `p2` (zero-shot, unvalidated; earlier reports flagged this as the untested piece). |
| **IRCoT**: Trivedi et al., ACL 2023 **[bib]** | https://arxiv.org/abs/2212.10509 | Each CoT sentence becomes the next BM25 query. Training-free. | Recall gain over one-step retrieval on HotpotQA: **+7.9 points with Flan-T5-XXL**, +11.3 with GPT-3 (budget-optimal recall). The abstract says it also works with Flan-T5 0.7B–11B without training. | An LLM-generated follow-up query works with small models, but gains are smaller than with GPT-3. It costs one call per CoT step, so a single "follow-up query" call is the budget version. |
| **ProbTree**: Cao et al., EMNLP Findings 2023 **[bib]** | https://arxiv.org/abs/2311.13982 | Table 1 gives per-type HotpotQA F1 (text-davinci-003, IRCoT 500-q setting). | **Bridge F1: OneR 50.0 → IRCoT 58.0 → ProbTree 61.0.** Comparison: OneR 68.4, IRCoT 69.4, Self-Ask 68.6, ProbTree 69.8. | Iterative retrieval adds about 8 F1 on bridge and about 1 on comparison. This matches our data (comparison both-gold 92%). See Q3. |
| PathRetriever (Asai, ICLR 2020), MDR (Xiong, ICLR 2021), Beam Retrieval (NAACL 2024), HippoRAG (NeurIPS 2024) **[all bib]** | 1911.10470 / 2009.12756 / 2308.08973 / 2405.14831 | Not reopened. The verified numbers are in `reports/HotpotQA local model novelty directions.md` (§ hop 2) and `lit_review_notes.tex` (PathRetriever: TF-IDF top-20 pool both-gold 35.1% → 75.4% with hyperlinks). | n/a | Same message: link expansion recovers pool recall, and chain-aware scoring is what turns it into top-k recall. HippoRAG supports entity-graph hops but uses an LLM OpenIE index, which is too costly for 509k passages. |

**Answer to Q1.** The title-mention graph is supported (Godbole, PathRetriever, GoldEn). Realistic targets on our pool: our tune both-gold@10 is 56.8 (bridge 48.0) and any-gold@10 is 96.9, so roughly **40 points of bridge questions have one gold paragraph and lack the other**. GoldEn roughly doubled d2 recall on non-comparison questions (27.9 → 53.2) with an untrained ES lookup on the extracted entity. A plausible goal is **bridge both-gold@10 from 48 to about 65–75** after link expansion + pair reranking, keeping the pool at 10 by replacing low-ranked hop-1 paragraphs. That figure is my extrapolation, not a reported number. No paper I opened reports both-gold for a training-free, LLM-free pair reranker, so that remains our own experiment.

---

## Q2. LLM answer format vs EM

| Paper | Link | What they did | Numbers | Implication |
|---|---|---|---|---|
| **Kamalloo et al., ACL 2023** (NEW) | https://arxiv.org/abs/2305.06984 (ACL: https://aclanthology.org/2023.acl-long.307/) | Human re-evaluation of open-QA models on an NQ-open subset, plus a taxonomy of lexical-matching failures. | Zero-shot InstructGPT: EM-style **12.6% vs human 71.4%** (+~60). Of EM failures that humans judge correct, **50.3% are semantic equivalence**: bridging/abridging 11.4% (e.g. "Gospel of Luke" vs "in the Gospel of Luke"), EM in explanatory answers 10.1%, multinominal entities 9.3%. Also list-style 20.6% and granularity 15.0%. Regex matching ranks models consistently with humans. | Our "too short" errors (dropped "County", "Brewery", middle names) are exactly their *abridging* category. Report a lenient metric (e.g. answer-in-prediction / token recall) next to official EM to show how much is format. |
| **Adlakha et al., TACL 2024** (NEW) | https://arxiv.org/abs/2307.16877 | Instruction-following models (incl. Alpaca/Llama-2-type) on NQ, **HotpotQA**, TopiOCQA with retrieved context. Human judgments of correctness. | When humans judge correct: mean EM 0.22, F1 0.45, **token Recall 0.85**, GPT-4-eval 0.89. F1 false-negative rate 39%. Of 448 correct-but-F1≤0.3 cases, **60.81% are "More Elaborate Answers"** (their HotpotQA example: "Ars Nova Theater" embedded in a full sentence). Recall correlates best with humans (Spearman 60.0 vs EM 27.3). | Verbosity is fixable post hoc. Report Recall (gold-token recall) as a diagnostic metric. Official EM/F1 stay the headline numbers (coursework requirement). |
| **Ho et al., "LLM-as-a-Judge: Reassessing LLMs in Extractive QA"**, arXiv 2025 (NEW, venue not stated on page) | https://arxiv.org/abs/2504.11972 | Eight LLMs incl. **Llama-3.1-8B** on HotpotQA (1,124 non-yes/no samples, gold context) and three other RC sets. EM/F1 vs LLM judges. | Llama-3.1-8B HotpotQA: **EM 51.8 / F1 68.2**; LLM judges (on false-EM samples) mark 85.9–91.5% as correct. Across datasets, correlation with humans is EM 0.22 and F1 0.40, against 0.85 for the Qwen-2.5-72B judge. | Same model as ours. Most of the EM gap under gold context is format/equivalence, not reasoning. Our oracle EM 67.0 / F1 79.5 is consistent. Remaining format errors are a cheap target. |

**Practical fixes (engineering, little dedicated literature).** I found no peer-reviewed paper that measures "snap the LLM answer to a span of the context" on HotpotQA. GoldEn/DecompRC-era readers were span extractors by construction. Suggested fix, supported indirectly by the abridging/elaborate statistics:

1. Find the prediction (normalised) inside the given paragraphs.
2. If it is a strict sub-span of a **paragraph title** or of a capitalised noun phrase that contains it, expand to that title or phrase. This fixes "County", "Brewery" and middle names. HotpotQA answers are often the title of the second gold paragraph (unverified count; measure on train).
3. If it is longer than the shortest containing entity, trim to the entity.
4. Map any answer that starts with yes/no to exactly "yes"/"no".

Tune on train only. Few-shot examples should show *full* entity names (keep "County", "Brewery") to counter the over-trimming the current few-shot set induces.

---

## Q3. Comparison / yes-no questions and routing

| Paper | Link | What they did | Numbers | Implication |
|---|---|---|---|---|
| **DecompRC**: Min et al., ACL 2019 (NEW, not in bib) | https://arxiv.org/abs/1906.02916 (ACL: https://aclanthology.org/P19-1613/) | Reasoning types: bridging 47%, intersection 23%, comparison 22% (200-sample analysis). Comparison is decomposed via 4 pointers (two entities) + 10 discrete operations: ask each entity's property separately, then compare. | Dev F1, distractor: DecompRC comparison 62.78 vs BERT 57.81. Fullwiki: comparison 55.04 vs 52.85. **Adversarial inverted comparisons** (e.g. "born earlier" → "born later", 665 questions): BERT orig/inverted/joint F1 **54.65 / 32.49 / 19.27**; DecompRC 67.80 / 65.78 / 55.80. | Use a per-entity extract-then-compare structure: one call asks for both entities' values as JSON, then compare in code or in a second constrained step. Reuse their **inversion test** as a cheap diagnostic for our "wrong pick" and yes-bias errors (flip the question and check that the answer flips). |
| **ProbTree** (above) **[bib]** | https://arxiv.org/abs/2311.13982 | Per-type F1. | Comparison F1 barely moves with iterative retrieval (68.4 → 69.4 IRCoT). | **Supports routing comparison questions away from hop 2.** Our both-gold@10 is already 92% for comparison, so their errors are reader errors. |
| **Adaptive-RAG**: Jeong et al., NAACL 2024 **[bib]** | https://arxiv.org/abs/2403.14403 | A smaller LM classifies query complexity (no / single / multi-step retrieval), with labels collected automatically from model outcomes and dataset biases. | Abstract opened only. HotpotQA numbers are in the earlier report (`HotpotQA open QA literature review.md` l.90). | Precedent for a cheap router. Our type routing (bridge vs comparison) is simpler and can be done from surface cues ("or", "both", "which ... first") or the planner JSON. |
| **Calibrate Before Use**: Zhao et al., ICML 2021 (NEW) | https://arxiv.org/abs/2102.09690 | Few-shot LMs are biased toward certain answers (recency, common tokens). Contextual calibration estimates the bias with a content-free input ("N/A") and rescales. | Up to **+30.0 absolute** average accuracy for GPT-2/GPT-3. | Cheap fix for yes-bias: score P("yes") vs P("no") from one forward pass and shift the threshold so that train yes/no rates match. The threshold is tuned on train, and an "N/A" content-free prompt is an alternative. 0 extra calls. |
| Braun, "Acquiescence Bias in LLMs", arXiv 2025 (NEW, preprint) | https://arxiv.org/abs/2509.08480 | Survey-style yes/no prompts, 5 LLMs incl. Llama-3.1-8B. | Finds a **no**-bias in English (Llama-3.1-8B: +190% "no" responses under yes/no format). | Direction of the bias is prompt- and task-dependent. Measure ours on train (predicted yes-rate vs gold yes-rate) rather than assume it, then calibrate. |

**Concrete handling for "which of A or B" questions.** Constrain the answer to the two candidate entities. Extract A and B from the question (planner or regex on "or"), then score both options by log-likelihood under the reader given the context (one forward pass each, or one prompt with "Answer with exactly A or B"). This removes the yes/no-to-choice errors and the "gave the value instead of the name" errors by construction.

---

## Q4. Why EmbQA-style K candidates + entropy selection fails with a 4-bit 8B model

| Paper | Link | What they did | Numbers | Implication |
|---|---|---|---|---|
| **Proskurina et al., "When Quantization Affects Confidence of LLMs?"**, Findings NAACL 2024 (NEW) | https://arxiv.org/abs/2405.00632 (ACL: https://aclanthology.org/2024.findings-naacl.124/) | GPTQ 4-bit vs full precision for BLOOM/OPT/Mistral/LLaMA-7B. Confidence, entropy, ECE. | HellaSwag: mean confidence in **wrong** predictions about 0.95 for all ~7B models before and after quantization (e.g. LLaMA 95.34 → 95.13). True-class confidence drops (LLaMA 56.83 → 53.69). Quantization raises calibration error, about +10% for LLaMA-7B on HellaSwag. Effects concentrate on samples where the full model was unsure. | Token confidence/entropy of a 4-bit ~7–8B model barely separates right from wrong. Lowest-entropy selection is close to arbitrary among candidates, and it can systematically favour short, generic or yes answers (low entropy). This fits our 27.5 vs 34.5 EM. |
| **Xiong et al., "Can LLMs Express Their Uncertainty?"**, ICLR 2024 (NEW) | https://arxiv.org/abs/2306.13063 | Verbalized, sampling-consistency and white-box confidence across 5 LLMs incl. LLaMA-2-Chat. | LLMs are overconfident when verbalizing. White-box beats black-box only narrowly (**AUROC 0.522 → 0.605**). Sampling consistency helps. No method dominates. | Even the best generic confidence signals are weak failure predictors. A *trained* probe (already planned) or agreement across contexts is a better selector than raw entropy. |
| **Tian et al., "Just Ask for Calibration"**, EMNLP 2023 (NEW) | https://arxiv.org/abs/2305.14975 | Verbalized vs token-probability confidence for RLHF models (ChatGPT, GPT-4, Claude, Llama-2-70B-Chat). | Verbalized confidence often cuts ECE by a relative ~50%. Example table: label-prob ECE 0.140 vs verbalized top-4 0.054. | Shows token probabilities of RLHF models are poorly calibrated. Results are for large models only; verbalized confidence of an 8B 4-bit model is likely worse (unverified). Don't adopt verbalized confidence without testing. |
| EmbQA (Hu et al., ACL 2025), SuRe (Kim et al., ICLR 2024), Semantic entropy probes (Kossen 2024) **[all bib]** | 2503.01606 / 2404.13081 / 2406.15927 | Not reopened. The earlier report (`HotpotQA local model novelty directions.md`, "Second contribution") notes EmbQA's own tables show the selector failing on over-confident readers. | — | Consistent with our result. Generating K candidates in one prompt also makes candidate 2 conditional on candidate 1 (often a paraphrase or a deliberately different wrong answer), so selection has little to gain when candidate 1 is already the greedy answer. |

**Answer to Q4.** Drop entropy selection as a contribution and report it as a negative replication with this explanation. If any selection is kept, restrict it to *closed* choices (comparison A-vs-B, yes-vs-no) where log-likelihood comparison is well defined, or use the trained probe.

---

## Q5. Context size, noise and ordering

| Paper | Link | What they did | Numbers | Implication |
|---|---|---|---|---|
| **Lost in the Middle**: Liu et al., TACL 2024 **[bib]** | https://arxiv.org/abs/2307.03172 | Position of the answer doc among k Contriever-retrieved distractors (NQ-open). | Going from 20 to 50 retrieved docs adds only **~1.5% (GPT-3.5) / ~1% (Claude-1.3)**; reader performance saturates long before recall does. The U-shape numbers are in the earlier report. | More paragraphs ≠ better. Fix k at about 10 and replace weak hop-1 paragraphs rather than append. |
| **The Power of Noise**: Cuconasu et al., SIGIR 2024 (NEW) | https://arxiv.org/abs/2401.14887 | NQ-open, gold doc + varying distracting (high-score, no answer) or random docs; Llama-2-7B, MPT, Phi-2, Falcon. | Llama-2-7B gold-only **0.5642**. +1 distractor near the query 0.4283, far 0.4586. +8 distractors: near 0.3748, far 0.2643, mid 0.2268. **Gold near the query is best.** Adding random docs can raise accuracy (up to 35% in abstract). | Hard negatives (same-topic, no answer) hurt most, which is what our dense+BM25 top-10 contains. Put the selected chain (p1, p2) **last, adjacent to the question**. Don't pad with retrieved near-misses. |
| **Long-Context LLMs Meet RAG**: Jin et al., ICLR 2025 (NEW) | https://arxiv.org/abs/2410.05983 | Gemma-2-9B, Mistral-Nemo-12B, etc.; NQ, PopQA, HotpotQA (7,405). | Performance first rises then falls as passages increase, caused by **hard negatives**. Training-free **retrieval reordering** (highest scores at both ends: d1, d3, …, d4, d2) "consistently" helps, especially with many passages. Gains are shown in figures, not tables, so I read no exact numbers. | Cheap ablation: compare score-descending vs both-ends vs chain-last ordering at k=10. Expect small gains at k=10 (their gains grow with k). |

**Answer to Q5.** Our 6-EM loss from oracle (2 paragraphs) to 10 paragraphs with both gold present is consistent with distractor effects of this size (Cuconasu: −0.12 to −0.19 for Llama-2-7B with a few hard distractors). The literature supports (a) keeping k≈10 or lower once a chain reranker is trusted (e.g. top chain + 3–5 others), and (b) placing the top chain next to the question. Both are free to test.

---

## Ranked next-step ideas

| # | Idea | Addresses | LLM calls/q | Training | Days | Evidence |
|---|---|---|---|---|---|---|
| 1 | **Title-mention hop 2 + zero-shot pair reranking.** From each hop-1 paragraph, collect paragraphs whose *title* is mentioned (exact/alias string match). Score candidates with an off-the-shelf cross-encoder on `(q ⊕ p1_title ⊕ p1, p2)`. Keep k=10 by replacing low-ranked hop-1 paragraphs. Report bridge both-gold@10. | Bridge one-gold case (83/160 pilot bridge, EM 15.7 vs 62.3 with both) | 0 | none (optional small CE fine-tune later) | 3–4 | Godbole .259 → .612@10 (trained chain), PRF fails; GoldEn d2 27.9 → 53.2; PathRetriever pool 35.1 → 75.4 |
| 2 | **Comparison path: no hop 2 + constrained answer.** Route by planner/cues. For "A or B" questions, score only the two entities. For yes/no, compare P(yes) vs P(no) with a threshold calibrated on train. Optionally extract each entity's value as JSON first (DecompRC style). | Comparison EM 55–60 with 95% both-gold; yes-bias; value-instead-of-name | 1 (+1 optional) | none (threshold fit) | 2 | ProbTree comparison F1 flat (68.4 → 69.4); DecompRC per-entity decomposition, inversion test (BERT joint F1 19.27); contextual calibration +30 abs |
| 3 | **Deterministic answer post-processor / span snapping** (expand to containing title or entity, trim, yes/no mapping), plus few-shot examples showing full names. Report official EM/F1 plus token Recall. | Format errors (too short 26, too long 5 on pilot); part of the oracle 67.0 ceiling | 0 | none | 1 | Kamalloo abridging 11.4%, semantic equivalence 50.3%; Adlakha 60.8% elaborate answers, Recall 0.85 vs EM 0.22; Ho et al. Llama-3.1-8B EM 51.8 vs judges 86–92 |
| 4 | **One LLM "missing-entity" query as fallback for hop 2** when no title link is found: "Which entity must be looked up next? Output its name." Then do a BM25/title lookup and union with idea 1. | Bridge cases where the bridge entity is not a title string in p1 | +1 (only when gated on) | none | 1–2 | GoldEn: hop-2 query quality drives F1 (52.5 → 62.3 with oracle q2); IRCoT +7.9 recall with Flan-T5-XXL |
| 5 | **Context ordering ablation**: chain-last/adjacent to the question, both-ends reordering, k ∈ {5, 7, 10}. | Oracle → 10-paragraph loss (~6 EM) | 0 | none | 0.5 | Cuconasu near > far (0.375 vs 0.264 @8 distractors); Jin et al. ICLR 2025 reordering; LITM saturation |
| 6 | **Gate baseline before the probe**: the rule "comparison → skip, bridge → always do hop 2" must be beaten by the probe gate. Train the probe on hop-1 hidden states to predict both-gold-present. | Hop-2 cost / harm on already-complete contexts | 0 extra (probe on existing forward pass) | small linear probe | 2–3 | Adaptive-RAG routing; ProbTree per-type gap; Xiong: generic confidence AUROC ≤0.605, so trained probe > raw uncertainty |
| 7 | **Retire entropy selection**, write it up as a negative replication with the calibration explanation. Keep log-likelihood selection only for closed choices (idea 2). | EmbQA-lite K=2 drop (34.5 → 27.5) | saves 1 | none | 0.5 | Proskurina: ~0.95 confidence on wrong predictions for 4-bit ~7B; Xiong overconfidence |

Suggested order: 3 and 5 first (free, one day, raise every later number), then 2, then 1 (+4), then 6. Idea 7 is write-up only.

---

## Papers opened in this session (not already in references.bib)
- Qi et al. 2019, GoldEn Retriever, EMNLP-IJCNLP: https://arxiv.org/abs/1910.07000
- Min et al. 2019, DecompRC, ACL: https://aclanthology.org/P19-1613/
- Kamalloo et al. 2023, ACL: https://aclanthology.org/2023.acl-long.307/
- Adlakha et al. 2024, TACL: https://arxiv.org/abs/2307.16877
- Ho et al. 2025, LLM-as-a-Judge extractive QA, arXiv: https://arxiv.org/abs/2504.11972
- Zhao et al. 2021, Calibrate Before Use, ICML: https://arxiv.org/abs/2102.09690
- Braun 2025, Acquiescence bias, arXiv: https://arxiv.org/abs/2509.08480
- Proskurina et al. 2024, Findings NAACL: https://aclanthology.org/2024.findings-naacl.124/
- Xiong et al. 2024, ICLR: https://arxiv.org/abs/2306.13063
- Tian et al. 2023, EMNLP: https://aclanthology.org/2023.emnlp-main.330/
- Cuconasu et al. 2024, SIGIR: https://arxiv.org/abs/2401.14887
- Jin et al. 2025, ICLR: https://arxiv.org/abs/2410.05983

Already in bib and reopened here: godbole2019entity, trivedi-etal-2023-interleaving, cao2023probtree, jeong-etal-2024-adaptive (abstract only), liu-etal-2024-lost.
