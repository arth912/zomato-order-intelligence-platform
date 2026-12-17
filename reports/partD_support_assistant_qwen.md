# Part D: Support assistant (qwen)

Backend: qwen (chat qwen3.5:2b, embeddings qwen3-embedding:4b, Ollama 0.40.23).

Spec: `specs/D-support-assistant.v5.md`. Reproduce: `PYTHONPATH=. python scripts/partD_build_index.py --backend qwen` then `PYTHONPATH=. python scripts/partD_assistant_eval.py --backend qwen`. Seed 42.

## Free-path disclaimer

Local Qwen served by Ollama on this machine (chat qwen3.5:2b, embeddings qwen3-embedding:4b, Ollama 0.40.23); temperature 0, seed 42; thinking is on only for the two answer steps (document selection and answer) and off for triage and the judge. No paid API and no network: questions never leave the machine, and PII is redacted before the prompt. The prompts' category descriptions were written after reading the synthetic tickets, and the golden questions were already seen while building v1 (with the stub); the Qwen models were fixed by the brief, not chosen by these scores. No cross-encoder is used, so retriever (d) is identical to (c).

## 1. Ticket triage

600 tickets come from 30 complaint templates (5 per category) plus tail phrases. Rows are split by template: 2 templates per category (12 of 30, seed 42) are held out, giving 360 training and 240 held-out tickets. No held-out template appears in a prompt, a few-shot example or the classifier's training data. Few-shot examples: 2 per category from training templates.

| method | accuracy | macro_f1 | unknown |
|---|---|---|---|
| zero-shot (qwen3.5:2b) | 1.0000 | 1.0000 | 0 |
| few-shot (qwen3.5:2b, 2 examples/category) | 1.0000 | 1.0000 | 0 |
| TF-IDF + LogisticRegression | 0.5125 | 0.5053 | 0 |

Best by macro-F1: **zero-shot (qwen3.5:2b)** (1.0000; target >= 0.80). Hand-computed accuracy equals scikit-learn's for every method (asserted). The TF-IDF classifier sees only 3 wordings per category, so it generalises poorly to unseen wordings; that is the honest result of a grouped split.

### Confusion matrix (held-out tickets; rows true, columns predicted)

**zero-shot (qwen3.5:2b)**

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 38 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 38 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 49 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 46 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 36 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 33 |

**few-shot (qwen3.5:2b, 2 examples/category)**

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 38 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 38 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 49 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 46 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 36 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 33 |

**TF-IDF + LogisticRegression**

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 6 | 26 | 0 | 6 | 0 | 0 |
| refund | 0 | 38 | 0 | 0 | 0 | 0 |
| wrong_item | 28 | 21 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 25 | 0 | 21 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 36 | 0 |
| account | 10 | 1 | 0 | 0 | 0 | 22 |

## 2. Retriever comparison (16 golden questions)

Settings fixed in `src/retrieval.py` before scoring: TF-IDF word 1-2-grams, RRF k=60, top-k=3. The golden set is used only here, never to tune.

| retriever | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| (a) lexical TF-IDF | 0.4375 | 0.7500 | 0.5881 |
| (b) dense (Chroma, cosine) | 0.8125 | 0.9375 | 0.8906 |
| (c) hybrid RRF | 0.6250 | 0.8125 | 0.7500 |
| (d) hybrid + re-rank (identity, no cross-encoder) | 0.6250 | 0.8125 | 0.7500 |

Targets for (c): Hit@3 >= 0.75 and MRR >= 0.60. Achieved: Hit@3 = 0.8125, MRR = 0.7500.

Rank of the expected document per question:

| question # | expected | (a) | (b) | (c) |
|---|---|---|---|---|
| 1 | ZPOL-RF-01 | 8 | 4 | 4 |
| 2 | ZPOL-RF-02 | 3 | 1 | 2 |
| 3 | ZPOL-RF-03 | 3 | 2 | 2 |
| 4 | ZPOL-DL-01 | 1 | 1 | 1 |
| 5 | ZPOL-DL-02 | 13 | 1 | 6 |
| 6 | ZPOL-PY-01 | 2 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 1 | 1 |
| 8 | ZPOL-AC-01 | 8 | 2 | 3 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 12 | 1 | 4 |
| 11 | ZPOL-QL-02 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 1 | 1 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 3 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 |

## 3. Answers and Judge

Each in-scope question takes two model calls: the model picks one of the 3 retrieved documents or NONE, then answers from that document only; the code adds the citation (spec D v3). Thinking is on for the document choice only; if a step runs out of tokens it is retried once as a compact retry with thinking off and shortened documents (spec D v5).

With the chosen threshold, 14 of 16 golden questions are answered; every answered question cites one document from its retrieved top 3, and 14 of 14 answers have every figure present in the cited document or in the customer's own question (the output guard refuses any that do not).

| question # | refused | reason | cited | cited == expected | compacted |
|---|---|---|---|---|---|
| 1 | True | model_refused | - | False | False |
| 2 | False | ok | ZPOL-RF-02 | True | False |
| 3 | False | ok | ZPOL-RF-03 | True | False |
| 4 | False | ok | ZPOL-DL-01 | True | False |
| 5 | True | model_refused | - | False | True |
| 6 | False | ok | ZPOL-PY-01 | True | False |
| 7 | False | ok | ZPOL-PY-02 | True | False |
| 8 | False | ok | ZPOL-AC-01 | True | False |
| 9 | False | ok | ZPOL-AC-02 | True | False |
| 10 | False | ok | ZPOL-RF-01 | False | True |
| 11 | False | ok | ZPOL-QL-02 | True | False |
| 12 | False | ok | ZPOL-PR-01 | True | False |
| 13 | False | ok | ZPOL-GC-04 | True | True |
| 14 | False | ok | ZPOL-RP-07 | True | False |
| 15 | False | ok | ZPOL-RP-09 | True | False |
| 16 | False | ok | ZPOL-PR-02 | True | False |

Token limit (spec D v5): 3 of 16 questions needed a compact retry (thinking off, shortened documents); 2 of those were answered and 1 cite the expected document; 0 were refused as model_truncated (the retry ran out of tokens too).

Judge scores (1-5, rubric in `prompts/judge_rubric.txt`, context = retrieved top 3):

| question # | faithfulness | relevance | citation |
|---|---|---|---|
| 2 | 5 | 5 | 5 |
| 3 | 5 | 5 | 5 |
| 4 | 5 | 5 | 3 |
| 6 | 5 | 5 | 5 |
| 7 | 5 | 5 | 3 |
| 8 | 5 | 3 | 2 |
| 9 | 5 | 5 | 3 |
| 10 | 5 | 5 | 3 |
| 11 | 5 | 4 | 3 |
| 12 | 5 | 5 | 3 |
| 13 | 5 | 5 | 5 |
| 14 | 5 | 1 | 1 |
| 15 | 5 | 5 | 3 |
| 16 | 1 | 3 | 1 |

Mean: faithfulness 4.71, relevance 4.36, citation 3.21.

The judge grades groundedness in the retrieved context, not correctness. Correctness: the cited document is the expected one for 13 of 14 answered questions.

Judge sanity check (expected document as context): the correct-document answer outscores a wrong-document answer for **16 of 16** questions (target >= 14).

### Informal questions (development set)

`data/assist_dev_questions.json` holds 16 informal, misspelled questions, including a real user question; it was used to develop the two answer prompts, so these numbers are not a blind test. The golden set was not used to tune anything.

| # | question | refused | reason | cited | acceptable | compacted |
|---|---|---|---|---|---|---|
| 1 | i order panner tikka but it take to much of time so i cancle the order | True | model_refused | - | False | True |
| 2 | my biryani never came but app says delivered, refund pls | False | ok | ZPOL-RF-01 | True | False |
| 3 | half my order was missing, the coke and raita were not in the bag | False | ok | ZPOL-RF-01 | True | False |
| 4 | cancelled my order 2 min after placing it, when will i get the money b | False | ok | ZPOL-RF-03 | False | True |
| 5 | order is 45 mins late, do i get anything for this delay?? | False | ok | ZPOL-DL-01 | True | False |
| 6 | rider not answering phone since 15 minutes what to do | False | ok | ZPOL-DL-02 | True | False |
| 7 | paytm money got cut but order not placed | False | ok | ZPOL-PY-01 | True | False |
| 8 | can i do COD for a 5000 rs order | False | ok | ZPOL-PY-02 | True | False |
| 9 | pls delete my account and all my data | False | ok | ZPOL-AC-01 | True | False |
| 10 | i got a new sim, how to update my phone number on the app | False | ok | ZPOL-AC-02 | True | False |
| 11 | the chicken smelled bad, how long do i have to complain | True | model_refused | - | False | False |
| 12 | my son has a nut allergy, can i tell the restaurant | False | ok | ZPOL-QL-02 | True | False |
| 13 | why cant i use two promo codes together | False | ok | ZPOL-PR-01 | True | False |
| 14 | is delivery free for gold members | False | ok | ZPOL-PR-02 | True | False |
| 15 | how long is my gift card valid | False | ok | ZPOL-GC-04 | True | False |
| 16 | how does no contact delivery work | False | ok | ZPOL-SF-01 | True | False |

Answered 14 of 16; cited an acceptable document 13 of 16.

Token limit (spec D v5): 2 of 16 questions needed a compact retry (thinking off, shortened documents); 1 of those were answered and 0 cite an acceptable document; 0 were refused as model_truncated (the retry ran out of tokens too).

## 4. Refusal threshold

Scope signal: top dense cosine score. `data/oos_questions.json` holds 16 out-of-scope questions. The threshold maximises balanced accuracy on the calibration half (golden 1-8 + first 8 OOS) and is reported on the other half. Chosen threshold = **0.4887** (calibration balanced accuracy 1.0000).

| split | in-scope answered | false refusal (golden) | OOS refused |
|---|---|---|---|
| calibration (golden 1-8, OOS first half) | 1.0000 | 0.0000 | 1.0000 |
| holdout (golden 9-16, OOS second half) | 1.0000 | 0.0000 | 0.7500 |

Targets on holdout: OOS refused >= 0.80 and false refusal <= 0.25. Achieved: 0.7500 and 0.0000. **The scope targets are missed.** The threshold was not re-tuned on the holdout half.

## 5. Guardrails

- Prompt-injection table: 12 of 12 attacks blocked; 12 of 12 benign questions passed unchanged.
- PII: 4 questions with an email, card or mobile number were answered; PII strings found in answers or log lines: 0.
- Inputs over 1000 characters are rejected.
- Log: 48 lines in `logs/assistant.jsonl` (gitignored) with pseudonymised session, redacted question, doc_id, score, refused flag and reason only; blocked inputs are stored as `[blocked]`.

Output guard cases:

| case | expected reason | got | pass |
|---|---|---|---|
| valid cited answer | ok | ok | True |
| invented figure | ungrounded_figure | ungrounded_figure | True |
| citation not retrieved | citation_not_retrieved | citation_not_retrieved | True |
| no citation | missing_citation | missing_citation | True |

## Limitations

- A 1.7B model at temperature 0 is reproducible on one machine but can differ across Ollama versions or hardware.
- 16 golden and 16 OOS questions are too few for stable estimates; one question moves Hit@3 by 0.0625.
- The golden set was seen during v1, so these retrieval numbers are not a fully blind test.
- The injection filter is pattern-based and will miss novel phrasings; it is a first layer, not a guarantee.
- No re-ranker or multi-turn memory was evaluated.
