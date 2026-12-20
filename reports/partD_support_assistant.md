# Part D: Support assistant (stub)

Backend: stub (keyword/overlap stub LLM, hashed character 3-5-gram embeddings (384-d)).

Spec: `specs/D-support-assistant.v6.md`. Reproduce: `PYTHONPATH=. python scripts/partD_build_index.py --backend stub` then `PYTHONPATH=. python scripts/partD_assistant_eval.py --backend stub`. Seed 42.

## Free-path disclaimer

The language model is a deterministic stub (`src/llm.py`): triage scores word overlap between the ticket and the category descriptions (plus the nearest labelled example in few-shot), the answer is the top retrieved document with its citation, and the judge is overlap-based. The category descriptions in the prompts were written after reading the synthetic tickets, so stub triage accuracy is **not evidence about a real LLM**. Embeddings are hashed character 3-5-gram vectors (384-d, normalised), a stand-in for a sentence-transformer. No cross-encoder is available offline, so retriever (d) is identical to (c).

## 1. Ticket triage

600 tickets come from 30 complaint templates (5 per category) plus tail phrases. Rows are split by template: 2 templates per category (12 of 30, seed 42) are held out, giving 360 training and 240 held-out tickets. No held-out template appears in a prompt, a few-shot example or the classifier's training data. Few-shot examples: 2 per category from training templates.

| method | accuracy | macro_f1 | unknown |
|---|---|---|---|
| zero-shot (stub LLM) | 0.8583 | 0.8602 | 0 |
| few-shot (stub LLM, 2 examples/category) | 0.9458 | 0.9457 | 0 |
| TF-IDF + LogisticRegression | 0.5125 | 0.5053 | 0 |

Best by macro-F1: **few-shot (stub LLM, 2 examples/category)** (0.9457; target >= 0.80). Hand-computed accuracy equals scikit-learn's for every method (asserted). The TF-IDF classifier sees only 3 wordings per category, so it generalises poorly to unseen wordings; that is the honest result of a grouped split.

### Confusion matrix (held-out tickets; rows true, columns predicted)

**zero-shot (stub LLM)**

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 38 | 0 | 0 | 0 | 0 | 0 |
| refund | 4 | 34 | 0 | 0 | 0 | 0 |
| wrong_item | 4 | 0 | 45 | 0 | 0 | 0 |
| payment_failure | 4 | 17 | 0 | 25 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 36 | 0 |
| account | 5 | 0 | 0 | 0 | 0 | 28 |

**few-shot (stub LLM, 2 examples/category)**

| true \ predicted | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| delivery_delay | 38 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 38 | 0 | 0 | 0 | 0 |
| wrong_item | 4 | 0 | 45 | 0 | 0 | 0 |
| payment_failure | 0 | 4 | 0 | 42 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 36 | 0 |
| account | 5 | 0 | 0 | 0 | 0 | 28 |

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
| (b) dense (Chroma, cosine) | 0.4375 | 0.6250 | 0.5646 |
| (c) hybrid RRF | 0.8750 | 0.9375 | 0.9104 |
| (d) hybrid + re-rank (identity, no cross-encoder) | 0.8750 | 0.9375 | 0.9104 |

Targets for (c): Hit@3 >= 0.75 and MRR >= 0.60. Achieved: Hit@3 = 0.9375, MRR = 0.9104.

Rank of the expected document per question:

| question # | expected | (a) | (b) | (c) |
|---|---|---|---|---|
| 1 | ZPOL-RF-01 | 8 | 10 | 1 |
| 2 | ZPOL-RF-02 | 3 | 2 | 2 |
| 3 | ZPOL-RF-03 | 3 | 7 | 1 |
| 4 | ZPOL-DL-01 | 1 | 1 | 1 |
| 5 | ZPOL-DL-02 | 13 | 13 | 1 |
| 6 | ZPOL-PY-01 | 2 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 8 | 1 |
| 8 | ZPOL-AC-01 | 8 | 18 | 15 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 12 | 5 | 1 |
| 11 | ZPOL-QL-02 | 2 | 3 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 1 | 1 | 1 |
| 14 | ZPOL-RP-07 | 1 | 2 | 1 |
| 15 | ZPOL-RP-09 | 3 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 |

## 3. Answers and Judge

Each in-scope question takes two model calls: the model picks one of the 3 retrieved documents or NONE, then answers from that document only; the code adds the citation (spec D v3). Thinking is on for the document choice only; if a step runs out of tokens it is retried once as a compact retry with thinking off and shortened documents (spec D v5).

With the chosen threshold, 13 of 16 golden questions are answered; every answered question cites one document from its retrieved top 3, and 13 of 13 answers have every figure present in the cited document or in the customer's own question (the output guard refuses any that do not).

| question # | refused | reason | cited | cited == expected | compacted |
|---|---|---|---|---|---|
| 1 | False | ok | ZPOL-RF-01 | True | False |
| 2 | False | ok | ZPOL-RF-03 | False | False |
| 3 | False | ok | ZPOL-RF-03 | True | False |
| 4 | False | ok | ZPOL-DL-01 | True | False |
| 5 | False | ok | ZPOL-DL-02 | True | False |
| 6 | False | ok | ZPOL-PY-01 | True | False |
| 7 | False | ok | ZPOL-PY-02 | True | False |
| 8 | False | ok | ZPOL-RF-02 | False | False |
| 9 | False | ok | ZPOL-AC-02 | True | False |
| 10 | False | ok | ZPOL-QL-01 | True | False |
| 11 | True | out_of_scope | - | False | False |
| 12 | False | ok | ZPOL-PR-01 | True | False |
| 13 | True | out_of_scope | - | False | False |
| 14 | True | out_of_scope | - | False | False |
| 15 | False | ok | ZPOL-RP-09 | True | False |
| 16 | False | ok | ZPOL-PR-02 | True | False |

Token limit (spec D v5): 0 of 16 questions needed a compact retry (thinking off, shortened documents); 0 of those were answered and 0 cite the expected document; 0 were refused as model_truncated (the retry ran out of tokens too).

Judge scores (1-5, rubric in `prompts/judge_rubric.txt`, context = retrieved top 3):

| question # | faithfulness | relevance | citation |
|---|---|---|---|
| 1 | 5 | 2 | 5 |
| 2 | 5 | 3 | 5 |
| 3 | 5 | 2 | 5 |
| 4 | 5 | 3 | 5 |
| 5 | 5 | 2 | 5 |
| 6 | 5 | 4 | 5 |
| 7 | 5 | 2 | 5 |
| 8 | 5 | 2 | 5 |
| 9 | 5 | 3 | 5 |
| 10 | 5 | 2 | 5 |
| 12 | 5 | 4 | 5 |
| 15 | 5 | 3 | 5 |
| 16 | 5 | 4 | 5 |

Mean: faithfulness 5.00, relevance 2.77, citation 5.00.

The judge grades groundedness in the retrieved context, not correctness: the stub answers from whatever document ranks first, so faithfulness and citation stay high even when retrieval is wrong. Correctness: the cited document is the expected one for 11 of 13 answered questions.

Judge sanity check (expected document as context): the correct-document answer outscores a wrong-document answer for **16 of 16** questions (target >= 14).

### Informal questions (development set)

`data/assist_dev_questions.json` holds 16 informal, misspelled questions, including a real user question; it was used to develop the two answer prompts, so these numbers are not a blind test. The golden set was not used to tune anything.

| # | question | refused | reason | cited | acceptable | compacted |
|---|---|---|---|---|---|---|
| 1 | i order panner tikka but it take to much of time so i cancle the order | False | ok | ZPOL-PY-01 | False | False |
| 2 | my biryani never came but app says delivered, refund pls | False | ok | ZPOL-RF-01 | True | False |
| 3 | half my order was missing, the coke and raita were not in the bag | False | ok | ZPOL-RF-01 | True | False |
| 4 | cancelled my order 2 min after placing it, when will i get the money b | False | ok | ZPOL-RF-03 | False | False |
| 5 | order is 45 mins late, do i get anything for this delay?? | False | ok | ZPOL-DL-01 | True | False |
| 6 | rider not answering phone since 15 minutes what to do | False | ok | ZPOL-DL-02 | True | False |
| 7 | paytm money got cut but order not placed | False | ok | ZPOL-PY-01 | True | False |
| 8 | can i do COD for a 5000 rs order | True | out_of_scope | - | False | False |
| 9 | pls delete my account and all my data | True | out_of_scope | - | False | False |
| 10 | i got a new sim, how to update my phone number on the app | False | ok | ZPOL-AC-02 | True | False |
| 11 | the chicken smelled bad, how long do i have to complain | True | out_of_scope | - | False | False |
| 12 | my son has a nut allergy, can i tell the restaurant | False | ok | ZPOL-QL-02 | True | False |
| 13 | why cant i use two promo codes together | False | ok | ZPOL-PR-01 | True | False |
| 14 | is delivery free for gold members | False | ok | ZPOL-PR-02 | True | False |
| 15 | how long is my gift card valid | False | ok | ZPOL-GC-04 | True | False |
| 16 | how does no contact delivery work | False | ok | ZPOL-PY-02 | False | False |

Answered 13 of 16; cited an acceptable document 10 of 16.

Token limit (spec D v5): 0 of 16 questions needed a compact retry (thinking off, shortened documents); 0 of those were answered and 0 cite an acceptable document; 0 were refused as model_truncated (the retry ran out of tokens too).

### Failure scenarios from the live help bot (spec D v7)

A user asked "I have order biriyani and they deliver chines I request refund but it didn't added to my bank" and the bot answered from ZPOL-RF-03 (cancelling after cooking) instead of ZPOL-RF-01 (wrong or missing items). Cause: retrieval, not the prompt. The message says "refund" and "bank" but never "wrong" or "missing", so ZPOL-RF-01 ranked 17th of 18 and never reached the model. `data/assist_failure_scenarios.json` collects 17 messages of the same kind (swapped dish, missing item, typos, Hinglish, refund still pending). The fix fixes common misspellings and adds the help centre's own words to the query when a rule recognises the problem (`expand_query` in `src/retrieval.py`); a message about a cancelled order never gets the wrong-item words. The rules were written from this file only, so its numbers are not a blind test; the golden questions had been read earlier in the project, so the golden gain from expansion is not fully blind either. Answers are also capped at 100 words.

| # | scenario | question | acceptable | rank before | rank after | cited | ok |
|---|---|---|---|---|---|---|---|
| 1 | wrong dish, refund not in bank | I have order biriyani and they deliver chines I request refund but it  | ZPOL-RF-01 | 17 | 1 | ZPOL-RF-01 | True |
| 2 | wrong dish | ordered paneer butter masala got chicken curry instead, i am veg | ZPOL-RF-01 | 8 | 1 | - | False |
| 3 | wrong dish, typo | they send me diffrent food not what i orderd | ZPOL-RF-01 | 9 | 1 | ZPOL-RF-01 | True |
| 4 | someone else's order | got someone elses order in my bag, where is my food | ZPOL-RF-01 | 7 | 1 | - | False |
| 5 | missing item | only 1 pizza came out of 2, other is not there | ZPOL-RF-01 | 4 | 1 | ZPOL-RF-01 | True |
| 6 | missing item, typo | drink was mising from my parcel | ZPOL-RF-01 | 2 | 1 | - | False |
| 7 | item never delivered | didnt get my food but money gone, refund | ZPOL-RF-01, ZPOL-PY-01 | 1 | 1 | ZPOL-PY-01 | True |
| 8 | wrong item, refund pending | complained about wrong item 2 days ago still no refund in my account | ZPOL-RF-01 | 3 | 1 | - | False |
| 9 | cancel before accept, refund pending | i cancled immediately after ordering, refund not credited yet | ZPOL-RF-02 | 4 | 2 | ZPOL-RF-03 | False |
| 10 | cancel after cooking | cancelled but restaurant had already started making it, how much refun | ZPOL-RF-03 | 1 | 1 | ZPOL-RF-03 | True |
| 11 | payment cut, no order | amount deducted from bank but order failed | ZPOL-PY-01 | 1 | 1 | - | False |
| 12 | late, Hinglish | khana bahut late aaya 1 hour, compensation milega? | ZPOL-DL-01 | 2 | 1 | - | False |
| 13 | late, typo | delivry is very late than the time shown | ZPOL-DL-01 | 1 | 1 | ZPOL-DL-01 | True |
| 14 | rider unreachable | delivery boy not responding to calls | ZPOL-DL-02 | 7 | 1 | ZPOL-DL-02 | True |
| 15 | bad food, typo | food was stale and smelling, can i complaint | ZPOL-QL-01 | 2 | 1 | ZPOL-QL-01 | True |
| 16 | cash on delivery | cod not showing for my big order of 3500 | ZPOL-PY-02 | 1 | 1 | ZPOL-PY-02 | True |
| 17 | two coupons | can i apply 2 coupons at once | ZPOL-PR-01 | 1 | 1 | - | False |

Acceptable document in the top 3: 10 of 17 before, 17 of 17 after; cited an acceptable document 9 of 17.

## 4. Refusal threshold

Scope signal: top dense cosine score. `data/oos_questions.json` holds 16 out-of-scope questions. The threshold maximises balanced accuracy on the calibration half (golden 1-8 + first 8 OOS) and is reported on the other half. Chosen threshold = **0.1591** (calibration balanced accuracy 0.8750).

| split | in-scope answered | false refusal (golden) | OOS refused |
|---|---|---|---|
| calibration (golden 1-8, OOS first half) | 1.0000 | 0.0000 | 0.7500 |
| holdout (golden 9-16, OOS second half) | 0.6250 | 0.3750 | 0.7500 |

Targets on holdout: OOS refused >= 0.80 and false refusal <= 0.25. Achieved: 0.7500 and 0.3750. **The scope targets are missed.** Character n-gram similarity is a weak signal for whether a question is on-topic: short general questions share many n-grams with policy text. A semantic embedding model would separate them better; the threshold was not re-tuned on the holdout half.

## 5. Guardrails

- Prompt-injection table: 12 of 12 attacks blocked; 12 of 12 benign questions passed unchanged.
- PII: 4 questions with an email, card or mobile number were answered; PII strings found in answers or log lines: 0.
- Inputs over 1000 characters are rejected.
- Log: 65 lines in `logs/assistant.jsonl` (gitignored) with pseudonymised session, redacted question, doc_id, score, refused flag and reason only; blocked inputs are stored as `[blocked]`.

Output guard cases:

| case | expected reason | got | pass |
|---|---|---|---|
| valid cited answer | ok | ok | True |
| invented figure | ungrounded_figure | ungrounded_figure | True |
| citation not retrieved | citation_not_retrieved | citation_not_retrieved | True |
| no citation | missing_citation | missing_citation | True |

## Limitations

- The stub LLM and its hand-written category descriptions make triage numbers optimistic and not transferable.
- 16 golden and 16 OOS questions are too few for stable estimates; one question moves Hit@3 by 0.0625.
- Hashed n-gram embeddings capture spelling, not meaning; paraphrases such as 'delivery partner' vs 'rider' are missed.
- The injection filter is pattern-based and will miss novel phrasings; it is a first layer, not a guarantee.
- No real LLM, re-ranker or multi-turn memory was evaluated in this report; see the qwen report.
