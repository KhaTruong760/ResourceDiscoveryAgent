# Eval findings: baseline-2026-12 (2026-12-03)

First full run of the Phase 7 harness: 4 variants × 28 golden cases = 112 runs, 0 failed,
about $15.90 of Anthropic spend (estimate was $19.60). Full metrics:
`evals/reports/baseline-2026-12.md`; snapshots: `evals/runs/baseline-2026-12/`.

**Read with care:** this was first written with `evals/labels.jsonl` empty, so the Summary
table and findings 4–7 rest only on the 43 must-finds, mostly official vendor docs. They say
how well each variant finds *official docs*, not how good the whole selection is.

**Update (2026-12-03, 930 labels):** 18 of 28 cases are now fully labeled (every pooled
page), covering all six certifications: 6 AWS SAA, 2 CCP, 3 AI-102, 2 AZ-104, 2 GCP,
3 Terraform (`python -m evals.label --name baseline-2026-12 --status`). The other 10
have ~4 labels each (about their must-finds). The "On the labeled cases" section below uses
only those 18, and **it reverses finding 1**. This report is saved as the baseline
(`evals/reports/baseline.json`). Compare later runs on the 18 labeled cases.

## Summary

| | baseline | no_rerank | no_query_translation | no_judge |
|---|---|---|---|---|
| Must-finds selected (of 43) | **6** | **13** | 8 | 5 |
| Must-finds retrieved at all | 70% | 70% | 39% | 66% |
| Objective coverage | 98% | 96% | 70% | 0%¹ |
| Constraints met | 82% | 79% | 4% | 0%¹ |
| Pages selected per case | 7.5 | 7.3 | 2.7 | 7.6 |
| LLM cost per case | $0.22 | $0.22 | $0.14 | $0 |
| Dead-link rate (of fetched) | 17% | 19% | 15% | 18% |

¹ By construction: without the judge no page has covered objectives or an interactive type.

## On the labeled cases (18 fully labeled cases)

| | baseline | no_rerank | no_query_translation | no_judge |
|---|---|---|---|---|
| shortlist p@15 | **0.71** | 0.57 | 0.36 | 0.71 |
| shortlist nDCG@15 | **0.72** | 0.59 | 0.29 | 0.72 |
| nDCG@8 (selected) | 0.93 | 0.90 | 0.44 | 0.95 |
| p@8 (selected) | 0.98 | 0.99 | 1.00 | 1.00 |

Paired over the 18 cases (Wilcoxon), baseline against:
- no_rerank: shortlist p@15 better in 15, worse in 0 (p = 0.001); shortlist nDCG@15 better
  in 16, worse in 2 (p = 0.001); nDCG@8 better in 6, worse in 3 (p = 0.26, no clear
  difference).
- no_query_translation: better in all 18 on shortlist p@15, shortlist nDCG@15 and nDCG@8.
- no_judge: nDCG@8 better in 2, worse in 5 (p = 0.50); the shortlist is identical.

The 6 cases labeled second (AZ-104 ×2, Terraform ×2, GCP, CCP) give the same picture as the
first 12 (shortlist p@15 0.71 vs 0.59 without rerank), so the result isn't an AWS artifact.

Selected-set precision is ~98% for every variant: once pages are vetted and judged, almost
everything selected is useful, so p@8 can't tell variants apart. The shortlist is where
they differ.

Judge calibration (566 human-and-judged pages): Spearman ρ 0.61, quadratic κ 0.61, gate
accuracy 0.83 (κ 0.59); 45 useless pages passed, **53 useful pages rejected**, 27 of them
labeled 2. Good enough to compare runs, not yet to use the judge as an automatic
regression check.

## Findings

### 1. Rerank improves the shortlist but cuts official docs (revised)
- **With labels, rerank clearly helps:** the shortlist it passes on is better in 15–16 of
  18 labeled cases (above). Keep it.
- **But it still loses official docs:** of the must-finds baseline didn't select, **18 were
  cut at rerank** (below the top 15). Without rerank, 9 are; must-finds selected go from 6
  to 13. Matches the smoke run (IAM best practices and SCP docs ranked 18th and 21st of 50).
- Likely cause: rerank sees only title + snippet, and docs pages have terse ones.
- The first version of this report suggested dropping rerank; that was based on must-finds
  only. The fix is to protect official docs, not to remove rerank.
- On the six newly labeled cases baseline selected none of the must-finds, no_rerank half.
- On the final selection the gain mostly disappears (nDCG@8 0.93 vs 0.90, not significant):
  the judge and selection make up for a worse shortlist, at the cost of judging weaker pages.

### 2. Query translation earns its cost
- Without it only 39% of must-finds are retrieved (vs 70%), selections average 2.7 pages
  and constraints are met in 4% of cases.
- Its slightly higher must-find recall (8 vs 6) is a side effect: with few web results the
  docs query dominates the small pool. Keep query translation.
- Confirmed by labels: on the 18 labeled cases nDCG@8 falls from 0.93 to 0.44 and shortlist
  p@15 from 0.71 to 0.36 without it, worse in every case.

### 3. The judge doesn't improve ranking; its value is coverage
- Must-finds selected are about the same with or without it (6 vs 5), and on the labeled
  cases `no_judge` scores slightly higher nDCG@8 (0.95 vs 0.93, better in 5 cases, worse in
  2, not significant) with the same p@8.
- What the judge adds is objective coverage (97% vs 0% by construction), the interactive
  slot and constraints met, which labels don't measure. Whether that's worth ~$0.22 per
  subtopic is a product call, not something this eval settles.
- Its gate rejects 53 labeled-useful pages (see calibration above): worth a look before
  trusting it for regression tests.

### 4. Gap-fill runs out of judge budget
- All 5 under-resourced baseline cases ran gap-fill and had gap-fill pages rejected
  `judge_failed` "token budget: … used" **without a call** (e.g. "0 of 864 used").
- Gap-fill rounds only get what the first round left of the 80k per-domain
  `JUDGE_TOKEN_BUDGET`, so they often can't judge anything.
- The gap left in every one of the 5 cases is "need 1 more interactive" (plus one objective
  gap in `aws-saa-cost-storage-beginner`).

### 5. `MAX_PER_DOMAIN` = 2 drops official docs
- Judged-and-passing must-finds cut only for "already 2 from <domain>": 3 in baseline,
  5 in no_rerank, 6 in no_query_translation.
- The vendor's own docs domain probably deserves a higher cap.

### 6. Some must-finds are never retrieved
- 14 of 43 (baseline and no_rerank), 28 in no_query_translation. That's a retrieval gap
  (queries or the official-docs retriever), not a ranking one.

### 7. Judge calls can stall for minutes
- Two baseline cases took 9 and 17 minutes (median well under a minute):
  `JUDGE_TIMEOUT_S` = 120 s × (1 + 3 retries) lets one call wait 8+ minutes.
- Needs an overall per-call deadline before production (Phase 8.2).

## Recommended next steps

1. ~~Label more cases, save the baseline~~ Done 2026-12-03: 18 cases, saved as
   `evals/reports/baseline.json`. Compare later runs on those 18 cases.
2. **Rerank:** keep it, but let the official-docs retriever's top results bypass the cutoff
   (or rerank on extracted text). Cohere vs the local bge reranker is still untested: the
   `[local]` extra isn't installed. Run it as an opt-in `local_rerank` variant on the 18
   labeled cases (~$4) and label the new shortlist pages: ~49% of each rerank pool has
   never been labeled, so an offline rerank would be biased toward Cohere.
3. **Gap-fill budget:** give each gap-fill round its own judge budget (or reserve part of the
   80k for it).
4. **`MAX_PER_DOMAIN`:** raise it for the vendor's docs domain.
5. After each change, re-run only `baseline` (~$6) and compare with the saved baseline.
   Judge scores vary between runs, so compare whole runs, not single cases.
