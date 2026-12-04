# Judge model: Opus 5.5 vs Haiku 4.5 (2026-12-02)

**Decision: keep `claude-opus-5-5` as the judge.** `haiku_judge` stays as an opt-in eval
variant (`--variants ...,haiku_judge`) to re-check this later, e.g. once labels exist or a
new Haiku ships.

**Setup:** `python -m evals.run_eval run --name judge-compare-2026-12-02 --variants
baseline,haiku_judge` on 4 cases (AWS SAA beginner, GCP PCA advanced, Azure AI-102
intermediate, Terraform intermediate). Same queries, search and rerank (cached), so the
judge is the only difference. Haiku runs without `effort` (the API rejects it: 400).
Total $1.13. Tables below: `python -m evals.compare_judges --name judge-compare-2026-12-02`.

**Summary:**
- **Cost:** Haiku $0.05–0.07 per case vs Opus $0.20–0.28, about ¼. A full 28-case judge
  variant would be ~$1.60 instead of ~$6.50.
- **Broad agreement:** relevance within 1 point on 95% of 55 pages (Spearman 0.73), gate
  decision on 93%, 6 of 8 selected pages shared on three cases (2 of 5 on Terraform).
- **Haiku is lenient:** mean relevance +0.4, quality +0.56, and it credits more objectives
  per page (1.51 vs 1.22), so objective coverage would look better than it is.
- **Where it hurts:** of the 3 pages Haiku passed and Opus rejected, all 3 were in Haiku's
  final selection: a paid O'Reilly live-event listing, a KodeKloud course intro and a vendor
  sales blog. Haiku typed the first two **interactive**, so marketing pages filled the
  ≥1-interactive slot; on GCP Haiku reported "completed" where Opus correctly left the
  interactive gap open. Reading the reasons, Opus is right on all three.
- **Caveat:** 4 cases, no human labels; Opus is the reference only by inspection. Once
  `evals/labels.jsonl` has labels for these pages, `report --name judge-compare-2026-12-02`
  compares the two variants' selections (p@k, nDCG, must-find recall). Its calibration
  section covers the Opus judge only (variants on another judge model are left out).

---

## Judge comparison: baseline vs haiku_judge (judge-compare-2026-12-02)

55 pages judged by both.

| | baseline | haiku_judge | agreement |
|---|---|---|---|
| relevance, mean | 3.67 | 4.07 | exact 62%, within 1 95%, Spearman 0.73 |
| quality, mean | 3.42 | 3.98 | exact 42%, Spearman 0.76 |
| passes the gate (relevance ≥ 3) | 47 | 49 | 93% |
| objectives credited per page | 1.22 | 1.51 | mean Jaccard 0.79 |
| level_fit | | | 87% |
| resource_type | | | 87% |
| has_exercises | | | 89% |

| case | selected: shared / baseline / haiku_judge | $ baseline / haiku_judge | gaps baseline | gaps haiku_judge |
|---|---|---|---|---|
| aws-saa-secure-access-beginner | 6 / 8 / 8 | 0.219 / 0.054 | – | – |
| azure-ai102-rag-intermediate | 6 / 8 / 8 | 0.203 / 0.046 | – | – |
| gcp-pca-operations-advanced | 6 / 8 / 8 | 0.275 / 0.065 | need 1 more interactive | – |
| tf-modules-intermediate | 2 / 5 / 5 | 0.215 / 0.058 | – | – |

## Gate disagreements

- [azure-ai102-rag-intermediate] baseline 2 (text) / haiku_judge 4 (text): https://dev4side.com/en/blog/azure-open-ai-rag
  - baseline: A marketing-oriented vendor blog that explains RAG conceptually and lists its business benefits, ending in a company success story and a sales pitch. It gives no technical guidance on Azure AI Search indexes, chunking, embeddings or configuring 'On Your Data'. It also contains inaccuracies, such as attributing computer vision and speech features to Azure OpenAI generically.
  - haiku_judge: The page explains RAG concepts and benefits clearly, grounding Azure OpenAI in enterprise data, but lacks technical depth on implementation details like chunking, embedding, or building search indexes—it cuts off before the promised 'enterprise AI solution' section. No hands-on exercises or code examples are present.
- [gcp-pca-operations-advanced] baseline 2 (text) / haiku_judge 4 (interactive): https://notes.kodekloud.com/docs/Fundamentals-of-SRE/Course-Introduction/The-KodeKloud-SRE-Playgrounds-Introduction/page
  - baseline: This is a course-introduction page describing the KodeKloud SRE playground and its Record Store sample app. It only lists topics such as SLIs/SLOs and alerting, without teaching them or anything Google Cloud-specific. The exercises it mentions live elsewhere in the course, not on this page.
  - haiku_judge: This is an introductory page for a hands-on SRE learning environment that explicitly covers all three learning objectives through labs, exercises, and a sample microservice application. The page clearly describes practical activities including observability dashboards, alerts, SLI/SLO/error budget exercises, and reliable release pipeline design, though the excerpt itself doesn't deeply teach specific implementation details—it mainly frames the learning environment and points to external resources.
- [tf-modules-intermediate] baseline 3 (text) / haiku_judge 2 (text): https://discuss.hashicorp.com/t/should-i-pin-my-terraform-providers/68454
  - baseline: A forum thread mostly about provider version constraints and the dependency lock file. It touches on module versioning only in passing: shared modules have no automatic locking, and each module block can depend on a different module version. It is useful background from a knowledgeable reply, but it is conversational, unstructured and ends with spam.
  - haiku_judge: This is a discussion forum post about provider version pinning best practices, not a structured guide on using modules from the Registry, passing variables to modules, or structuring configurations with child modules. While it mentions modules in passing and discusses version constraints, it focuses on provider dependency management rather than the core module interaction objectives. The page also contains spam content at the end ('honista apk app') which suggests low quality.
- [tf-modules-intermediate] baseline 2 (text) / haiku_judge 4 (interactive): https://oreilly.com/live-events/terraform-fundamentals-in-2-days/0790145081937
  - baseline: This is a marketing listing for a paid O'Reilly live event: a schedule mentioning module topics and an instructor bio. It contains no actual teaching content on registry modules, inputs/outputs or child module structure, and its labs are only advertised, not on the page.
  - haiku_judge: This is a 2-day live training event that explicitly covers Terraform modules, variables, and reusable code structure with hands-on interactive labs. The outline and description indicate strong coverage of module creation and usage, which directly addresses the exam objectives, though it's a paid live event rather than self-paced learning material, and the excerpt doesn't specify whether Registry usage or version constraints are explicitly taught.
