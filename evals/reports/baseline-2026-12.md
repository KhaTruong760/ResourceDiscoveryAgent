# Discovery eval: baseline-2026-12

Labels: 930 in evals/labels.jsonl (909 human). No baseline report to compare with yet (`report --save-baseline`).

## Summary (mean over cases)

| metric | baseline | no_judge | no_query_translation | no_rerank |
|---|---|---|---|---|
| cases | 28 | 28 | 28 | 28 |
| p@5 | 0.973 [n=27] | 1.000 [n=27] | 1.000 [n=24] | 0.993 |
| ndcg@5 | 0.821 | 0.770 | 0.457 | 0.780 |
| p@8 | 0.978 | 0.982 | 1.000 [n=24] | 0.994 |
| ndcg@8 | 0.827 | 0.802 | 0.366 | 0.774 |
| labeled@8 | 0.809 | 0.796 | 0.762 [n=27] | 0.787 |
| shortlist_p@15 | 0.786 | 0.786 | 0.555 [n=26] | 0.703 |
| shortlist_ndcg@15 | 0.642 | 0.642 | 0.263 | 0.602 |
| shortlist_labeled@15 | 0.743 | 0.743 | 0.670 | 0.733 |
| must_find_recall | 0.161 | 0.143 | 0.226 | 0.274 |
| must_find_retrieved | 0.696 | 0.661 | 0.387 | 0.696 |
| objective_coverage | 0.976 | 0.000 | 0.702 | 0.964 |
| constraints_met | 0.821 | 0.000 | 0.036 | 0.786 |
| diversity_met | 0.821 | 0.000 | 0.036 | 0.821 |
| dead_link_rate | 0.165 | 0.176 | 0.148 | 0.194 |
| dup_rate | 0.091 | 0.093 | 0.036 | 0.086 |
| stale_rate | 0.010 | 0.008 | 0.020 | 0.014 |
| selected | 7.5 | 7.6 | 2.7 | 7.3 |
| cost_usd | $0.218 | $0.000 | $0.138 | $0.220 |
| latency_s | 80.1 | 3.4 | 14.3 | 20.3 |
| search_calls | 6.7 | 0.0 | 1.9 | 2.1 |
| rerank_calls | 1.4 | 0.0 | 1.0 | 0.0 |
| total_cost_usd | $6.115 | $0.000 | $3.875 | $6.173 |
| failed | 0 | 0 | 0 | 0 |

`[n=…]`: cases with a value (the rest had no labels, objectives or pages).

**Label coverage is under 90% for baseline, no_judge, no_query_translation, no_rerank:** precision and nDCG there rest on few labels. Run `python -m evals.label --name baseline-2026-12` first.

## Ablations: what each step buys

- **no_judge**: the step adds ndcg@8 +0.025, shortlist_ndcg@15 +0.000, must_find_recall +0.018, for $+6.11 over 28 cases (search calls 6.7 vs 0.0).
- **no_query_translation**: the step adds ndcg@8 +0.460, shortlist_ndcg@15 +0.380, must_find_recall -0.065, for $+2.24 over 28 cases (search calls 6.7 vs 1.9).
- **no_rerank**: the step adds ndcg@8 +0.053, shortlist_ndcg@15 +0.040, must_find_recall -0.113, for $-0.06 over 28 cases (search calls 6.7 vs 2.1).

## Judge calibration

566 pages with both a judge score and a human label (target ~100 before trusting the judge for regression tests; auto labels are left out).

- Spearman ρ (judge 1–5 vs label 0–2): 0.606
- Cohen's κ, quadratic (judge mapped to 0–2): 0.611
- Gate (judge ≥ 3 vs label ≥ 1): accuracy 0.827, κ 0.588; 45 useless pages passed, 53 useful pages rejected

| human \ judge | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 121 | 16 | 29 |
| 1 | 26 | 11 | 12 |
| 2 | 27 | 74 | 250 |

## Cases: baseline

| case | status | sel | p@8 | ndcg@8 | labeled@8 | must-find | obj cov | $ |
|---|---|---|---|---|---|---|---|---|
| aws-ccp-ec2-pricing-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.288 |
| aws-ccp-global-infra-beginner | completed | 8 | 1.000 | 0.928 | 0.500 | 1.000 | 1.000 | $0.182 |
| aws-ccp-sg-nacl-beginner | completed | 8 | 1.000 | 0.473 | 0.375 | 0.000 | 1.000 | $0.255 |
| aws-ccp-shared-responsibility-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.203 |
| aws-saa-cost-storage-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | $0.268 |
| aws-saa-data-security-intermediate | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.148 |
| aws-saa-ha-ft-intermediate | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.172 |
| aws-saa-network-perf-advanced | completed | 8 | 1.000 | 0.947 | 1.000 | 0.000 | 1.000 | $0.259 |
| aws-saa-secure-access-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.219 |
| aws-saa-storage-perf-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | $0.204 |
| azure-ai102-agents-advanced | completed | 6 | 0.833 | 0.727 | 1.000 | 0.000 | 1.000 | $0.273 |
| azure-ai102-ai-search-intermediate | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.270 |
| azure-ai102-content-safety-beginner | completed | 8 | 1.000 | 0.906 | 0.500 | 1.000 | 0.667 | $0.185 |
| azure-ai102-manage-beginner | under_resourced | 5 | 1.000 | 0.746 | 1.000 | 0.000 | 1.000 | $0.269 |
| azure-ai102-rag-intermediate | completed | 8 | 1.000 | 0.567 | 0.500 | 0.000 | 1.000 | $0.200 |
| azure-az104-governance-beginner | completed | 8 | 1.000 | 0.698 | 0.500 | 0.000 | 1.000 | $0.158 |
| azure-az104-rbac-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.238 |
| azure-az104-storage-intermediate | completed | 7 | 0.667 | 0.671 | 0.429 | 0.500 | 1.000 | $0.184 |
| azure-az104-vnet-intermediate | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.185 |
| gcp-pca-operations-advanced | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.271 |
| gcp-pca-provisioning-intermediate | completed | 8 | 1.000 | 0.304 | 0.375 | 0.000 | 1.000 | $0.163 |
| gcp-pca-resources-intermediate | completed | 7 | 1.000 | 0.586 | 0.571 | 0.000 | 1.000 | $0.164 |
| gcp-pca-security-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.258 |
| tf-core-workflow-beginner | completed | 5 | 1.000 | 0.746 | 1.000 | 0.000 | 1.000 | $0.133 |
| tf-hcp-beginner | completed | 5 | 1.000 | 0.559 | 0.400 | 0.000 | 1.000 | $0.217 |
| tf-iac-concepts-beginner | completed | 8 | 1.000 | 0.705 | 0.500 | 0.000 | 1.000 | $0.195 |
| tf-modules-intermediate | completed | 6 | 1.000 | 0.836 | 1.000 | 0.000 | 1.000 | $0.268 |
| tf-remote-state-advanced | completed | 8 | 0.875 | 0.756 | 1.000 | 0.000 | 1.000 | $0.284 |

Must-finds not selected, by the furthest stage they reached: cheap_vet 18, missed 14, judge 4, vetted 1

- `aws-ccp-ec2-pricing-beginner` https://aws.amazon.com/ec2/pricing: vetted
- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html: cheap_vet
- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-network-acls.html: judge
- `aws-ccp-shared-responsibility-beginner` https://aws.amazon.com/compliance/shared-responsibility-model: cheap_vet
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/kms/latest/developerguide/overview.html: cheap_vet
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html: cheap_vet
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-options-in-the-cloud.html: cheap_vet
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/dns-failover.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/vpc/latest/tgw/what-is-transit-gateway.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/global-accelerator/latest/dg/what-is-global-accelerator.html: missed
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html: cheap_vet
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html: cheap_vet
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html: judge
- `azure-ai102-agents-advanced` https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview: cheap_vet
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search: missed
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/cognitive-search-working-with-skillsets: missed
- `azure-ai102-manage-beginner` https://learn.microsoft.com/en-us/azure/ai-services/authentication: cheap_vet
- `azure-ai102-rag-intermediate` https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/use-your-data: cheap_vet
- `azure-az104-governance-beginner` https://learn.microsoft.com/en-us/azure/governance/policy/overview: cheap_vet
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/overview: cheap_vet
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/rbac-and-directory-admin-roles: missed
- `azure-az104-storage-intermediate` https://learn.microsoft.com/en-us/azure/storage/common/storage-sas-overview: cheap_vet
- `azure-az104-vnet-intermediate` https://learn.microsoft.com/en-us/azure/virtual-network/virtual-network-peering-overview: cheap_vet
- `azure-az104-vnet-intermediate` https://learn.microsoft.com/en-us/azure/virtual-network/network-security-groups-overview: cheap_vet
- `gcp-pca-operations-advanced` https://sre.google/sre-book/service-level-objectives: missed
- `gcp-pca-provisioning-intermediate` https://docs.cloud.google.com/compute/docs/instance-groups: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/vpc/docs/shared-vpc: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/storage/docs/storage-classes: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/iam/docs/overview: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/vpc-service-controls/docs/overview: cheap_vet
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/intro/core-workflow: missed
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/cli/commands/plan: cheap_vet
- `tf-hcp-beginner` https://developer.hashicorp.com/terraform/cloud-docs: missed
- `tf-iac-concepts-beginner` https://developer.hashicorp.com/terraform/intro: judge
- `tf-modules-intermediate` https://developer.hashicorp.com/terraform/language/modules: judge
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/backend: cheap_vet
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/state/locking: missed

## Cases: no_judge

| case | status | sel | p@8 | ndcg@8 | labeled@8 | must-find | obj cov | $ |
|---|---|---|---|---|---|---|---|---|
| aws-ccp-ec2-pricing-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| aws-ccp-global-infra-beginner | under_resourced | 8 | 1.000 | 0.811 | 0.500 | 1.000 | 0.000 | $0.000 |
| aws-ccp-sg-nacl-beginner | under_resourced | 8 | 1.000 | 0.528 | 0.375 | 0.000 | 0.000 | $0.000 |
| aws-ccp-shared-responsibility-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| aws-saa-cost-storage-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | $0.000 |
| aws-saa-data-security-intermediate | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| aws-saa-ha-ft-intermediate | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| aws-saa-network-perf-advanced | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| aws-saa-secure-access-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| aws-saa-storage-perf-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | $0.000 |
| azure-ai102-agents-advanced | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| azure-ai102-ai-search-intermediate | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| azure-ai102-content-safety-beginner | under_resourced | 8 | 1.000 | 0.760 | 0.375 | 1.000 | 0.000 | $0.000 |
| azure-ai102-manage-beginner | under_resourced | 7 | 1.000 | 0.920 | 1.000 | 0.000 | 0.000 | $0.000 |
| azure-ai102-rag-intermediate | under_resourced | 8 | 1.000 | 0.490 | 0.500 | 0.000 | 0.000 | $0.000 |
| azure-az104-governance-beginner | under_resourced | 8 | 1.000 | 0.753 | 0.500 | 0.000 | 0.000 | $0.000 |
| azure-az104-rbac-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| azure-az104-storage-intermediate | under_resourced | 8 | 0.500 | 0.148 | 0.250 | 0.000 | 0.000 | $0.000 |
| azure-az104-vnet-intermediate | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| gcp-pca-operations-advanced | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | $0.000 |
| gcp-pca-provisioning-intermediate | under_resourced | 8 | 1.000 | 0.313 | 0.375 | 0.000 | 0.000 | $0.000 |
| gcp-pca-resources-intermediate | under_resourced | 8 | 1.000 | 0.399 | 0.500 | 0.000 | 0.000 | $0.000 |
| gcp-pca-security-beginner | under_resourced | 6 | 1.000 | 0.836 | 1.000 | 0.000 | 0.000 | $0.000 |
| tf-core-workflow-beginner | under_resourced | 7 | 1.000 | 0.920 | 1.000 | 0.000 | 0.000 | $0.000 |
| tf-hcp-beginner | under_resourced | 5 | 1.000 | 0.559 | 0.400 | 0.000 | 0.000 | $0.000 |
| tf-iac-concepts-beginner | under_resourced | 8 | 1.000 | 0.580 | 0.500 | 0.000 | 0.000 | $0.000 |
| tf-modules-intermediate | under_resourced | 3 | 1.000 | 0.539 | 1.000 | 0.000 | 0.000 | $0.000 |
| tf-remote-state-advanced | under_resourced | 8 | 1.000 | 0.894 | 1.000 | 0.000 | 0.000 | $0.000 |

Must-finds not selected, by the furthest stage they reached: cheap_vet 19, missed 15, judge 4

- `aws-ccp-ec2-pricing-beginner` https://aws.amazon.com/ec2/pricing: cheap_vet
- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html: cheap_vet
- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-network-acls.html: cheap_vet
- `aws-ccp-shared-responsibility-beginner` https://aws.amazon.com/compliance/shared-responsibility-model: cheap_vet
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/kms/latest/developerguide/overview.html: cheap_vet
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html: cheap_vet
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-options-in-the-cloud.html: cheap_vet
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/dns-failover.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/vpc/latest/tgw/what-is-transit-gateway.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/global-accelerator/latest/dg/what-is-global-accelerator.html: missed
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html: cheap_vet
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html: cheap_vet
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html: judge
- `azure-ai102-agents-advanced` https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview: cheap_vet
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search: missed
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/cognitive-search-working-with-skillsets: missed
- `azure-ai102-manage-beginner` https://learn.microsoft.com/en-us/azure/ai-services/authentication: missed
- `azure-ai102-rag-intermediate` https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/use-your-data: cheap_vet
- `azure-az104-governance-beginner` https://learn.microsoft.com/en-us/azure/governance/policy/overview: cheap_vet
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/overview: cheap_vet
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/rbac-and-directory-admin-roles: missed
- `azure-az104-storage-intermediate` https://learn.microsoft.com/en-us/azure/storage/common/storage-redundancy: judge
- `azure-az104-storage-intermediate` https://learn.microsoft.com/en-us/azure/storage/common/storage-sas-overview: cheap_vet
- `azure-az104-vnet-intermediate` https://learn.microsoft.com/en-us/azure/virtual-network/virtual-network-peering-overview: cheap_vet
- `azure-az104-vnet-intermediate` https://learn.microsoft.com/en-us/azure/virtual-network/network-security-groups-overview: cheap_vet
- `gcp-pca-operations-advanced` https://sre.google/sre-book/service-level-objectives: missed
- `gcp-pca-provisioning-intermediate` https://docs.cloud.google.com/compute/docs/instance-groups: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/vpc/docs/shared-vpc: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/storage/docs/storage-classes: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/iam/docs/overview: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/vpc-service-controls/docs/overview: cheap_vet
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/intro/core-workflow: missed
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/cli/commands/plan: cheap_vet
- `tf-hcp-beginner` https://developer.hashicorp.com/terraform/cloud-docs: missed
- `tf-iac-concepts-beginner` https://developer.hashicorp.com/terraform/intro: judge
- `tf-modules-intermediate` https://developer.hashicorp.com/terraform/language/modules: judge
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/backend: cheap_vet
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/state/locking: missed

## Cases: no_query_translation

| case | status | sel | p@8 | ndcg@8 | labeled@8 | must-find | obj cov | $ |
|---|---|---|---|---|---|---|---|---|
| aws-ccp-ec2-pricing-beginner | under_resourced | 5 | 1.000 | 0.639 | 1.000 | 0.000 | 1.000 | $0.199 |
| aws-ccp-global-infra-beginner | under_resourced | 4 | 1.000 | 0.390 | 0.250 | 1.000 | 1.000 | $0.174 |
| aws-ccp-sg-nacl-beginner | under_resourced | 8 | – | 0.000 | 0.000 | 0.000 | 1.000 | $0.156 |
| aws-ccp-shared-responsibility-beginner | under_resourced | 6 | 1.000 | 0.836 | 1.000 | 1.000 | 1.000 | $0.107 |
| aws-saa-cost-storage-beginner | under_resourced | 1 | 1.000 | 0.253 | 1.000 | 0.000 | 0.000 | $0.070 |
| aws-saa-data-security-intermediate | under_resourced | 1 | 1.000 | 0.084 | 1.000 | 0.000 | 0.000 | $0.140 |
| aws-saa-ha-ft-intermediate | under_resourced | 3 | 1.000 | 0.539 | 1.000 | 0.000 | 0.000 | $0.149 |
| aws-saa-network-perf-advanced | under_resourced | 1 | 1.000 | 0.253 | 1.000 | 0.000 | 0.333 | $0.051 |
| aws-saa-secure-access-beginner | under_resourced | 4 | 1.000 | 0.542 | 1.000 | 0.333 | 1.000 | $0.172 |
| aws-saa-storage-perf-beginner | under_resourced | 4 | 1.000 | 0.542 | 1.000 | 0.000 | 0.333 | $0.135 |
| azure-ai102-agents-advanced | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.000 | 0.667 | $0.211 |
| azure-ai102-ai-search-intermediate | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.000 | 0.333 | $0.123 |
| azure-ai102-content-safety-beginner | under_resourced | 2 | 1.000 | 0.390 | 0.500 | 1.000 | 1.000 | $0.176 |
| azure-ai102-manage-beginner | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.000 | 1.000 | $0.132 |
| azure-ai102-rag-intermediate | under_resourced | 3 | 1.000 | 0.303 | 0.333 | 1.000 | 1.000 | $0.147 |
| azure-az104-governance-beginner | under_resourced | 2 | 1.000 | 0.339 | 0.500 | 0.000 | 1.000 | $0.182 |
| azure-az104-rbac-beginner | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.500 | 1.000 | $0.161 |
| azure-az104-storage-intermediate | under_resourced | 3 | – | 0.000 | 0.000 | 0.000 | 0.333 | $0.128 |
| azure-az104-vnet-intermediate | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.000 | 1.000 | $0.074 |
| gcp-pca-operations-advanced | under_resourced | 0 | – | 0.000 | – | 0.000 | 0.000 | $0.149 |
| gcp-pca-provisioning-intermediate | under_resourced | 1 | 1.000 | 0.303 | 1.000 | 0.000 | 0.333 | $0.136 |
| gcp-pca-resources-intermediate | under_resourced | 1 | – | 0.000 | 0.000 | 0.000 | 0.333 | $0.067 |
| gcp-pca-security-beginner | completed | 6 | 1.000 | 0.836 | 1.000 | 0.000 | 1.000 | $0.140 |
| tf-core-workflow-beginner | under_resourced | 3 | 1.000 | 0.539 | 1.000 | 0.000 | 1.000 | $0.106 |
| tf-hcp-beginner | under_resourced | 2 | 1.000 | 0.246 | 0.500 | 1.000 | 1.000 | $0.154 |
| tf-iac-concepts-beginner | under_resourced | 2 | 1.000 | 0.339 | 0.500 | 0.000 | 1.000 | $0.174 |
| tf-modules-intermediate | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.000 | 1.000 | $0.098 |
| tf-remote-state-advanced | under_resourced | 2 | 1.000 | 0.413 | 1.000 | 0.500 | 1.000 | $0.164 |

Must-finds not selected, by the furthest stage they reached: missed 28, judge 6, rerank 1

- `aws-ccp-ec2-pricing-beginner` https://aws.amazon.com/ec2/pricing: missed
- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html: judge
- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-network-acls.html: judge
- `aws-saa-cost-storage-beginner` https://aws.amazon.com/s3/storage-classes: missed
- `aws-saa-cost-storage-beginner` https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lifecycle-mgmt.html: missed
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/kms/latest/developerguide/overview.html: missed
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html: missed
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/whitepapers/latest/disaster-recovery-workloads-on-aws/disaster-recovery-options-in-the-cloud.html: missed
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/dns-failover.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/vpc/latest/tgw/what-is-transit-gateway.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/global-accelerator/latest/dg/what-is-global-accelerator.html: missed
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html: missed
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html: missed
- `aws-saa-storage-perf-beginner` https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volume-types.html: missed
- `azure-ai102-agents-advanced` https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview: missed
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search: missed
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/cognitive-search-working-with-skillsets: missed
- `azure-ai102-manage-beginner` https://learn.microsoft.com/en-us/azure/ai-services/authentication: missed
- `azure-az104-governance-beginner` https://learn.microsoft.com/en-us/azure/governance/policy/overview: missed
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/overview: judge
- `azure-az104-storage-intermediate` https://learn.microsoft.com/en-us/azure/storage/common/storage-redundancy: missed
- `azure-az104-storage-intermediate` https://learn.microsoft.com/en-us/azure/storage/common/storage-sas-overview: missed
- `azure-az104-vnet-intermediate` https://learn.microsoft.com/en-us/azure/virtual-network/virtual-network-peering-overview: missed
- `azure-az104-vnet-intermediate` https://learn.microsoft.com/en-us/azure/virtual-network/network-security-groups-overview: missed
- `gcp-pca-operations-advanced` https://sre.google/sre-book/service-level-objectives: missed
- `gcp-pca-provisioning-intermediate` https://docs.cloud.google.com/compute/docs/instance-groups: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/vpc/docs/shared-vpc: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/storage/docs/storage-classes: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/iam/docs/overview: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/vpc-service-controls/docs/overview: missed
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/intro/core-workflow: judge
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/cli/commands/plan: missed
- `tf-iac-concepts-beginner` https://developer.hashicorp.com/terraform/intro: judge
- `tf-modules-intermediate` https://developer.hashicorp.com/terraform/language/modules: judge
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/state/locking: rerank

## Cases: no_rerank

| case | status | sel | p@8 | ndcg@8 | labeled@8 | must-find | obj cov | $ |
|---|---|---|---|---|---|---|---|---|
| aws-ccp-ec2-pricing-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | $0.188 |
| aws-ccp-global-infra-beginner | completed | 8 | 1.000 | 0.553 | 0.375 | 1.000 | 1.000 | $0.181 |
| aws-ccp-sg-nacl-beginner | completed | 8 | 1.000 | 0.658 | 0.500 | 0.500 | 1.000 | $0.221 |
| aws-ccp-shared-responsibility-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | $0.165 |
| aws-saa-cost-storage-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | $0.248 |
| aws-saa-data-security-intermediate | completed | 5 | 1.000 | 0.746 | 1.000 | 0.000 | 1.000 | $0.111 |
| aws-saa-ha-ft-intermediate | completed | 8 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | $0.185 |
| aws-saa-network-perf-advanced | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.281 |
| aws-saa-secure-access-beginner | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | $0.272 |
| aws-saa-storage-perf-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.270 |
| azure-ai102-agents-advanced | under_resourced | 7 | 1.000 | 0.920 | 1.000 | 0.000 | 0.667 | $0.267 |
| azure-ai102-ai-search-intermediate | completed | 8 | 1.000 | 0.759 | 1.000 | 0.000 | 1.000 | $0.200 |
| azure-ai102-content-safety-beginner | under_resourced | 8 | 1.000 | 0.660 | 0.375 | 0.000 | 0.667 | $0.269 |
| azure-ai102-manage-beginner | under_resourced | 5 | 1.000 | 0.673 | 1.000 | 0.000 | 0.667 | $0.284 |
| azure-ai102-rag-intermediate | completed | 7 | 1.000 | 0.580 | 0.571 | 0.000 | 1.000 | $0.187 |
| azure-az104-governance-beginner | completed | 8 | 1.000 | 0.611 | 0.500 | 0.000 | 1.000 | $0.197 |
| azure-az104-rbac-beginner | completed | 7 | 1.000 | 0.920 | 1.000 | 0.000 | 1.000 | $0.194 |
| azure-az104-storage-intermediate | completed | 6 | 1.000 | 0.498 | 0.333 | 0.500 | 1.000 | $0.233 |
| azure-az104-vnet-intermediate | completed | 7 | 1.000 | 0.920 | 1.000 | 1.000 | 1.000 | $0.167 |
| gcp-pca-operations-advanced | under_resourced | 8 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | $0.269 |
| gcp-pca-provisioning-intermediate | completed | 8 | 1.000 | 0.226 | 0.250 | 0.000 | 1.000 | $0.292 |
| gcp-pca-resources-intermediate | completed | 8 | 1.000 | 0.441 | 0.375 | 0.000 | 1.000 | $0.221 |
| gcp-pca-security-beginner | completed | 8 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | $0.158 |
| tf-core-workflow-beginner | completed | 5 | 1.000 | 0.746 | 1.000 | 0.500 | 1.000 | $0.118 |
| tf-hcp-beginner | completed | 6 | 1.000 | 0.805 | 0.500 | 0.000 | 1.000 | $0.179 |
| tf-iac-concepts-beginner | completed | 8 | 1.000 | 0.452 | 0.250 | 0.000 | 1.000 | $0.271 |
| tf-modules-intermediate | under_resourced | 7 | 1.000 | 0.920 | 1.000 | 0.000 | 1.000 | $0.267 |
| tf-remote-state-advanced | completed | 6 | 0.833 | 0.583 | 1.000 | 0.000 | 1.000 | $0.282 |

Must-finds not selected, by the furthest stage they reached: missed 14, cheap_vet 9, judge 5, rerank 1, vetted 1

- `aws-ccp-sg-nacl-beginner` https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html: judge
- `aws-saa-cost-storage-beginner` https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lifecycle-mgmt.html: cheap_vet
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/kms/latest/developerguide/overview.html: rerank
- `aws-saa-data-security-intermediate` https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html: cheap_vet
- `aws-saa-ha-ft-intermediate` https://docs.aws.amazon.com/Route53/latest/DeveloperGuide/dns-failover.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/vpc/latest/tgw/what-is-transit-gateway.html: missed
- `aws-saa-network-perf-advanced` https://docs.aws.amazon.com/global-accelerator/latest/dg/what-is-global-accelerator.html: missed
- `aws-saa-secure-access-beginner` https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html: cheap_vet
- `aws-saa-storage-perf-beginner` https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volume-types.html: cheap_vet
- `azure-ai102-agents-advanced` https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview: cheap_vet
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search: missed
- `azure-ai102-ai-search-intermediate` https://learn.microsoft.com/en-us/azure/search/cognitive-search-working-with-skillsets: missed
- `azure-ai102-content-safety-beginner` https://learn.microsoft.com/en-us/azure/ai-services/content-safety/overview: judge
- `azure-ai102-manage-beginner` https://learn.microsoft.com/en-us/azure/ai-services/authentication: vetted
- `azure-ai102-rag-intermediate` https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/use-your-data: judge
- `azure-az104-governance-beginner` https://learn.microsoft.com/en-us/azure/governance/policy/overview: judge
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/overview: cheap_vet
- `azure-az104-rbac-beginner` https://learn.microsoft.com/en-us/azure/role-based-access-control/rbac-and-directory-admin-roles: missed
- `azure-az104-storage-intermediate` https://learn.microsoft.com/en-us/azure/storage/common/storage-redundancy: judge
- `gcp-pca-operations-advanced` https://sre.google/sre-book/service-level-objectives: missed
- `gcp-pca-provisioning-intermediate` https://docs.cloud.google.com/compute/docs/instance-groups: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/vpc/docs/shared-vpc: missed
- `gcp-pca-resources-intermediate` https://docs.cloud.google.com/storage/docs/storage-classes: missed
- `gcp-pca-security-beginner` https://docs.cloud.google.com/iam/docs/overview: missed
- `tf-core-workflow-beginner` https://developer.hashicorp.com/terraform/intro/core-workflow: missed
- `tf-hcp-beginner` https://developer.hashicorp.com/terraform/cloud-docs: missed
- `tf-iac-concepts-beginner` https://developer.hashicorp.com/terraform/intro: cheap_vet
- `tf-modules-intermediate` https://developer.hashicorp.com/terraform/language/modules: cheap_vet
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/backend: cheap_vet
- `tf-remote-state-advanced` https://developer.hashicorp.com/terraform/language/state/locking: missed

## Pipeline settings

```json
{
 "query_gen_model": "claude-haiku-4-5",
 "judge_model": "claude-opus-5-5",
 "judge_effort": "medium",
 "reranker": "cohere",
 "rerank_top_n": 15,
 "judge_excerpt_words": 1500,
 "judge_min_relevance": 3,
 "score_weights": {
  "rerank": 0.3,
  "relevance": 0.3,
  "quality": 0.2,
  "authority": 0.2
 },
 "level_misfit_penalty": 0.15,
 "select": [
  5,
  8,
  2
 ],
 "mmr_lambda": 0.7,
 "coverage_weight": 0.1,
 "gap_fill_rounds": 2
}
```
