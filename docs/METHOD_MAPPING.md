# Method-to-code mapping

This repository is an independent implementation based on the equations in the
supplied manuscript. The mapping below is
intended to make review and modification straightforward.

| Manuscript component | Equation(s) | Public implementation |
|---|---:|---|
| Context record | (1) | `schemas.ContextRecord`, `ud.extract_contexts` |
| Six role-labelled diagnostics | (2)-(3) | `schemas.EvidenceRecord.signed_vector` |
| Corpus functionalization | (4) | `corpus_features.compute_candidate_features` |
| Dependency fixation | (5) | `corpus_features.compute_candidate_features` |
| Head-selection dispersion | (6) | `corpus_features.compute_candidate_features` |
| Learner instability | (7) | `corpus_features.compute_candidate_features` |
| Reliability gate | (8) | `transport.aggregate_evidence` |
| Antisymmetric environment margin | (9)-(10) | `transport.GRAILTransport._environment_margins` |
| Robust shared margin | (11) | `transport.GRAILTransport._robust_shared` |
| Preference kernel | (12) | `transport.GRAILTransport._transition` |
| Teleportation | (13) | `transport.GRAILTransport._transition` |
| Stationary distribution | (14) | `transport.GRAILTransport._stationary` |
| Spectral control | (15) | `transport.GRAILTransport._transition` |
| Cycle consistency | (16) | `transport.GRAILTransport._cycle_loss` |
| Potential consistency | (17) | represented at inference by stationary potential; see note below |
| Cumulative-link decoder | (19)-(20) | `ordinal.OrdinalDecoder` |
| Split conformal sets | (21)-(22) | `conformal.SplitConformalOrdinal` |
| Pairwise objective | (23)-(25) | `transport.GRAILTransport._objective` |
| Curriculum priority | (26) | `curriculum.curriculum_priority` |

## Necessary reconstruction choices

The paper does not publish the original context-pair sampler, learned matrices
`W_v` and `W_x`, pair weights, direct LLM outputs, expert pair labels, data
splits, or exact optimizer source. The public implementation therefore uses the
following explicit choices:

1. Reliability-gated LLM and corpus vectors are concatenated as
   `[rho*v, (1-rho)*x]`; the rank projection is learned inside the pairwise
   objective. This keeps evidence uncollapsed until ranking while avoiding an
   unidentifiable two-matrix factorization.
2. Missing candidate/environment cells are mean-imputed with confidence 0.05.
   This is important for sparse diachronic data and makes missingness visible to
   uncertainty transport.
3. The robust shared margin solves the one-dimensional objective in Eq. (11)
   numerically for every pair.
4. Spectral control is enforced by convexly mixing the transition matrix with
   the uniform matrix until `||P - 11^T/n||_2 <= xi`.
5. Parameter fitting uses pairwise logistic loss, environment variance, cycle
   loss, and L2 regularization. The final potential is always obtained from the
   stationary transport operator.
6. Diachronic information is available as a feature and as a dataset
   environment. A token-time trajectory loss from Eq. (18) requires temporal
   annotations that are not included in the paper; the extension point is
   documented with the project materials.

These decisions are conservative, deterministic, and isolated in small
functions so they can be replaced when the original artifacts become available.
