# Analysis of run `on1128`

24 months (2024-01 to 2025-12) × 3 hours (3:00, 8:00, 17:00, weekday) × 2 driver
sensitivities (1, 4), on each month's own Manhattan network. "Exact" curves use the exact
response (no sampling noise); seeds 0–2 sample 100,000 trips per deployment. Gaps are in
minutes squared (a gap g is about sqrt(2g) minutes of excess RMS ETA error per route).
Numbers below are medians over the 24 months unless a range is given.

## 1. The cluster reproduces the rehearsal

For the two months both runs share (2024-12, 2025-02), 14,616 gap-curve rows:

- 89% are bit-identical; feedback strength ρ is identical everywhere.
- Retraining's exact curves differ by at most 1e-26 (floating-point noise).
- The only real differences are cutting-plane exact curves, at most 0.0067: the LP solver
  (HiGHS) takes slightly different paths on Linux and macOS.

## 2. Feedback strength

| Hour | ρ, sensitivity 1 | ρ, sensitivity 4 |
|---|---|---|
| 3:00 | 0.004–0.056 | 0.010–0.25 |
| 8:00 | 1.19–1.97 | 2.78–4.24 |
| 17:00 | 1.08–1.50 | 3.60–5.06 |

Every peak-hour setting has ρ > 1, where retraining has no convergence guarantee.

## 3. Methods

Exact gap after the last deployment:

| Hour, sensitivity | Retraining | OGD mixture | Cutting-plane mixture |
|---|---|---|---|
| 3:00, 1 and 4 | ~1e-31 | ~1e-13 | ~1e-11 |
| 8:00, 1 | ~1e-31 | 2.7e-5 | 9.3e-11 |
| 8:00, 4 | **1.29** (0.33–2.51) | 1.4e-4 | ≤ 5e-10 |
| 17:00, 1 | ~1e-31 | 6.2e-5 | 1.2e-10 |
| 17:00, 4 | **1.95** (1.60–2.86) | 6.0e-4 | ≤ 1e-11 |

Deployments to reach a gap of 0.001 (exact):

| Hour, sensitivity | Retraining | OGD | Cutting plane |
|---|---|---|---|
| 8:00, 1 | 4 | 64 | 284 |
| 8:00, 4 | never | 251 | 284 |
| 17:00, 1 | 6 | 119 | 306 |
| 17:00, 4 | never | 1,076 | 284 |

- **Retraining** fails only at sensitivity 4 in the peaks (ρ 2.8–5.1): it settles into a gap
  of 1–3 and stays. At sensitivity 1 it converges in a handful of deployments even though
  ρ > 1, so ρ > 1 is not by itself fatal.
- **OGD** always converges, but its cost grows with feedback: 64 to 1,076 deployments for a
  gap of 0.001.
- **The cutting-plane mixture** needs a nearly constant 218–306 deployments, whatever the
  hour or feedback: its cost depends on the dimension (d = 181), not on ρ, as the paper
  predicts (d log(1/ε)). With weak feedback OGD is cheaper; under strong evening feedback
  the cutting plane needs a quarter of OGD's deployments.

### Negative gaps are allowed

1,634 cutting-plane rows (8:00 and 17:00, sensitivity 4) have a negative gap, down to
−0.022. The gap compares each model on the traffic it induces with the best single model on
the mixture's traffic, and a randomized mixture can beat every single model. Stable means a
gap ≤ 0. The stricter EVI gap (Definition 2; never below the gap) is ≥ 0 everywhere, and on
those rows at most about 1e-8: the mixtures are certified stable. Plots should show the EVI
gap, or state that values ≤ 0 mean stable.

## 4. Derandomizing (deploying the mixture's mean instead of the mixture)

| Hour, sensitivity | ρ | OGD: mixture → mean | Cutting plane: mixture → mean |
|---|---|---|---|
| 17:00, 1 | 1.31 | 7.4e-5 → 6.5e-9 | 3.0e-10 → 4.0e-11 |
| 17:00, 4 | 4.33 | 7.1e-4 → 4.4e-6 | −0.0036 → 0.0012 |
| 17:00, 16 | 9.57 | 1.7e-3 → 2.5e-5 | −0.0082 → 0.0107 |

The mean of the OGD mixture is more stable than the mixture at every ρ tested. The mean of
the cutting-plane mixture is just as good while ρ is moderate, but under strong feedback
(ρ ≈ 4–10) it loses about 0.001–0.01, because those mixtures rely on randomization. The
paper guarantees derandomization only for ρ ≤ 1; it held further for OGD here, a finding,
not a rule.

## 5. Verified MapReduce runs

12 runs (4 months at 17:00, sensitivity 4), every deployment a verified `route_job` job on
YARN. All 12 sit within a few percent of the same method on in-memory samples, and inside
their month's seed range.

| Month | Retraining (30) | OGD (100) | Cutting plane (100) |
|---|---|---|---|
| 2024-06 | 1.91 (1.94) | 0.0145 (0.0137) | 0.228 (0.236) |
| 2024-12 | 2.87 (2.83) | 0.0189 (0.0178) | 0.249 (0.239) |
| 2025-02 | 1.64 (1.61) | 0.0076 (0.0094) | 0.213 (0.218) |
| 2025-06 | 1.76 (1.74) | 0.0115 (0.0114) | 0.233 (0.234) |

Cluster gap (in-memory gap). About 55 s per verified job on an idle cluster, mostly YARN's
overhead for a small job.

The first cluster run of 2024-06 retraining gave 2.83, a corrupted read: it ran while the
master was killing `hadoop` clients, and the old retry path could read a reducer output
before all its files were in, so missing routes silently got free flow. The rerun with the
fixes gave 1.91 and replaced it (details in `PROVENANCE.md`). Every deployment now has to
count every trip in its input (`eefadca`), so an incomplete output fails instead of passing.
