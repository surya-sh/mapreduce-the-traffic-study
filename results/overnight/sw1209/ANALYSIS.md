# Analysis of sweep `sw1209`

How far does each method's cost go as feedback keeps growing? 24 months (2024–2025),
8:00 and 17:00, driver sensitivities 8 to 32, exact response, up to 4,000 deployments.
Medians over the 24 months; cutting-plane numbers use the re-scored curves
(`PROVENANCE.md`).

## Deployments to a gap of 0.001

| Hour, sensitivity | ρ (median) | Retraining | OGD | Cutting plane |
|---|---|---|---|---|
| 8:00, 8 | 4.5 | never | 363 | 265 |
| 8:00, 12 | 5.0 | never | 412 | 314 |
| 8:00, 16 | 5.4 | never | 510 | 314 |
| 8:00, 24 | 5.8 | never | 804 | 314 |
| 8:00, 32 | 5.9 | never | 1,000 | 265 |
| 17:00, 8 | 7.0 | never | 1,539 | 265 |
| 17:00, 12 | 8.6 | never | 2,078 | 265 |
| 17:00, 16 | 9.6 | never | 2,617 | 265 |
| 17:00, 24 | 10.7 | never | 3,254 (2 not by 4,000) | 265 |
| 17:00, 32 | 11.3 | never | 3,622 (9 not by 4,000) | 265 |

- **The cutting plane stays flat**: 216–314 deployments in all 240 settings, up to ρ ≈ 14.
- **OGD's cost keeps growing** with ρ: from 363 to 3,622 deployments, and 11 evening
  settings do not reach 0.001 within 4,000. At 17:00, sensitivity 32, the cutting plane
  needs one fourteenth of OGD's deployments.
- **Retraining** never reaches 0.001 in any of the 240 settings.

This is the paper's contrast (cost d log(1/ε) for the cutting plane against one that grows
with feedback for gradient methods), measured on a 181-route network.

Before the re-score, 40 of these cutting-plane crossings read 1,931–3,009 (2 never); that
was the stalled-LP fallback, not the method.

## Derandomizing

Run at sensitivities 1, 4 and 16 with 4,000 deployments. As in `2d1201`, the OGD mixture's
mean is always more stable than the mixture (at 17:00, sensitivity 16: 6.4e-4 → 3.8e-6),
while the cutting-plane mixture's mean loses about 0.001–0.011 under strong feedback
(17:00, sensitivity 16: −0.0082 → 0.011). Under weak feedback the cutting plane ends on a
single model, so there is nothing to derandomize. Its strong-feedback runs stop at about
2,600–2,900 deployments, where the region has no interior left (`3bab9e3`).
