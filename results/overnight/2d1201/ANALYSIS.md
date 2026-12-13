# Analysis of run `2d1201`

83 months (2019-02 to 2025-12) × 3 hours (3:00, 8:00, 17:00, weekday) × 4 driver
sensitivities (1, 2, 4, 8), on each month's own Manhattan network. "Exact" curves use the
exact response; seeds 0–2 sample 100,000 trips per deployment. Up to 1,800 deployments per
curve. Gaps are in minutes squared. Numbers are medians over the 83 months unless a range is
given. COVID months (2020-03 to 2021-06) are included; they are atypical (light traffic)
and are flagged wherever they stand out. Cutting-plane numbers use the re-scored curves for
2019–2023 (see `PROVENANCE.md`).

## 1. Feedback strength ρ

| Hour | Sens. 1 | Sens. 2 | Sens. 4 | Sens. 8 |
|---|---|---|---|---|
| 3:00 | 0.002–0.057 | 0.003–0.12 | 0.005–0.25 | 0.008–0.52 |
| 8:00 | 0.34–2.83 (1.64) | 0.65–5.0 (2.64) | 1.2–7.0 (3.74) | 2.1–8.7 (4.79) |
| 17:00 | 0.44–2.0 (1.36) | 0.80–3.7 (2.56) | 1.4–6.5 (4.53) | 2.2–10.5 (7.30) |

Range (median). The low ends of the peak-hour ranges are COVID months (e.g. 2020-04 at
17:00, sensitivity 4: ρ = 1.38, against 4–6 in other years).

## 2. Deployments to a gap of 0.001 (exact)

| Hour, sensitivity | Retraining | OGD | Cutting plane |
|---|---|---|---|
| 3:00, all | 1 | 1 | 218 |
| 8:00, 1 | 4 | 86 | 284 |
| 8:00, 2 | never (50 of 83) | 174 | 284 |
| 8:00, 4 | never (81 of 83) | 350 (12 not by 1,800) | 262 |
| 8:00, 8 | never (82 of 83) | 526 (15 not by 1,800) | 262 |
| 17:00, 1 | 6 | 108 | 306 |
| 17:00, 2 | never (79 of 83) | 284 | 306 |
| 17:00, 4 | never (82 of 83) | 966 | 262 |
| 17:00, 8 | never (83 of 83) | 1,406 (15 not by 1,800) | 240 |

"Never (n of 83)": the median month never reaches the target; n months do not. OGD's
unreached settings count as slower than every reached one in its median.

- Seven years confirm the 2024–2025 picture of `on1128`. **The cutting-plane mixture needs
  174–306 deployments in every one of the 996 settings**, whatever the year, hour or
  feedback. Its cost is set by the dimension (d = 181), not by ρ.
- **OGD** always improves but its cost grows with feedback: medians 86 → 526 (8:00) and
  108 → 1,406 (17:00) from sensitivity 1 to 8, and 43 settings do not reach 0.001 within
  1,800 deployments. From sensitivity 4 on, at both peak hours, the cutting plane is
  cheaper.
- **Retraining** converges only at sensitivity 1 in the peaks. From sensitivity 2 it fails
  in most months, and from 4 in nearly all: at sensitivities 4 and 8 it converges only in
  the COVID months 2020-04 and 2020-05 (ρ 1.2–2.1).

Before the re-score, two cutting-plane curves (2019-05 and 2021-09, 17:00, sensitivity 8)
showed 1,736 deployments; that was the stalled-LP fallback, and the true crossings are 262
and 218.

## 3. Derandomizing (deploying the mixture's mean)

Median gap, mixture → mean:

| Hour, sensitivity | ρ | OGD | Cutting plane |
|---|---|---|---|
| 8:00, 1 | 1.64 | 4.8e-5 → 2.4e-9 | 2.0e-10 → 3.0e-11 |
| 8:00, 4 | 3.74 | 2.2e-4 → 2.4e-7 | −6.2e-6 → 1.5e-8 |
| 8:00, 16 | 5.70 | 4.8e-4 → 3.6e-6 | −0.0046 → 0.0024 |
| 17:00, 1 | 1.36 | 6.5e-5 → 5.6e-9 | 3.2e-10 → 4.7e-11 |
| 17:00, 4 | 4.53 | 6.3e-4 → 4.0e-6 | −0.0068 → 0.0028 |
| 17:00, 16 | 10.2 | 1.6e-3 → 2.7e-5 | −0.0064 → 0.012 |

Same as `on1128`: the OGD mixture's mean is always more stable than the mixture; the
cutting-plane mixture's mean loses 0.002–0.012 under strong feedback, where its mixtures
rely on randomization (negative mixture gaps; the EVI gap stays at about 1e-8). At 3:00
both means are stable to 1e-12 or better.

## 4. Verified MapReduce runs

24 runs (8 months at 17:00, sensitivity 4), every deployment a verified `route_job` Hadoop
Streaming job on YARN, about 60–65 s per job.

| Month | ρ | Retraining (30) | OGD (100) | Cutting plane (100) |
|---|---|---|---|---|
| 2019-06 | 5.58 | 2.35 (2.41) | 0.0136 (0.0150) | 0.210 (0.214) |
| 2019-12 | 4.27 | 2.18 (2.16) | 0.0104 (0.0098) | 0.218 (0.216) |
| 2020-04 | 1.38 | 0.0051 (0.0114) | 0.0022 (0.0022) | 0.129 (0.128) |
| 2020-12 | 3.73 | 2.13 (2.12) | 0.0064 (0.0067) | 0.158 (0.153) |
| 2021-06 | 6.24 | 1.96 (1.92) | 0.0145 (0.0142) | 0.213 (0.224) |
| 2022-06 | 5.18 | 1.90 (1.87) | 0.0141 (0.0145) | 0.233 (0.226) |
| 2023-06 | 4.73 | 1.94 (1.93) | 0.0141 (0.0137) | 0.231 (0.232) |
| 2023-12 | 4.07 | 2.52 (2.54) | 0.0176 (0.0187) | 0.247 (0.246) |

Cluster gap (in-memory gap). Every run is within about 10% of the in-memory run, except
2020-04 retraining, where both gaps are near zero (0.005 against 0.011) and the difference
is sampling noise at 100,000 trips. In the COVID month 2020-04 (ρ = 1.38) retraining
converges; in every other month it stalls at a gap of about 2.
