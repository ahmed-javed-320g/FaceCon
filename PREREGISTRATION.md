# PREREGISTRATION: FaceCon, FYP-II Track A

**Frozen 2026-11-18, at commit `55a8b5d`, before any result of the analyses below
was read.** This file is not revised after results exist. If an analysis has to
deviate from it, the deviation is recorded in a dated addendum at the end and the
original text stays as written.

Every face in every analysis here is simulated, except the eye-colour check in §6,
which uses real people's genotypes and self-reported colours. No claim about real
faces follows from anything below.

A finding that SNPs add little, or that a method does not work, will be reported as
plainly as a positive one.

---

## 1. Primary measure

Gain in test R² from adding SNP features to covariates and ancestry principal
components: R²(model) − R²(`cov+PC`), where `cov+PC` is the ordinary least-squares
fit on sex, age, age², height, weight and ten genotype principal components, all fit
on the training split only (`gpu/controls.py`, `ladder`). Test R² is the mean over
the 50 shape dimensions. Raw R² is never the headline.

## 2. Baseline ladder

Rows as computed by `gpu/controls.py`: `mean`, `cov`, `cov+PC`, `cov+labels`,
`+SNP-PCA256`, `+SNP-screen`, `ORACLE`. With a non-additive configuration or
`--na-rows`, also `+SNP-screen-NA` (two-degree-of-freedom genotypic screen,
additive and heterozygote codes, top 1,500 SNPs) and `ORACLE-NA` (true causal SNPs,
additive + heterozygote + pair-product codes, the full design in every arm).

## 3. Controls and acceptance thresholds

Thresholds are the ones in `gpu/controls.py` (the `tests` dict at the end of `main`)
and `gpu/run_all.py` (`checks`) at the commit above. They are not changed after
results are seen; in particular the A3 literal 0.10 is not lowered.

| Check | Rule |
|---|---|
| A1 | genotypes permuted: no per-cohort 95% CI above 0, and \|mean delta\| ≤ 0.005 |
| A2 | genetic share 0: \|delta\| ≤ 0.01 |
| A3 | additive configs: `ORACLE` delta ≥ 0.10 and `+SNP-screen` CI > 0 in every cohort |
| A3-NA | non-additive configs: `ORACLE-NA` delta ≥ 0.10 and max(`+SNP-screen`, `+SNP-screen-NA`) CI > 0 in every cohort; the dosage-only A3 is then reported, not required |
| A1-NA, A2-NA | the same as A1 and A2 for the new rows (A2-NA covers `+SNP-screen-NA` and `ORACLE-NA`) |
| A4 | train, validation and test disjoint |
| C (neural) | with genotypes permuted, no network and no linear reference gains more than 0.01 over the demographic baseline |

## 4. Non-additive experiment (Phase 4)

Simulated panel (`config/real_match.yaml` design), five cohorts per arm (seeds
20261016 to 20261020), the same planted genetic share 0.20 in every arm.

| Arm | Config | dominance_frac | epistasis_frac |
|---|---|---|---|
| ADD | `real_match.yaml` | absent | absent |
| ADD-cal | `real_match.yaml --na-rows` | absent | absent |
| DOM | `na_dom.yaml` | 0.5 | 0.0 |
| EPI | `na_epi.yaml` | 0.0 | 0.5 |
| MIX | `na_mix.yaml` | 0.34 | 0.33 |
| NULL-NA | the null-share control inside every non-additive run | (arm's) | genetic share 0 |

Confirmatory, on the GPU machine: MIX on real 1000 Genomes genotypes
(`kg_na_mix.yaml`), linear path, five cohorts.

### Expected outcomes, written before any run

| Arm | `+SNP-screen` | `+SNP-screen-NA` | `ORACLE` | `ORACLE-NA` |
|---|---|---|---|---|
| ADD | baseline | ≈ baseline, small variance penalty | baseline | ≈ baseline − penalty |
| DOM | reduced | **clearly > screen** | reduced | ≈ full |
| EPI | ≈ 0 | ≈ 0 | ≈ 0 | **only this recovers** |
| MIX | reduced | between | reduced | ≈ full |

In the EPI arm, pairwise interaction is not reachable by any marginal screen at this
sample size. The conclusion there would be "non-additive signal is not reachable by
marginal screening", not "ridge is wrong".

### Primary comparison

On the MIX arm, at the same planted genetic share: is max(neural) − `ridge_demo_snp`
still negative when **both** are given non-additive-aware screened features
(`--features screen_na`)? Reported as the paired gap within replicate with a 95%
t interval, replicates being three independently generated MIX cohorts, each with
its own split and its own initialisation (`gpu/run_all.py --data-dirs`). Models: MLP
and Transformer at minimum; any architecture not run is named as not run.

### Secondary comparison

Does (`+SNP-screen-NA` − `+SNP-screen`) on DOM and MIX exceed its value on ADD-cal?

### Calibration rule for A3-NA

The ADD-cal arm measures the pure column-count penalty of `ORACLE-NA` (`ORACLE` −
`ORACLE-NA` on an additive target). The expectation is that it is small (about
0.02). A non-additive arm whose `ORACLE-NA` delta falls below 0.10 is reported as an
A3-NA **failure**, with the ADD-cal penalty printed beside it as the interpretation.
The threshold is not moved. If the measured penalty is larger than 0.02, that is
reported as a finding and the calibration test records the measured value with a
note, instead of being loosened silently.

### Validity conditions

The run counts only if: ADD reproduces `gpu/controls.json` to printed precision;
NULL-NA gives \|delta\| ≤ 0.01 on every new row; permutation returns the
demographic baseline.

## 5. RQ6 and RQ7 (descriptive)

RQ6: per-region, per-landmark and per-shape-dimension error, model against
demographic baseline, on the simulated cohort. RQ7: the same gain within each
ancestry group, with bootstrap 95% CIs. Where a CI spans both a meaningful gain and
none, the report says the group is too small to conclude anything. No subgroup is
singled out after the fact.

## 6. Eye colour against real self-reported labels (Harvard PGP)

The only real-label check in the project. Data: public Harvard Personal Genome
Project participants with a consumer genotype file and a self-reported eye colour.

- **Label mapping, fixed now:** blue or grey → blue; green or hazel →
  intermediate; brown or black → brown. If left and right eyes differ, or the text
  fits no category, the person is excluded and counted.
- **Model:** the HIrisPlex-S eye model in `src/appearance/` as it stands when the
  check runs. Coefficient provenance is reported with the result.
- **Inclusion:** all six eye markers (rs12913832, rs1800407, rs12896399,
  rs16891982, rs1393350, rs12203592) genotyped; one genotype file per person;
  alleles aligned with the same rules as the 1000 Genomes build.
- **Measures:** AUC for blue vs not-blue and brown vs not-brown (the measures the
  IrisPlex literature reports), and accuracy with call rate at the published 0.7
  probability threshold. Bootstrap 95% CIs over people.
- **Negative control:** 1,000 label shuffles; the observed AUC is reported with its
  shuffle percentile.
- **Reporting:** aggregates only. No per-person genotype or prediction is written
  to any committed file.
- Hair colour is exploratory, because consumer chips lack many MC1R markers. Skin
  colour is not tested; there is no survey label for it.

## 7. RQ4: published loci against matched-random panels

On 1000 Genomes genotypes, plant effects at the published Shaffer et al. (2016) lead
SNPs and their linkage neighbours. Measure the `cov+PC` gain of a ridge on the
published-loci panel against 100 random panels matched on panel size and allele
frequency bins, and report its percentile. **Control:** the same comparison on a
cohort whose effects are planted at random loci, where the published panel should
sit near the median. This tests the panel machinery and nothing about real faces.

## 8. FLAME fitting (Phase 6)

On synthetic scans with known shape parameters: mean vertex error in millimetres,
noise-free, at most 1.0 mm. **Control:** fitting a random mesh of the same size
must give an error at least five times larger. Reported in millimetres.

---

## Disclosure: what was seen before freezing

Engineering smoke runs, made to check the code worked, not to estimate anything:

- One cohort of 1,200 people (seed 20261016), `ladder(na_rows=True)`:
  - additive design: `+SNP-screen` +0.109, `+SNP-screen-NA` +0.077, `ORACLE` +0.124, `ORACLE-NA` +0.082;
  - MIX design: `+SNP-screen` +0.015, `+SNP-screen-NA` +0.018, `ORACLE` +0.033, `ORACLE-NA` +0.083;
  - permuted `+SNP-screen-NA`: −0.002 and −0.001.
- Replicate-mode smoke on the existing additive cohort (two split seeds, MLP, 30
  epochs): gap −0.070.
- Generator unit tests at n = 1,500 and 6,000 (planted shares realised).

These were at a sample size different from the experiment, so they predict the
direction but not the size of the Phase 4 numbers. Nothing above was changed because
of them: the expectation table and the thresholds are the ones written in the work
order before any code ran.

---

## Addenda

Each entry records something the protocol above got wrong, or did not anticipate, after
the result was seen. No threshold above has been changed. Entries are append-only.

### A1 — the ORACLE-NA calibration penalty is larger than expected (0.032, not 0.02)

§4 expected ORACLE-NA to sit below ORACLE on an additive target by about 0.02 R², the
cost of fitting dominance and interaction columns that carry no signal. Measured:

| measurement | penalty (R²) |
|---|---|
| single cohort, seed 20261016 (`tests/test_nonadditive.py`) | +0.0318 |
| mean over the 5 cohorts of `gpu/controls_na_addcal.json` | +0.0301 |

Per the calibration rule frozen in §4 ("if the measured penalty is larger than 0.02,
that is reported as a finding and the calibration test records the measured value with a
note, instead of being loosened silently"), the 0.02 figure stands as the record of what
was expected and the test now records +0.0318 with a tolerance of 0.004.

Consequence, carried into the report: ORACLE-NA is **not** a drop-in replacement for
ORACLE. The two are compared only within an arm, never across arms, and a lower
ORACLE-NA than ORACLE on an additive target is the expected direction, not a failure.
The penalty is well below the gains the NA rows produce where the architecture is
actually non-additive (+0.055 on DOM, +0.032 on MIX for the screen; the NA oracle gains
0.148 over cov+PC on MIX against the dosage oracle's 0.058), so those gains are not an
artefact of the extra columns. The penalty's size is why it has to be stated: a reader
comparing ORACLE-NA on MIX against ORACLE on ADD would otherwise read a 0.03 modelling
cost as a 0.03 loss of signal.

### A2 — the 2-df screen loses on the pure-epistasis arm

§4 expected the NA screen to beat the additive screen on every non-additive arm. It does
on DOM (0.4107 → 0.4656) and MIX (0.3669 → 0.3988), but **not** on EPI
(0.3815 → 0.3638, i.e. −0.0177). This was not anticipated and is reported as found.

The reason is a property of the screen, not a bug: the per-SNP 2-df score tests a
genotype's own het deviation, so it has power against dominance and none against a
pairwise A×A product whose marginals are flat. On EPI the extra column per SNP is
therefore noise, and it costs what A1 above measures. The pre-registered expectation
table was wrong to treat "non-additive" as one case. ORACLE-NA, which is given the true
interaction pairs, recovers the signal on EPI (0.4591) just as on the other arms, which
is what isolates the cause to the screen's power rather than to the representation.

No new row or screen was added in response: a pair-aware screen is named as future work
in the report and is not run here, because designing it after seeing this result would
make its result unpublishable under this protocol.

### A3 — "error" for the FLAME random-mesh control means fit residual

§8 asks that the random-mesh control show an error "≥5×" the face fit's. For a mesh of
per-vertex noise there is no true β to compare against, so "error" cannot mean the
vertex error used for the recovery check. The quantity reported for both is the mean
symmetric nearest-neighbour **fit residual** between the scan points and the fitted face
region. Measured on the noise-free condition: 0.264 mm for a real face against 2.280 mm
for the control, a ratio of 8.6×. This is a clarification of an ambiguous term in the
protocol, decided by what the control can be measured on at all, not a change of the
threshold.

### A4 — smoke-run disclosure

The fitter in `gpu/flame_fit.py` was rewritten before its validation was run, and two
intermediate versions were run on 3 scans each while diagnosing why the first version
failed both §8 checks (warm start from the mean-face pose, and a resampled chamfer whose
gradient was noise). Those runs informed the optimiser's design — alternating closed-form
warm start, ICP correspondences, averaged convergence window — and the ridge weight was
then set by the MAP rule σ²/L rather than by hand. No §8 threshold was consulted in
choosing any of them, and the reported numbers come from the single full 12-scan run.

### A5 — the A3-NA positive control fails on the 1000 Genomes mixed arm (0.090, bound 0.10)

Section 4 requires, as a positive control, that ORACLE-NA gain at least 0.10 in $R^2$ over
cov+PC wherever the architecture is non-additive. On the simulated panel it gains 0.148
and passes. On the 1000 Genomes mixed cohort (`gpu/controls_kg_na_mix.json`, 5 seeds) it
gains **0.090** and the check FAILS. The threshold is not loosened and the arm is not
dropped; the failure is reported here and in the report.

What did and did not hold on that cohort:

| | simulated panel | 1000 Genomes |
|---|---|---|
| ORACLE (additive codes) | +0.0581 | +0.0380 |
| ORACLE-NA (true codes and pairs) | +0.1477 | +0.0900 |
| ratio | 2.54x | 2.37x |
| +SNP-screen / +SNP-screen-NA | +0.0565 / +0.0884 | +0.0270 / +0.0440 |
| A1, A2, A1-NA, A2-NA (negative controls) | pass | pass |
| A3-NA (positive control) | pass | **fail** |

The scientific claim the arm was built to test is unaffected and in fact replicates: the
additive oracle recovers 42 per cent of what the correctly coded oracle recovers on real
genotypes, against 39 per cent on the simulated panel. Every negative control is clean
(permuted -0.001 to -0.002, null share -0.000 to -0.006). What fails is the absolute
strength of the positive control, not the comparison between rows.

The most likely cause is power, and it is stated as a hypothesis rather than a
conclusion because it was not tested. The 1000 Genomes cohort has 1,801 training
subjects against the simulated panel's 1,802, but twice the causal SNPs (300 against
150), so ORACLE-NA estimates roughly twice as many parameters -- additive, dominance and
interaction terms for each causal SNP -- from the same amount of data. The planted share
is 0.20 in both. A cohort with 150 causal SNPs on 1000 Genomes genotypes, or a larger
training split, would distinguish a power limit from something structural about real
linkage; neither was run, and the threshold stays at 0.10 until one is.

Consequence for the report: the 1000 Genomes mixed arm is reported with its positive
control marked failed, and its numbers are used only for the within-arm comparison
between additive and correctly coded rows, never as a measure of how much signal is
recoverable from real genotypes. The dosage-only A3 also reports "no" on this arm, which
is the pre-declared informational outcome for a non-additive architecture and not a
second failure.

### A6 — the primary comparison, resolved against the neural models

Section 4's primary comparison is the best neural model minus `ridge_demo_snp` on
`screen_na`, paired across three independently generated mixed-architecture cohorts. It
resolves at **$-0.065$**, $t$ interval $[-0.070, -0.061]$; the secondary comparison on
`screen` resolves at $-0.038$, $[-0.050, -0.027]$. The ridge wins both, and the gap is
wider on the representation that carries the non-additive information.

This is recorded as an addendum because the pre-registration's expectation table listed
this as the comparison the neural models were most likely to win, the reasoning being
that removing the linear model's correct specification would remove its advantage. It
did not. Nothing was changed in response: the comparison, the cohorts, the feature sets
and the models are exactly as frozen, and the three cohorts were generated before any
model was run.

Two observations that were not pre-registered and are therefore reported as
observations rather than tested claims. The transformer scores $+0.306$ on real and
$+0.304$ on permuted genotypes, and $+0.306$ on both feature sets, so at this sample
size it is drawing no usable signal from the genotypes at all and its score is the
covariates. The MLP does use the genotypes, losing $0.075$ when they are permuted, but
on additive features finishes below a demographics-only model. Both would need their own
pre-registered test before either is claimed as a finding.

All four permuted negative controls pass.

### A7 — RQ4 is underpowered by construction, and both runs of it are void

Section 7 specifies a ridge on the published-loci panel scored against matched-random
panels. Two runs were attempted on the 1000 Genomes cohort and **neither is reportable**.

The first used a fixed ridge penalty below the project's own grid, so every panel --
published and random alike -- scored about 0.12 below the covariate baseline, and the
arm containing the very SNPs the effects were planted on reached only the 53rd
percentile. The second fixed the penalty but still failed its positive control: the
leads-only arm, whose SNPs carry the planted effects by construction, reached the 81st
percentile against a required 95th.

The cause is arithmetic, not implementation. Each of the 14 published loci affects
exactly one of the 20 anthropometric measures, explaining on average 0.010 of that one
measure. A score that averages R² across all 20 therefore has a ceiling of about
14/20 x 0.010 = 0.007, against a random-panel noise standard deviation of 0.0033 -- under
two standard deviations before any estimation loss, and nothing at all once a few hundred
columns are fitted to 1,801 subjects. The observed leads-only excess over the random mean,
+0.0027, is the right sign and roughly the predicted size.

**RQ4 as pre-registered cannot detect the effects this generator plants.** The protocol
was written without checking that its measure could see its own signal. No further
variant was run: adjusting the scoring after seeing which version failed, until one
passes, is exactly the practice this document exists to prevent. The question RQ4
approximates is already answered elsewhere and properly powered, by the locus-recovery
check (14/14 detected under Bonferroni, zero false positives among 246 non-injected
pairs), which tests each locus against its own measure rather than against a 20-measure
average.

Recorded as a limitation, not as a null result about published loci.

### A8 — the PGP eye-colour check could not be run: the data source is not serving

Section 7's eye-colour check against the Harvard PGP is implemented
(`scripts/pgp_download.py`, `scripts/pgp_eye_check.py`) and the analysis path was
validated end to end on a stand-in cohort: it is direction-sensitive (AUC 0.995 with
labels correctly oriented, 0.000 reversed) and its 1000-shuffle null sits on 0.5. It has
**not been run on real PGP data**, because the site no longer serves it.

Observed directly, with `scripts/pgp_probe.py`, which issues one request per URL and
follows no redirects. Two independent faults:

1. `my.pgp-hms.org` presents a Let's Encrypt certificate whose only subject is
   `my.personalgenomes.org`, so requests to the canonical host fail hostname
   verification. This one is survivable: the downloader pins verification to the name
   the certificate carries, which was tested offline against a local TLS server
   (correct name accepted, wrong name and untrusted issuer both refused).
2. Fatal, and the reason the check cannot run: **every URL on `my.pgp-hms.org` returns
   301 to itself.** `/users` redirects to `/users`, `/` to `/`, and so on, over both
   HTTPS and plain HTTP, with browser and non-browser user agents alike. A target
   identical to the request is the signature of an origin behind a load balancer that
   does not know the connection is already TLS and applies its http-to-https rule
   unconditionally. `my.personalgenomes.org` is not in a cycle with it; it forwards once
   to `my.pgp-hms.org`, which then loops on itself.

No client can resolve a server that redirects every request to itself, so this is not a
limitation of our implementation and no further attempt is warranted.

This matters beyond one unrun check. openSNP, the other open source pairing genotypes
with self-reported phenotypes, shut down permanently in April 2025. The open
genotype-plus-phenotype ecosystem that an independent validation of a published
appearance model depends on has largely disappeared. FaceCon therefore reports the
HIrisPlex-S component as integrated and reproducing the official calculator, and makes
**no claim whatever about its accuracy on real people** -- not as a matter of scope, but
because no open cohort remained on which to test it.

---

## FYP-II extensions, frozen 2026-11-28 before any of their results existed

A9 to A11 are not corrections of the protocol above: they are three new analyses,
specified here in full before their code had produced a single number. Everything in
§1 to §3 applies to them unchanged. Disclosure: before freezing, one existing ladder
run on `na_epi.yaml` seed 20261016 was repeated to time it (20 s); it printed only
rows already reported in `gpu/controls_na_epi.json`. No pair-screen, power-mirror or
ancestry-transfer number had been computed.

### A9 — a screen that finds interacting pairs without being told them (`gpu/pair_screen.py`)

Question: A2 showed that a per-SNP screen cannot reach SNP × SNP signal. Can a
two-stage screen that searches for pairs itself recover part of it, without inventing
signal where there is none?

Method, fixed here:
1. Stage 1: the existing 1-df screen ranks SNPs on the training split; the top
   **K1 = 300** are kept.
2. Stage 2: every pair among them (44,850 pairs) is scored on the training split by
   Σ over the 50 dimensions of corr²(product, shape residual), where the product is of
   the two SNPs' cov+PC-residualised, standardised dosages, and the residual is the
   shape after cov+PC. The top **300** pairs are kept, ranked.
3. Row `+SNP-screen-PAIR`: ridge on [the `+SNP-screen-NA` columns, then the top `p`
   pair products], with `k` from the existing `KS_NA` grid, `p` from
   **{0, 25, 75, 150, 300}** and alpha from `ALPHAS`, all chosen on validation only.
   p = 0 nests `+SNP-screen-NA`, so the row can only add pairs if validation says so.
4. The whole pipeline, both stages included, is re-run under genotype permutation and
   under a null genetic share.

Arms: ADD (`real_match.yaml`), DOM, EPI, MIX, five cohorts each (seeds 20261016 to
20261020), the null share on the first three. Output: `gpu/pair_screen_<arm>.json`.

Primary measure: per cohort, ΔR²(`+SNP-screen-PAIR`) − ΔR²(`+SNP-screen-NA`), on EPI.
Reported as the mean over five cohorts with a 95% t interval.

Checks, decided now:

| Check | Rule |
|---|---|
| P1 (negative) | permuted genotypes: `+SNP-screen-PAIR` gains over cov+PC have no per-cohort 95% CI above 0 and \|mean\| ≤ 0.005, in every arm |
| P2 (negative) | null share: \|mean ΔR²(`+SNP-screen-PAIR`)\| ≤ 0.01, in every arm |
| P3 (false discovery) | ADD and DOM, where no pair is planted: \|mean(PAIR − NA)\| ≤ 0.01 |
| P4 (positive, recovery) | EPI and MIX: precision of the top 75 pairs against the 75 planted pairs is at least 10× the chance rate (75 / 44,850 = 0.17 %) in every cohort |
| Primary | EPI: the 95% t interval of PAIR − NA lies above 0 |

Expected, written now: P1 to P3 pass. P4 passes on EPI, because the planted pairs
are among the causal SNPs, which also carry additive effects and so reach stage 1.
The primary gain is positive but well short of the gap to ORACLE-NA, because stage 1
will miss some causal SNPs and each missed SNP loses every pair it is in. MIX gains
less than EPI. If the primary interval includes 0 the conclusion is "a two-stage pair
screen does not recover interaction signal at N = 3,118", stated as plainly as a
positive one.

### A10 — is A5's failed positive control a matter of power?

A5 hypothesised that ORACLE-NA fell below 0.10 on the 1000 Genomes mixed arm because
it estimates parameters for 300 causal SNPs, against 150 on the simulated panel. Two
changes separate these: genotype source and causal count, and the kg arm also spreads
each SNP over 5 of 50 dimensions. The test varies one factor at a time:

| Cell | Genotypes | Causal SNPs | Dims per SNP | Config | Where |
|---|---|---|---|---|---|
| S150 | simulated | 150 | 5 | `na_mix_d5.yaml` | here |
| S300 | simulated | 300 | 5 | `na_mix_c300_d5.yaml` | here |
| K150 | 1000 Genomes | 150 | 5 | `kg_na_mix_c150.yaml` | GPU machine |
| K300 | 1000 Genomes | 300 | 5 | existing `controls_kg_na_mix.json` | done (0.090) |
| K300-S85 | 1000 Genomes | 300 | 5 | `kg_na_mix_split85.yaml`, train 0.85 / val 0.075 / test 0.075 | GPU machine |

Each is run with `python -m gpu.controls`, five cohorts, and judged by the unchanged
A3-NA rule (ORACLE-NA ≥ 0.10 and a screen CI > 0 in every cohort). The 0.10 literal is
not moved.

Reading, decided now: the power hypothesis is **supported** if K150 passes A3-NA,
and is further supported if S300 falls clearly below S150 (by more than 0.02). It is
**contradicted** if K150 also fails while S150 passes: then the cause is something
about real genotypes (linkage, frequencies), not the count. K300-S85 is secondary:
its test set is half the size, so its result is reported but does not decide the
question by itself. Until K150 is run the hypothesis stays a hypothesis.

### A11 — does a model trained without an ancestry transfer to it? (`gpu/ancestry_transfer.py`)

Question: real face-genetics cohorts are mostly European. On real 1000 Genomes
genotypes, with the same planted effects in every population, how much of the
genetic gain survives when the test population's ancestry was absent from training?
Because effects are identical by construction, any loss comes only from differences
in allele frequency and linkage, which is the mechanism this can isolate. It says
nothing about whether real effects differ between populations.

Design: for each 1000 Genomes super-population g and each seed (3 seeds):
- IN: five-fold split stratified by super-population over everyone; within the
  training folds 15 % is held out for validation; g's members are scored when they
  are in the test fold, so every member of g is scored once.
- OUT: train and validate only on people not in g; score every member of g.
- The training-set size is matched between IN and OUT by subsampling the larger.
- Rows: cov+PC, `+SNP-screen`, ORACLE (true causal SNPs). Reported per group:
  ΔR² over cov+PC for IN and OUT on the same people, and portability = OUT / IN.
- Two modes: causal SNPs visible (`kg.yaml`), and hidden (`--hide-causal`), where
  signal can only come through neighbours in linkage.

Checks:

| Check | Rule |
|---|---|
| T1 (negative) | OUT with permuted genotypes: \|mean ΔR²(`+SNP-screen`)\| ≤ 0.005 per group |
| T2 (positive) | IN ORACLE ΔR² > 0 for every group with a 95% CI above 0 |

Expected, written now: with causal SNPs visible, portability is high (≥ 0.7) in every
group, because the right SNPs are in the features everywhere. With them hidden,
portability falls, and most for AFR, whose shorter linkage makes neighbours poorer
proxies. Each group has about 350 to 670 people, so per-group intervals will be wide;
a group whose IN screen gain has a CI touching 0 is reported as "not estimable",
without a portability ratio.

The simulated panel (`real_match.yaml`, three synthetic groups, unlinked SNPs) is
run here first as a check of the machinery only. With no linkage, hidden-causal mode
is meaningless and is not run; portability there is expected to be high (≥ 0.8),
because the only difference between groups is allele frequency.

### A12 — results of A9: the pair screen finds the planted pairs and invents none

`gpu/pair_screen_{add,dom,epi,mix}.json`, five cohorts each. Gains over cov+PC:

| Arm | +SNP-screen-NA | +SNP-screen-PAIR | PAIR − NA, t95 | ORACLE-NA | gap to ORACLE-NA closed | precision, top 75 |
|---|---|---|---|---|---|---|
| ADD | +0.1501 | +0.1501 | −0.0000 | +0.1429 | — | — (none planted) |
| DOM | +0.1536 | +0.1536 | −0.0000 | +0.1451 | — | — (none planted) |
| EPI | +0.0523 | +0.1320 | **+0.0798 [+0.0745, +0.0850]** | +0.1475 | 84 % | 0.904 (chance 0.0017) |
| MIX | +0.0884 | +0.1369 | +0.0485 [+0.0463, +0.0507] | +0.1477 | 82 % | 0.853 |

Every check passes: P1 (permuted −0.0016 to −0.0017, no CI above 0) and P2 (null share
−0.0018) in all four arms; P3 on ADD and DOM, where validation chose zero pairs in every
cohort; P4 on EPI and MIX; and the primary interval on EPI lies above 0.

Against the expectations written in A9: the direction, the ordering (EPI > MIX) and the
clean controls were as predicted. The size was not: the expectation was a gain "well
short of the gap to ORACLE-NA", and the screen closed 84 % of it. The reason is visible
in the stored diagnostics, and it limits what the result means: stage 1 kept 96 to 100 %
of the causal SNPs, so 67 to 75 of the 75 planted pairs were reachable. That is easy on
this panel, where SNPs are unlinked and each causal SNP also carries an additive effect
large enough to rank it. On correlated real genotypes, with 100,000 SNPs and the causal
ones possibly untyped, stage 1 will be harder, and this result does not say how much
harder. The conclusion is therefore "a fixed two-stage pair screen recovers most planted
interaction signal on the simulated panel without inventing any", not that interaction
signal is recoverable in general. A replication on the 1000 Genomes mixed arm, with the
method exactly as frozen in A9, is added to the runbook (R2.4) after seeing these
results; it changes no parameter.

Disclosure, a bug fixed after the run: the first version of the driver decided whether
pairs were planted by whether the cohort stored any, and the DOM arm stores pairs with
zero weight. It therefore applied P4 and the primary check to DOM and printed FAIL for
both. A9 assigns DOM to P3 only. The classification was corrected to "epistasis share
above zero", and DOM's checks were recomputed from the stored numbers; no number was
rerun or changed, and the file says so in its `note` field.

### A13 — results of A10 on the simulated mirror: the power explanation is supported, not yet decided

`gpu/controls_na_mix_d5.json` (S150), `gpu/controls_na_mix_c300_d5.json` (S300):

| Cell | ORACLE-NA | +SNP-screen-NA | A3-NA |
|---|---|---|---|
| S150, simulated, 150 causal, 5 dims | +0.144 | +0.084 | pass |
| S300, simulated, 300 causal, 5 dims | +0.106 | +0.050 | pass |
| K300, 1000 Genomes, 300 causal, 5 dims (A5) | +0.090 | +0.044 | fail |

Doubling the causal SNPs costs ORACLE-NA 0.038 at the same planted share, more than the
0.02 that A10 set as "clearly below", so the mirror supports the power explanation. It
also apportions A5's shortfall: of the 0.054 between S150 and K300, about 0.038 is the
causal count and 0.016 is what remains for real genotypes. All negative controls pass in
both cells. The decisive cell, K150, needs the 1000 Genomes file and is in the runbook
(R2.1); until it is run A5 stays a supported hypothesis, not a conclusion, and the 0.10
threshold is unchanged.

### A14 — results of A11 on the simulated panel: the machinery works

`gpu/ancestry_transfer_sim.json`, three synthetic groups, three seeds, common training
size 1,737. Screen gain over cov+PC on the same people, trained with their group (IN) and
without it (OUT):

| Group | n | IN | OUT | portability | ORACLE portability | permuted OUT |
|---|---|---|---|---|---|---|
| group0 | 1,075 | +0.187 | +0.209 | 1.12 | 1.11 | −0.001 |
| group1 | 1,019 | +0.187 | +0.182 | 0.97 | 0.99 | −0.001 |
| group2 | 1,024 | +0.186 | +0.178 | 0.95 | 1.04 | −0.001 |

T1 and T2 pass for every group, and portability is at or above the expected 0.8, as
predicted for unlinked SNPs whose groups differ only in allele frequency. A portability
above 1 for group0 is within seed-to-seed noise; it means only that this check cannot
see a loss of a few hundredths. This is a check of the code, not a finding: the question
A11 asks needs linkage, and the 1000 Genomes runs (visible and hidden causal SNPs) are in
the runbook (R2.2).

---

## GPU round 2 results (1000 Genomes, run 2026-11-28 on the GPU machine)

Files: `gpu/controls_kg_na_mix_c150.json`, `gpu/controls_kg_na_mix_split85.json`,
`gpu/pair_screen_kg_mix.json`, `gpu/ancestry_transfer_kg.json`,
`gpu/ancestry_transfer_kg_hidden.json`; console logs in `gpu/logs_round2/`.

Disclosure about the runner's summary: `scripts/gpu_round2.ps1` printed "all required
checks pass" for the pair and transfer steps although both printed FAIL lines. The
summary was built from exit codes, and `gpu.pair_screen` and `gpu.ancestry_transfer`
exited 0 whatever their checks said. The checks themselves were computed and stored
correctly. Both drivers now exit 1 when any check fails, as `gpu.controls` does. The
logs are stored as printed, misleading summary lines included.

### A15 — A10 decided: A5's failure was a matter of power

| Cell | ORACLE-NA | +SNP-screen-NA | A3-NA |
|---|---|---|---|
| S150, simulated, 150 causal (A13) | +0.144 | +0.084 | pass |
| **K150, 1000 Genomes, 150 causal** | **+0.126** | +0.066 | **pass** |
| S300, simulated, 300 causal (A13) | +0.106 | +0.050 | pass |
| K300, 1000 Genomes, 300 causal (A5) | +0.090 | +0.044 | fail |
| K300-S85, 1000 Genomes, 300 causal, train 0.85 | +0.097 | +0.052 | fail |

By the reading fixed in A10, K150 passing **supports** the power hypothesis: with 150
causal SNPs the real-genotype arm passes the unchanged 0.10 threshold, with every
negative control passing (permuted −0.001 and −0.002, null share −0.001 to −0.003).
The two factors are also nearly additive: real genotypes cost 0.018 at 150 causal SNPs
and 0.016 at 300, and doubling the causal count costs 0.038 on simulated genotypes and
0.036 on real ones. A5's failure is therefore explained by the doubled causal count,
plus a small, consistent cost of real genotypes. K300-S85 (secondary, test set half
the size) gains 0.007 from 21 % more training people and still fails: a larger split
alone does not rescue the 300-SNP arm. The 0.10 literal was not moved.

### A16 — A9 replication on real genotypes: the pair screen does not carry over

`gpu/pair_screen_kg_mix.json`, the method exactly as frozen in A9:

| Measure | Simulated MIX (A12) | 1000 Genomes MIX |
|---|---|---|
| stage 1 keeps causal SNPs | 98–100 % | 37–42 % |
| planted pairs reachable | 71–75 of 75 | 24–36 of 150 |
| precision of top 75 pairs (chance) | 0.85 (0.0017) | 0.20 (0.0033) |
| PAIR − NA, t95 | +0.049 [+0.046, +0.051] | **−0.001 [−0.019, +0.018]** |

P1 (permuted −0.0015), P2 (null −0.0017) and P4 (precision at least 40× chance in every
cohort) pass. The primary-style interval for MIX includes 0: the screen still finds real
pairs, but adds no prediction (validation chose 25 pairs in three cohorts and none in
two). The cause is the one A12 warned of: among 100,000 correlated SNPs with 300 causal
ones, stage 1 keeps only about 40 % of the causal SNPs, so about 80 % of the planted
pairs can never be found. Conclusion: the A12 result holds on the simulated panel only;
at N = 2,573 on real genotypes, a two-stage pair screen does not recover interaction
signal.

### A17 — A11 on 1000 Genomes: the AFR comparison is invalid, and the other four transfer fully

Screen gain over cov+PC on the same people, trained with their super-population (IN)
and without it (OUT); 3 seeds; common training size 1,609:

| Group | n | causal visible: IN | OUT | portability | causal hidden: IN | OUT | portability | ORACLE portability | permuted OUT |
|---|---|---|---|---|---|---|---|---|---|
| AFR | 680 | +0.112 | −0.139 | **invalid** | +0.020 | +0.033 | **invalid** | −6.61 | **−0.012** |
| AMR | 351 | +0.124 | +0.130 | 1.05 | +0.031 | +0.033 | 1.05 | 0.97 | −0.000 |
| EAS | 506 | +0.118 | +0.177 | 1.49 | +0.034 | +0.045 | 1.31 | 1.20 | −0.001 |
| EUR | 525 | +0.121 | +0.127 | 1.05 | +0.032 | +0.032 | 1.00 | 0.95 | −0.000 |
| SAS | 511 | +0.129 | +0.152 | 1.18 | +0.035 | +0.040 | 1.15 | 0.99 | −0.003 |

T2 passes for every group. T1 fails for AFR in both modes: with shuffled genotypes the
OUT model scores −0.012, and the true-causal ORACLE scores between −0.57 and −1.28
across seeds. A model with the true SNPs cannot do that much worse than the baseline
unless its features have blown up, so the AFR rows are a defect of the pipeline, not a
measurement of portability, and are reported as invalid. The likely cause is in
`ladder` (`gpu/controls.py`, the line `mu, sd = G[tr].mean(0), G[tr].std(0) + 1e-6`):
SNPs that do not vary in a training set without African genomes get a standard
deviation near 1e-6, so a single African carrier receives a z-score near 10^6. This is
a diagnosis from the code and the numbers, not yet confirmed by a rerun. A fix
(dropping SNPs that are invariant, or nearly so, in the training set) would change
`ladder`, and so must be pre-registered and run as a new analysis with all controls;
it is not done here.

For the four valid groups, against the expectations written in A11: with causal SNPs
visible, portability is high in every group (1.05 to 1.49), **as expected**. With them
hidden, it was expected to fall; it **did not** (1.00 to 1.31). So on this panel,
genetic signal reached through linkage transferred as well as direct signal between
AMR, EAS, EUR and SAS. The ratios above 1, largest for EAS, are not understood: with 3
seeds and about 500 people per group they may be noise, and nothing here supports
reading them as a gain from excluding a group. These results say nothing about real
faces, or about whether real effects differ between populations, since the planted
effects were identical in every group by construction.

### A18 — A11 rerun with a training-frequency filter, frozen 2026-11-29 before any run

Why: A17 found the AFR rows invalid (T1 failed in both modes), and diagnosed SNPs that do
not vary in a training set without African genomes, standardised by a near-zero training
SD. This addendum fixes the defect as a new analysis; A17's files stay as they are.

The fix, in `gpu/ancestry_transfer.py` only (not in `ladder`, so every other result is
unchanged bit for bit), behind `--min-train-maf`: for each run, compute each SNP's
minor-allele frequency on that run's training rows only, and keep the SNPs with MAF at
least **0.01**. The same rule applies to IN, OUT and the permuted control. A causal SNP
that fails the rule is dropped from ORACLE too, because a weight for a SNP that never
varies in training cannot be estimated. The number of SNPs and causal SNPs dropped is
stored per run. Nothing else changes: groups, seeds, splits, matched training size,
rows, modes, and the T1 and T2 rules and thresholds of A11.

Outputs: `gpu/ancestry_transfer_kg_maf01.json` and
`gpu/ancestry_transfer_kg_hidden_maf01.json` (GPU machine), and
`gpu/ancestry_transfer_sim_maf01.json` (here).

Expected, written now:
1. The diagnosis is confirmed if AFR passes T1 in both modes and AFR's OUT ORACLE gain
   is positive. If AFR still fails T1, the diagnosis was wrong or incomplete, and AFR
   stays invalid.
2. AFR, visible causal SNPs: portability below 0.9 and the lowest of the five groups,
   because causal SNPs that vary only in African genomes are now dropped from the OUT
   model, and the signal they carry cannot be learned without African training data.
3. AFR, hidden: also the lowest of the five.
4. AMR, EAS, EUR, SAS: portability within ±0.15 of A17 in both modes; the filter drops
   few SNPs when a smaller or less diverse group is held out.
5. Simulated panel: identical to A14 to printed precision, if no simulated SNP falls
   below MAF 0.01 in any training set (a regression check of the new code path).

Result of A18 on the simulated panel (`gpu/ancestry_transfer_sim_maf01.json`): the
condition of expectation 5 did not hold. The panel has a few rare SNPs, so each run
dropped 7 to 26 SNPs, up to 3 of them causal. The results are therefore not identical
to A14, but they are close: screen gains moved by at most 0.0003, ORACLE gains by at
most 0.004, portabilities by at most 0.02, and T1 and T2 pass for every group. The new
code path behaves as intended when it removes only a handful of SNPs. The 1000 Genomes
runs, which decide A18, are R3 in the runbook.

### A19 — results of A18 on 1000 Genomes: the defect is fixed, and the portability ratio is not a valid measure

`gpu/ancestry_transfer_kg_maf01.json`, `gpu/ancestry_transfer_kg_hidden_maf01.json`
(run 2026-11-29; logs in `gpu/logs_round2/`). T1 and T2 pass for every group in both
modes.

| Group | SNPs dropped, OUT | causal dropped, OUT (of 300) | visible: IN | OUT | portability | hidden: IN | OUT | portability | ORACLE IN | OUT |
|---|---|---|---|---|---|---|---|---|---|---|
| AFR | ~29,870 | 92–103 | +0.112 | +0.139 | 1.23 | +0.019 | +0.090 | 4.66 | +0.133 | +0.188 |
| AMR | ~1,670 | 4–6 | +0.124 | +0.129 | 1.05 | +0.031 | +0.033 | 1.05 | +0.140 | +0.143 |
| EAS | ~2,170 | 2–11 | +0.118 | +0.174 | 1.47 | +0.034 | +0.046 | 1.32 | +0.127 | +0.172 |
| EUR | ~2,860 | 5–11 | +0.120 | +0.126 | 1.05 | +0.032 | +0.032 | 0.99 | +0.131 | +0.131 |
| SAS | ~1,880 | 1–7 | +0.129 | +0.152 | 1.18 | +0.035 | +0.045 | 1.28 | +0.138 | +0.156 |

IN runs dropped 1,250 to 2,060 SNPs and 1 to 11 causal SNPs each.

Against the expectations written in A18:
1. **Met.** AFR passes T1 in both modes (permuted −0.0014) and its OUT ORACLE gain is
   positive. The diagnosis in A17 is confirmed: about 30,000 of the 100,000 SNPs, and
   about a third of the causal ones, do not vary in the 1000 Genomes training set once
   African genomes are left out.
2. **Contradicted.** AFR with causal SNPs visible was expected to have the lowest
   portability, below 0.9; it is 1.23, second highest.
3. **Contradicted.** AFR hidden was expected to be lowest; it is 4.66, by far the highest.
4. **Met.** AMR, EAS, EUR and SAS are within ±0.15 of A17 in both modes (the largest
   change is SAS hidden, 1.15 to 1.28).

What the contradiction shows. The AFR OUT ORACLE, which has lost about a third of its
causal SNPs, scores a larger gain than the IN ORACLE that has nearly all of them (+0.188
against +0.133), and gains above 1 grow with genetic distance from the training groups
(AFR and EAS highest, EUR and AMR near 1). A model with less information cannot truly
predict better, so the ratio is measuring something other than transfer. The likely
cause is the denominator of every gain: cov+PC is refitted in each run, and in OUT its
principal components never saw group g, so for a distant group the baseline captures
less of the ancestry-related part of face shape and leaves more for the SNP rows to
recover. A gain over a weaker baseline is larger without the genetic model being any
better. The AFR OUT results also vary widely between seeds (ORACLE +0.056 to +0.302),
which a stable measure would not.

This explanation is not yet confirmed: the drivers stored only gains, not the absolute
R² of each row, so the baseline's strength in IN and OUT cannot be compared from these
files. What can be concluded: the training-frequency filter fixes the defect, but
"gain over a run-specific baseline" is not a valid measure of ancestry transfer, so
A11's portability ratios (A17 and here) are not reported as transfer results, for any
group. A valid comparison holds the target and the people fixed and compares absolute
accuracy: R² of the same row on the same people, IN against OUT. That needs a new
pre-registered analysis and a rerun; it is not done here.

### A20 — ancestry transfer measured by absolute accuracy, frozen 2026-12-02 before any run

Why: A19 showed that a gain over a run-specific cov+PC baseline is not a valid measure of
transfer, because the baseline itself is weaker for a group left out of training. This
analysis holds the people and the target fixed and compares absolute accuracy.

Method: the A18 runs exactly (same groups, seeds, splits, matched training size, MAF
filter 0.01, both modes), with one addition: for each group, seed and condition, the
driver stores the absolute within-group test R² of cov+PC, `+SNP-screen` and ORACLE on
that group's people. Nothing else changes, so the stored gains must reproduce A19 to
printed precision, which is a regression check on the rerun. Outputs:
`gpu/ancestry_transfer_kg_abs.json`, `gpu/ancestry_transfer_kg_hidden_abs.json`, and
`gpu/ancestry_transfer_sim_abs.json` (here).

Primary measure: absolute portability = R²_OUT / R²_IN of `+SNP-screen`, per group, mean
over 3 seeds; reported with R²_OUT − R²_IN.

Expected, written now:
1. Regression: gains reproduce A19 to printed precision.
2. Baseline confound (the A19 explanation): for AFR and EAS, cov+PC absolute R² is
   lower OUT than IN. The explanation is **confirmed** if this holds for both and
   **contradicted** if cov+PC is not lower OUT for AFR.
3. For every group, `+SNP-screen` absolute R² OUT is not above IN by more than 0.01: a
   model that saw less of the group should not predict it better.
4. AFR has the lowest absolute portability of the five in both modes, because about a
   third of the causal SNPs cannot be learned without African training genomes.
5. T1 and T2 pass for every group, as in A19.

If 3 fails for a group, absolute accuracy itself rises when the group is left out, and
the conclusion is that this design cannot measure transfer on this panel; that would be
reported as such.

### A21 — results of A20: every expectation met; without its ancestry in training, a group's accuracy falls to about zero

`gpu/ancestry_transfer_kg_abs.json`, `gpu/ancestry_transfer_kg_hidden_abs.json` (run
2026-12-02; logs in `gpu/logs_round2/`). Absolute within-group test R² on each group's
own people, mean over 3 seeds, causal SNPs visible (hidden in brackets where it differs):

| Group | cov+PC IN | cov+PC OUT | `+SNP-screen` IN | `+SNP-screen` OUT | ORACLE IN | ORACLE OUT |
|---|---|---|---|---|---|---|
| AFR | 0.208 | **−1.150** | 0.320 (0.227) | −1.011 (−1.060) | 0.341 | −0.962 |
| AMR | 0.146 | −0.090 | 0.269 (0.177) | +0.039 (−0.057) | 0.286 | +0.052 |
| EAS | 0.226 | −0.190 | 0.344 (0.260) | −0.015 (−0.144) | 0.353 | −0.018 |
| EUR | 0.216 | −0.108 | 0.337 (0.248) | +0.018 (−0.076) | 0.347 | +0.023 |
| SAS | 0.219 | −0.092 | 0.348 (0.254) | +0.060 (−0.047) | 0.357 | +0.065 |

Against the expectations written in A20:
1. **Met.** The stored gains reproduce A19 exactly (largest difference 0.0).
2. **Met.** cov+PC is lower OUT than IN for AFR (−1.150 against 0.208) and EAS
   (−0.190 against 0.226), so the A19 explanation is confirmed: the baseline itself
   collapses for a group left out of training. It does so for every group, most for AFR.
3. **Met.** `+SNP-screen` absolute R² OUT is far below IN for every group, in both modes.
4. **Met.** AFR has the lowest absolute portability in both modes.
5. **Met.** T1 and T2 pass for every group.

What it means. An R² below zero means the predictions are worse than simply guessing the
group's own average face. Without its ancestry in training, every group's accuracy falls to
about zero (−0.015 to +0.060 for AMR, EAS, EUR and SAS), and AFR's far below it: the models get the group's average face
wrong, and the ancestry components fitted on other groups cannot correct it. The SNPs
still add to the OUT baseline (+0.13 to +0.17 with causal SNPs visible, +0.03 to +0.09
hidden), which is why gains looked healthy in A17 and A19, but nowhere near enough to
recover the accuracy reached when the group is in training. Ratios of these R² values are
not reported, because a ratio involving negative R² has no meaning.

The measure is the one A20 fixed: within-group R² counts an error in a group's average as
an error, as it would be for a person being predicted. This shows the pipeline's
behaviour on simulated faces with real genotypes, where the faces' ancestry-related shape
comes from the simulation; it is not a claim about how real face-prediction models
transfer. The practical lesson for FaceCon is a design rule rather than a finding about
faces: a model evaluated only on ancestries it was trained on says nothing about others,
and any real-data claim must state which ancestries were in training.

Correction (2026-12-02, after A21 was committed): A21 first said that without its ancestry
in training every group is predicted worse than its own average. That is true of the
cov+PC baseline (all OUT values negative) but not of `+SNP-screen`, which stays slightly
above zero for AMR (+0.039), EUR (+0.018) and SAS (+0.060). The heading and the sentence
above were corrected; no number changed. The same wording was corrected in the report's
conclusion, the deck and the demonstrator.
