# VIFLAP

**Calibrated multi-evidence case linkage for telephony-enabled fraud.**

VIFLAP evaluates how much the available evidence shifts the odds that two
reported incidents were conducted by the same actor, and reports that as a
calibrated likelihood ratio. It does not assert identity, and it has no
vocabulary for doing so.

This repository contains the reference implementation accompanying
[the doctoral research proposal](VIFLAP-Doctoral-Proposal.md). The proposal is
the primary document; this software exists to demonstrate that its framework is
computable and its methodology reproducible.

---

## The one thing to understand first

A likelihood ratio is **not** the probability that two incidents share an actor.
Converting one to the other requires prior odds, and those depend on the size and
composition of the population searched.

For a search against 100,000 enrolled incidents under a uniform prior:

```
likelihood ratio  = 1,000
prior odds        = 1 / 99,999          ≈ 1.0 × 10⁻⁵
posterior odds    = 1,000 × 1.0 × 10⁻⁵  ≈ 0.01
posterior         = 0.01 / 1.01         ≈ 0.99 %
```

**A thousand-to-one result from a national-scale search is about ninety-nine
percent likely to be wrong.** That calculation is the reason this system fuses
several weak evidence streams rather than comparing voices, and it is why every
result it produces carries its prior.

Fuse acoustic (1,000), behavioural (100) and transactional (50) evidence and the
posterior moves to roughly 98% — but only if the dependence between those streams
is modelled, because they share a cause and multiplying them counts it several
times.

---

## What is actually implemented

Every model below can be trained, and is implemented in full. Trained is not the
same as measured: only the acoustic models have been trained and evaluated on real
speech. The other streams have been exercised on simulated incidents alone, and
no figure from those is a result. Where a comparison has to assume a number
nobody has measured, such as the correlation between two streams, the result says
so.

**Acoustic** — diagonal GMM-UBM by expectation-maximisation; i-vector total
variability with EM training and minimum-divergence re-estimation; length
normalisation, LDA and within-class covariance normalisation; two-covariance
PLDA with EM training and the exact closed-form log-likelihood ratio. The
i-vector posterior covariance is retained, giving a principled measure of how far
a short recording's representation was determined by the data rather than by the
prior.

**Signal processing** — framing and windowing, mel and linear filterbanks,
MFCC/LFCC with deltas, energy-and-flatness voice activity detection, linear
prediction with formant estimation by root-finding and prominence-based
selection, YIN pitch tracking, jitter/shimmer/HNR by pitch-synchronous
cross-correlation with Boersma's window correction, nasal segment detection with
antiformant estimation.

**Channel** — real AMR-NB via ffmpeg where available; otherwise an
analysis-by-synthesis CELP model (LPC, line-spectral-frequency quantisation,
adaptive codebook, algebraic fixed codebook) rather than a filter plus noise.
Spectrally shaped noise with SNR measured in the telephony passband. Packet loss
with pitch-period concealment.

**Spoofing countermeasure** — LFCC front-end with a two-class GMM, calibrated by
cross-validation, with an explicit out-of-domain indicator and first-class
cross-attack evaluation.

**Non-acoustic streams** — Dirichlet-multinomial and normal-inverse-gamma
marginal likelihood ratios. Rarity is handled by the model: sharing a cash-out
agent that handles 0.02% of volume counts for far more than sharing one that
handles 90%, without anyone choosing a weight.

**Calibration** — pool-adjacent-violators, linear logistic minimising `C_llr`
with an analytic gradient, kernel density ratio; `C_llr`, `C_llr_min`,
calibration loss, EER by exact interpolation; empirical bounds (ELUB) applied to
every stream's value, to the fused value and to both ends of its interval.

**Fusion** — naive summation (the prohibited baseline), linear logistic with
per-missingness-pattern models, a Gaussian latent model with exact marginalisation
over absent streams, and a Gaussian copula. Overstatement against naive summation
is measured on every comparison.

**Graph** — probabilistic and deterministic edges kept apart; path evidence as a
bound or a distribution, never a bare number; community detection with stability
assessed by resampling every edge from its own interval.

**What a running copy can do today:**

| | Demonstration | With trained models (`scripts.serve_trained`) |
|---|---|---|
| Sign in, search, compare, read and check the audit trail | works | works |
| Voice evidence | declined, with the reason | works, on public recordings |
| Wording, call timing, payments and handset evidence | declined, with the reason | declined: these recordings carry none, and no model is trained |
| Fusing several kinds of evidence | not shown | not shown: only one is available |
| Synthetic-speech check | not run, so voice evidence is withheld | works, weakly: see below |
| Enrolling an incident through the API or interface | not built | not built: a script does it |
| Keeping incidents after a restart | not built | not built: they are held in memory |

**The synthetic-speech check is weak, and neural voice cloning is untested.** Its
mean equal error rate is 29% on kinds of synthesis left out of its training. Every
one of those was a signal-processing vocoder. That figure is not the error rate at
the thresholds the check uses: how many synthetic recordings it lets through there
has not been measured.

It also withholds much genuine speech. In one run on 24 December 2026 it admitted 6
of 24 genuine recordings, all from speakers it was not trained on, and could not
decide about the remaining recordings. The results document reports 71 of 80. Those
80 came from 18 speakers who were never checked against the detector's training list.
Nobody has shown yet whether that explains the difference.

---

## What has been measured

**No hypothesis in the proposal has been tested yet.** What exists is a proxy for
one of them.

**H1** asks whether speech from *AMR-NB-coded telephone calls*, in the *target
language population*, still tells speakers apart well enough to be worth using.
Its rule was fixed before any data existed: supported if the *upper* bound of
`C_llr_min` is at most 0.30, falsified if the *lower* bound exceeds 0.50,
inconclusive otherwise.

The experiment used neither of those things. It used public recordings of people
reading aloud in English, passed through a software model of a telephone channel.
On that proxy the threshold is met. H1 itself remains open.

Both systems below were trained on 562 LibriSpeech speakers and evaluated on 187
others, at 12.2 kbit/s:

| Condition | Length | i-vector `C_llr_min` | Meets 0.30? | ECAPA `C_llr_min` | Meets 0.30? |
|---|---:|---|:---:|---|:---:|
| clean | 30 s | 0.135 [0.114, 0.164] | yes | 0.030 [0.022, 0.043] | yes |
| clean | 15 s | 0.208 [0.184, 0.248] | yes | 0.049 [0.037, 0.071] | yes |
| clean | 5 s | 0.424 [0.400, 0.464] | undecided | 0.160 [0.142, 0.186] | yes |
| babble 20 dB | 30 s | 0.157 [0.134, 0.188] | yes | 0.037 [0.029, 0.052] | yes |
| babble 20 dB | 15 s | 0.220 [0.195, 0.254] | yes | 0.066 [0.052, 0.086] | yes |
| babble 20 dB | 5 s | 0.402 [0.377, 0.446] | undecided | 0.181 [0.163, 0.210] | yes |

ECAPA is a borrowed extractor, trained elsewhere on other speech. The bit rate is
a label: the channel model sets a quantiser step and a pulse count from it, and
keeps to no bit budget. These are the milder conditions. The full 30-condition sweep, at lower bit rates and in worse
noise, was last run with an earlier model trained on 306 speakers: none met the
threshold, 6 were falsified (all at 5 s) and 24 were undecided.

The results document writes "supported" in its tables. Read it as "met the
threshold on this proxy".

Four things that cost an experiment each:

**Capacity was never the constraint; the corpus was.** Doubling the model on the
same 125 speakers made all six tested cells significantly worse. Retraining the
*same* configuration on 306 speakers improved five of six, four of them surviving
Holm-Bonferroni. The between-speaker scatter of *S* speakers has rank *S* − 1, so
the training speaker count caps the discriminative subspace whatever the model
size — and the published system this is benchmarked against trained its extractor
on roughly 6,000 speakers.

**The countermeasure is structurally blind to one of its four attacks.** LFCCs
are computed from the magnitude spectrum, and phase randomisation preserves
magnitude spectra almost exactly. Twenty-five times the training speakers moved
that family from 50.00% to 52.60% EER, which is to say not at all. It needs a
phase-sensitive feature, not more data.

**A safeguard was being reported as a result.** Matched calibration looked cheap
at 0.054 bits — measured after the ELUB clip, which replaces the reported
likelihood ratio with a bound for 60.6% of trials. Before the clip it costs 0.26
bits, the same order as the discrimination floor. That conclusion is withdrawn in
place rather than deleted.

**The largest effect was checked for a confound and survived it.** The cepstral
normalisation window is fixed at 300 frames, which is 11% of a 30 s recording and
67% of a 5 s one — so the duration sweep varied the front-end alongside the
duration. Retrained with the window held duration-invariant, 94% of the 30 s → 5 s
gap remains and the contrast does not exclude zero.

The full write-up is in
[`docs/H1-acoustic-results.md`](docs/H1-acoustic-results.md), including a section
on everything these numbers do **not** establish and, where a conclusion has been
withdrawn, the wrong version with the reason it was wrong.

---

## Architecture

Five layers, dependencies pointing inward only. The rule is enforced by parsing
the import graph in `tests/architecture/`, not documented in this file.

```
viflap/
├── domain/          concepts and invariants — standard library only
├── analysis/        the science — numpy/scipy, no I/O
│   ├── dsp/         signal processing front-end
│   ├── channel/     controlled narrowband degradation
│   ├── speaker/     GMM-UBM → i-vector → LDA/WCCN → PLDA
│   ├── spoof/       countermeasure and validity gate
│   ├── patterns/    conjugate models for non-acoustic evidence
│   ├── behaviour/   idiolect and script structure
│   ├── calibration/ where a score becomes evidence
│   ├── fusion/      combination with dependence modelling
│   └── graph/       probabilistic linkage graph
├── evaluation/      speaker-disjoint splits, H1–H7 protocols, ablation
├── application/     use cases against ports
├── infrastructure/  adapters: audit chain, repositories, comparators
└── interfaces/      HTTP API and command line
```

### Three properties enforced by types rather than by discipline

**Absence is not neutrality.** A stream that produced nothing is a distinct type
carrying its reason. Substituting a likelihood ratio of one would assert that the
stream was computed and found the evidence equally probable under both
propositions — a fabricated observation.

**A likelihood ratio cannot exist without its prior.** The result type cannot be
constructed without a posterior, and a posterior cannot be constructed without an
explicit prior carrying its justification and the identity of whoever supplied
it. There is no default prior anywhere in the system.

**Uncalibrated numbers cannot be reported.** Every score passes through a fitted
calibrator at one architectural seam. A comparator built without one produces
absence, not numbers.

---

## Governance

These are capabilities the software lacks, not rules it is expected to follow.

- **No live path.** Nothing accepts a stream, a socket or a partial buffer.
- **No unbound operation.** Every operation takes a `CaseReference`, and the
  service refuses one it has no filed complaint for. Without a link to a real case
  register, "filed" means that an incident was enrolled under it. A search must start
  from an incident filed under the case it names, and a comparison must include one.
  The candidates can come from any case, because linking separate complaints is what a
  search is for. **Nothing ties an investigator to a case:** whoever may search can
  name any case they know, and the trail records which.
  [`docs/before-real-use.md`](docs/before-real-use.md) gives the reasons.
- **Separation of duties.** Enrolment, query, export, audit and administration are
  distinct authorities; incompatible combinations cannot be assigned, because the
  `Principal` object refuses to exist. Each incompatible pair carries the specific
  risk it addresses.
- **Verified identity.** The service accepts only a signed token, and records a
  name it could not verify as a claim. It does not sign people in: a deployment has
  to supply the service that does (see
  [`docs/before-real-use.md`](docs/before-real-use.md)). The demonstration lets anyone
  sign in as one of two invented people, which protects nothing.
- **Tamper-evident audit.** Hash-chained, append-only, fsync'd before
  acknowledgement, O(1) append. Refusals of every kind are recorded, and so is each
  reading of the trail. The prior is recorded with every query. The position of the
  last entry is kept in a second file, so entries cut from the end are noticed.
  Once damage is found, work on evidence stops. An auditor can still read what is
  left, and lines that cannot be read are shown as that. Anyone who can reach the
  service can add refusals to the log, so put a rate limit in front of it. A search
  refused early keeps the incident and case it named, as claims. If its body cannot
  be read as JSON, only the refusal itself is kept.
- **What the audit check cannot show.** The chain's starting value is public, so
  whoever can write the log can rebuild all of it. What stops that is keeping the
  second file (`VIFLAP_AUDIT_HEAD`) where they cannot write. The Compose file does
  *not* do that: it uses two volumes, but one service writes both. If both files are
  deleted together, what is left looks like a new log. Someone who can write only the
  log can still add entries at its end while the service is stopped. On starting, the
  service records that the log had gone past its second file, and from then on the
  audit page and `verify-audit` point to that note. `/health` does not. A crash can cause the same, and the log
  cannot tell which it was. Starting up checks only the end
  of the log, so an altered entry further back goes unnoticed until someone opens the
  interface, calls `/health` or runs `verify-audit`. Schedule one of those.
- **Enforced retention.** Deletion is logged *before* it happens. Audit entries
  outlive the data they describe.
- **No vocabulary for identity.** Text crossing the boundary passes through a
  policy that rejects the language of identification, and a build-time check fails
  if that vocabulary appears in any emittable string or identifier. A field named
  `match_score` fails the build.

---

## Running it

Python 3.11+. The core needs only numpy and scipy — every model is implemented
against them, and no deep learning framework is required.

```bash
pip install -e ".[api,dev]"
```

Run the tests:

```bash
python -m pytest
```

575 tests: unit, property-based (hypothesis), integration, API contract, and
architecture. The architecture tests fail the build on a layering violation or on
identity vocabulary reaching emittable text.

Train the acoustic stack on real speech and run the H1 degradation sweep:

```bash
pip install -e ".[api,experiments,dev]"
# Stream a bounded subset of each partition; neither archive is kept.
python -m scripts.fetch_corpus
python -m scripts.fetch_corpus \
    --url https://www.openslr.org/resources/12/train-clean-360.tar.gz \
    --destination data/corpus/librispeech-360

python -m scripts.train_acoustic \
    --corpus data/corpus/librispeech --corpus data/corpus/librispeech-360 \
    --output models/acoustic_pooled.npz

python -m scripts.evaluate_h1 \
    --corpus data/corpus/librispeech --corpus data/corpus/librispeech-360 \
    --model models/acoustic_pooled.npz
```

**Pass every corpus root the model was trained on.** `--corpus` defaults to a
single partition, and a pooled model evaluated against one of them gets a split
that is internally disjoint, passes every check, and scores the model on speakers
it memorised. That has produced a spuriously good number here more than once.
Models now record their own training speakers so the check can be made against
what was actually trained on rather than against the split that happens to be in
hand.

Two paired comparisons answer questions the sweep cannot, by scoring two models
on identical trials so that the between-speaker variation cancels:

```bash
python -m scripts.compare_capacity --baseline models/acoustic.npz --variant models/acoustic_large.npz
python -m scripts.compare_cmvn --baseline models/acoustic_pooled.npz --variant models/acoustic_pooled_cmvn_utt.npz
```

Results are in [`docs/H1-acoustic-results.md`](docs/H1-acoustic-results.md).

Verify an audit chain without going through the service that wrote it:

```bash
viflap verify-audit ./data/audit/demonstration.jsonl
```

A pass means that the entries are consistent, not that they are original: see
"What the audit check cannot show" above. The command says whether the end was
checked too. Pass `--head` if the record of the last
entry is kept somewhere else.

Evaluate a score file and get speaker-level intervals:

```bash
viflap evaluate scores.jsonl --resamples 1000
```

### See it working

You need Python 3.11+ and Node 20+. From the project folder, start the service:

```bash
uvicorn --factory viflap.interfaces.bootstrap:build_demonstration_app
```

In a second terminal, start the interface:

```bash
npm --prefix frontend ci
npm --prefix frontend run dev
```

Then, in a browser:

1. Open <http://127.0.0.1:3000> and sign in as the investigator.
2. Choose **Fill in an example**, then **Search**. Five invented incidents are
   considered. None can be compared, and the page says why for each kind of
   evidence. Three of the six belong to a second complaint, `DEMO-2026-0002`: the
   search reaches them, but cannot start from one under the first complaint.
3. Sign out, sign in as the auditor, and find that search in the audit trail.
   **Check the trail** recomputes it from the first entry.

If port 8000 is taken, give `uvicorn` another with `--port`, and set
`VIFLAP_API_TARGET` to the new address before starting the interface.

Or run both in containers and open the same address:

```bash
docker compose up --build
```

`python -m scripts.smoke_search` does the same walk without a browser.

The demonstration has **untrained** calibrators, so it declines every comparison
and shows no numbers. That is deliberate: one that produced plausible numbers
would look just like a real deployment and mean nothing.

### See it with real voice comparisons

This needs four things that are not in the repository, and that the commands above do
not make: `models/acoustic_pinned.npz`, `models/countermeasure_union.npz`,
`data/reports/countermeasure_union.json` and `data/corpus/librispeech-360-full`.
[`docs/HANDOFF.md`](docs/HANDOFF.md) describes each. It loads 933
calibration recordings at once, which takes about 4 GB of free memory, and it can
take a long time to start:

```bash
python -m scripts.serve_trained
```

The incidents are invented and each is a public recording. The script refuses a
model that does not list its training speakers, or that was trained on any
speaker it is about to serve. It also leaves out speakers the synthetic-speech
detector was trained on, and runs that detector on every recording it enrols.

An earlier version of this script defaulted to `models/acoustic.npz`, whose file
does not say who it was trained on. Rebuilding its original 209-speaker split
showed that, of its 125 training speakers, 22 are now in the development group and
24 in the evaluation group. So its numbers may have been too favourable.

The investigator interface is in [`frontend/`](frontend/README.md).

---

## What this software is not

It is not a finding about telephony fraud. The acoustic stack has been trained
and evaluated on real speech, with the speakers kept apart throughout, and that is
a genuine result about *this system under simulated narrowband degradation*. It is
not a result about the target population. The speech is read English recorded on
good microphones; the target is Bantu-language conversational telephony from
callers attempting deception.

**The channel is a model, and it differs from the real coder.** Every figure comes
through a parametric CELP model. It has since been compared with real AMR-NB on 48
recordings: at 12.2 kbit/s the model distorts the spectrum about twice as much
(6.79 dB against 3.22 dB), and it distorts it in a different way. So these results
cannot be read as results for the real coder, not even as a worst case. Results
from the two must never be pooled. Comparisons between two systems through the
same channel are the sturdier part.

Nothing about the other four evidence streams has been measured. H1 to H7
all remain untested as the proposal states them.

The corpus position for the target population is worse than the hour counts
suggest: roughly 390 hours of Zambian audio are available to the unsupervised
stages, which need no labels, against **twelve speakers** with recoverable
identity and more than one session — the quantity that actually determines
discrimination. BIG-C's `speaker_id` is a conversation-local participant index
rather than a person, and 37 of its 74 values carry both genders.

It is not a deployment. Production infrastructure, federation, real-time
operation and high availability are out of scope and stated as such in §12 of the
proposal.

It does not identify anyone. It reports how much the evidence shifts the odds,
with the prior that conditions it, the streams that produced it, what assuming
independence would have overstated, and the bounds of what the validation data
can support.
