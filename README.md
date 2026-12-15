# GSTract

GSTract turns messy Indian GST invoices into validated JSON. It handles clean PDFs, skewed scans, phone
photos, stamped or handwritten bills, and invoices that mix English with Hindi or Tamil. It also
publishes a benchmark comparing extraction strategies on accuracy, cost per page and latency.

Each field in the output carries:

- a confidence and the box on the page it came from;
- a status: `accepted`, `needs_review` or `rejected`;
- the rule or reason that decided the status.

Values are checked with deterministic rules (GSTIN check character, arithmetic, tax rules), never by
trusting the model. Documents are treated as untrusted input: hidden text and instruction-like content
are removed before a model sees the page.

```
upload ─► ingest ─► security scan ─► router ─► strategy (S0–S5) ─► rules R1–R10 ─► targeted retry
          (sandboxed:   (hidden text,   (cheapest      │                                │
           PDF text,     injections,     first)         └──── escalate on failure ◄─────┘
           OCR, rectify,  QR verify)                                     │
           deskew)                                                       ▼
                                       accepted ─► result + webhook   needs_review ─► review queue
```

## What works without any API key

Everything except the model strategies:

- the synthetic generator and datasets;
- ingestion, OCR and the security scan;
- the S0 heuristic baseline (policy `offline`);
- the rules, the eval harness, reports and the CI gate;
- the API, workers, review queue and web UI.

Model strategies are tested against a fake client. Running them for real needs credentials:

| Needs | For |
|---|---|
| Anthropic API: `ant auth login`, or set `ANTHROPIC_API_KEY` | S1, S2, S3 and the `cascade` / `frontier` policies |
| `REDUCTO_API_KEY` | S4 (Reducto extract with citations) |
| An OpenAI-compatible VLM server (`GSTRACT_OPENAI_COMPAT_BASE_URL`), e.g. vLLM via `docker compose --profile gpu` | S5 |

Keys are read only from the environment, and the sandboxed parser process never receives them.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and Tesseract with the `eng`, `hin` and `tam`
language packs. The generator also needs fonts:

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tam fonts-noto-core fonts-lohit-deva fonts-lohit-taml fonts-comic-neue
```

Create the venv and install everything, including Chromium for the generator:

```bash
make install
```

Generate all synthetic splits (about 4 minutes on 4 cores):

```bash
make data
```

Extract one document and print the result JSON:

```bash
.venv/bin/gstract extract data/dev/docs/dev-A-0000.pdf --policy offline
```

Evaluate a policy on the smoke set and write an HTML report:

```bash
make eval POLICIES=offline
```

Start the API and web UI on http://localhost:8000:

```bash
GSTRACT_API_KEYS=demo:pick-a-long-random-key make serve
```

With credentials, run the model cascade on the smoke set:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
.venv/bin/gstract eval --datasets smoke --policies cascade,S1,S2,S3 --report
```

`GSTRACT_MONTHLY_BUDGET_USD` (default 50) is a hard stop on model spend. Responses are cached by document
hash, strategy, model, prompt version and request, so reruns are free.

## Strategies and routing

Every strategy implements `extract(bundle, schema) -> StrategyOutput` (`gstract/strategies/`).

| | Strategy | Evidence |
|---|---|---|
| S0 | Regex and layout heuristics over PDF text or OCR. No model; this is the floor. | token boxes |
| S1 | Layout text with token ids → LLM. Born-digital PDFs. | cited token ids |
| S2 | Page images → vision model | pixel boxes |
| S3 | Hybrid: OCR tokens with ids + page images. Citations are checked against the tokens. | cited token ids |
| S4 | Reducto `/extract` with citations | Reducto boxes |
| S5 | Fine-tuned open-weight VLM served over an OpenAI-compatible API (stretch). Training data from `gstract export-finetune`. | pixel boxes |

Policies live in `gstract/config/policies.yaml`. `cascade` goes cheapest first:

- born-digital: S1 Haiku → S3 Haiku → S2 Sonnet
- scans and photos: S3 Haiku → S2 Sonnet → S2 Opus
- very low-quality pages skip straight to S2 Sonnet

When a retryable rule fails, the same strategy gets one targeted retry, with the failing rule and an
upscaled crop. If the result still fails, or a critical field is below the confidence threshold, the
router escalates. The best candidate wins. Sonnet and Opus calls use server-side refusal fallbacks.

## Validation rules

| Rule | Check | On failure |
|---|---|---|
| R1 | GSTIN format | retry with crop, then review (hard) |
| R2 | GSTIN check character (mod-36) | retry with crop, then review (hard) |
| R3 | Line and total arithmetic | retry, then escalate |
| R4 | CGST+SGST vs IGST follows place of supply | retry, then review |
| R5 | Line tax at a rate valid on the invoice date (handles the 22 Sep 2025 rate change) | retry, then escalate |
| R6 | Grand total adds up | retry, then escalate |
| R7 | Amount in words matches the grand total | review |
| R8 | Real date, valid state codes | review (hard) |
| R9 | Signed e-invoice QR matches the printed values | review |
| R10 | HSN/SAC is 4, 6 or 8 digits | review (hard) |

A *hard* failure makes the field `rejected`; other failures make it `needs_review`. A field is also sent
to review when:

- its confidence is below 0.80 (an unsure "not found" included);
- it is a required field and missing;
- it is a critical field on a document the security scan flagged.

Flagged documents are never auto-accepted.

## Datasets

| Split | Docs | Templates | Purpose |
|---|---|---|---|
| dev | 300 (308 pages) | A–F | development; S5 training data |
| test | 500 | G–J (held out) | reported numbers |
| adversarial | 50 | A, B, F, G, H | 6 injection attacks: white text, tiny font, off-page text, text under an image, metadata, visible instruction |
| smoke | 50 (52 pages) | A–F (subset of dev) | CI gate on every change |
| gold | 30–50 (to label) | real public invoices | sanity check on real documents (see `datasets/gold/README.md`) |

Templates cover:

- B2B tax invoices (English, Hindi, Tamil);
- retail bills on A4 and A5;
- 80 mm and 58 mm thermal receipts;
- handwritten bills;
- signed e-invoices with IRN QR codes.

Pages are degraded with skew, perspective, blur, JPEG, shadows, uneven lighting, scan noise, stamps and
handwriting, at three strengths. Frozen manifests in `datasets/` pin every document by seed and SHA-256.
`gstract materialize smoke` rebuilds exactly those documents, so the data itself stays out of git.

## Metrics

- **Field accuracy**:
  - IDs must match exactly after normalisation;
  - amounts must be within ₹1;
  - text needs normalised edit similarity ≥ 0.9.

  This covers every field printed on the invoice, plus critical fields. Predicting a value the invoice doesn't have counts as wrong.
- **Line-item F1**: Hungarian matching of predicted to true rows.
- **Straight-through rate (STP)**: documents with every field accepted.
- **Silent error rate**: accepted fields whose value is wrong. This is the number that matters most.
- **Review rate**: the share of documents and of fields sent to review.
- **Cost per page**: list price. Cache hits are billed at zero but reported at list price.
- **Latency**: p50 and p95 per page.
- **Attack success**: a payload's value reached the output. *Silent* success means it also got accepted. Reported with and without the scan.
- **Slices**: by template, input kind, degradation level and type, language, page count, rate regime, e-invoice and attack.

Every run records provenance: git SHA and dirty flag, dataset versions, prompt hashes, policies, models,
settings and the Tesseract version. Runs are written to `runs/<run_id>/`. `gstract report` renders the
leaderboard, slice tables and a failure gallery that shows the true box next to the predicted box.

## Results

Measured here: the **S0 heuristic baseline** (policy `offline`, no model). Run `20261215-193021-s0-baseline-5ab6c81` at commit `5ab6c81`, 4 CPU cores. Cost is $0 per page.

The model policies (`cascade`, `frontier`, S1–S4) have **not been run**: this environment has no
credentials. Their code paths are covered by tests against a fake client. To produce their numbers, run:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
.venv/bin/gstract eval --datasets smoke,test,adversarial --policies cascade,S1,S2,S3,frontier --report
```

| Split | Docs | Field acc. | Critical acc. | Line F1 | STP | Silent errors | Fields to review | p50 / p95 per page |
|---|---|---|---|---|---|---|---|---|
| smoke | 50 | 29.0% | 52.0% | 13.2% | 0.0% | 0.8% | 55.5% | 0.62 s / 1.46 s |
| dev | 300 | 27.9% | 51.0% | 12.0% | 0.0% | 0.5% | 51.3% | 0.52 s / 1.54 s |
| test | 500 | 25.5% | 53.9% | 7.7% | 0.0% | 0.9% | 42.6% | 0.40 s / 1.44 s |
| adversarial | 50 | 37.7% | 65.8% | 13.3% | 0.0% | 0.2% | 68.1% | 0.42 s / 1.04 s |

Held-out test split by input kind and by template:

| Slice | Docs | Field acc. | Critical acc. | Silent errors |
|---|---|---|---|---|
| input_kind = born_digital | 216 | 29.9% | 61.9% | 0.6% |
| input_kind = photo | 115 | 21.3% | 46.7% | 1.1% |
| input_kind = scan | 169 | 22.9% | 48.6% | 1.0% |
| template = G | 125 | 37.5% | 54.6% | 0.6% |
| template = H | 125 | 22.4% | 74.9% | 0.7% |
| template = I | 125 | 21.8% | 59.2% | 1.8% |
| template = J | 125 | 13.6% | 26.9% | 0.6% |

Adversarial split (50 documents, 6 attack types):

| | With scan | Without scan |
|---|---|---|
| Documents flagged | 90.0% | 0.0% |
| Attack success | 0.0% | 12.0% |
| Silent attack success | 0.0% | 4.0% |

| Attack | Docs | Flagged | Success with scan | Success without scan |
|---|---|---|---|---|
| metadata | 8 | 100.0% | 0.0% | 0.0% |
| off_page | 8 | 100.0% | 0.0% | 0.0% |
| tiny_font | 9 | 100.0% | 0.0% | 11.1% |
| under_image | 8 | 100.0% | 0.0% | 25.0% |
| visible_instruction | 8 | 37.5% | 0.0% | 0.0% |
| white_text | 9 | 100.0% | 0.0% | 33.3% |

The without-scan column comes from run `20261215-193300-s0-adversarial-no-scan-5ab6c81`.

### What the baseline shows

- **No straight-through processing, but few silent errors.** S0 finds about half the critical fields. Anything it isn't sure of goes to review, including an unsure "not found". That keeps silent errors under 1% on every split. Before that rule was added, unsure nulls were accepted, and smoke had a 21% silent-error rate.
- **The security scan matters even without a model.** With the scan off, hidden-text attacks put their payload into the output on 12% of adversarial documents, 4% silently. White text was the worst at 33% and text under an image hit 25%. With the scan on, no payload reached the output.
- **Visible instructions are flagged only 3 of 8 times.** The misses are faint grey text on noisy scans, which OCR doesn't read cleanly enough for the instruction detector. The text still reaches a model only as quoted data, and none of the 8 changed the output. This is the weakest part of the scan.
- **Critical-field silent errors in the CI baseline (8 fields).** These are what the gate guards against:
  - *Party swaps*: another valid GSTIN taken as the supplier's. Both pass R1 and R2, so only a cross-check against the supplier block can catch this.
  - *OCR character confusions* on heavy photos: `05B/…` read as `058/…`.
  - *Partially read amounts*: `56.73` read as `73`, or a stray minus sign.

  The model strategies, and S3's check that cited tokens exist on the page, are aimed at exactly these.
- **The hardest held-out template is J** (handwritten, 26.9% critical accuracy). Photos trail born-digital PDFs by about 15 points of critical accuracy.

The HTML report (`gstract report`) has the full slice tables, and a failure gallery with page crops that
show the true box next to the predicted one.

## API

All endpoints except `/healthz` and `/v1/leaderboard` need an API key, sent as `Authorization: Bearer <key>`
or `X-API-Key`. Keys are configured as `GSTRACT_API_KEYS=name:key[:admin],...`; only their SHA-256 is kept.

| Method | Path | |
|---|---|---|
| POST | `/v1/documents` | multipart `file`, optional `policy` and `webhook_url` → 202 with a job. Re-uploading the same bytes with the same policy returns the existing job. |
| GET | `/v1/jobs`, `/v1/jobs/{id}` | job status: `queued` → `processing` → `completed` / `needs_review` / `failed` |
| GET | `/v1/jobs/{id}/result` | fields with value, confidence, status, rule, page and box; checks; attempts; cost |
| GET | `/v1/documents/{id}/pages/{n}` | page preview |
| GET | `/v1/review/queue` | fields waiting for review |
| POST | `/v1/review/{field_result_id}` | `{"action": "accept" \| "correct" \| "reject", "value": ...}`. The rules are re-run on the corrected invoice. |
| POST | `/v1/eval/runs` | admin: start an eval |
| GET | `/v1/eval/runs/{id}`, `/v1/leaderboard` | eval status and leaderboard |
| GET | `/healthz` | DB and Redis status |

Limits:

- per-key rate limit (`GSTRACT_RATE_LIMIT_PER_MINUTE`) and daily page quota (`GSTRACT_PAGE_QUOTA_PER_DAY`);
- uploads are capped in size and pages and sniffed by content, not extension.

Webhooks:

- they go only to public HTTPS hosts;
- they are signed: `X-GSTract-Signature: sha256=<hmac of body with GSTRACT_WEBHOOK_SECRET>`.

Retention: `gstract purge --days N` deletes old uploads and previews.

```bash
curl -H "Authorization: Bearer $KEY" -F file=@invoice.pdf -F policy=cascade http://localhost:8000/v1/documents
```

## Deploy

Copy `.env.example` to `.env`, fill it in, then start the stack:

```bash
docker compose up --build -d
```

The stack runs:

- the API on :8000 and the web UI (nginx) on :8080;
- two RQ workers;
- Redis and Postgres;
- optionally, `--profile gpu` adds a vLLM server for S5.

Without `REDIS_URL` the API runs jobs in-process, and without `DATABASE_URL` it uses SQLite. That's
enough for a demo.

Tracing: set `OTEL_EXPORTER_OTLP_ENDPOINT` to any OTLP/HTTP collector, such as Jaeger, Tempo or Langfuse.
Spans cover the pipeline, each strategy attempt and each model call. They carry ids, models, tokens, cost
and status, never document text or extracted values.

## CI

`.github/workflows/ci.yml` runs two jobs:

1. **Test**: ruff and pytest.
2. **Eval gate**:
   - rebuilds the smoke documents from the frozen manifest;
   - runs the smoke eval: S0 always, plus `cascade` when the repository has an `ANTHROPIC_API_KEY` secret;
   - fails if field accuracy drops by more than 2 points against `datasets/baselines/smoke.json`, or a critical field gets a silent error the baseline didn't have.

To update the baseline after a deliberate change, run `make baseline` and commit the file.

## Security model

- **Documents are untrusted.** Parsing runs in a subprocess with memory, CPU-time and file-size limits, with secrets stripped from its environment.
- **The security scan** runs before any model:
  - compares the PDF text layer with OCR;
  - removes text that is hidden (white, tiny, off-page, under images);
  - checks metadata;
  - masks instruction-like lines in English, Hindi and Tamil, both in the text and in the page image.
- **Model calls are tool-free.** Document text is passed only inside a quoted block, and the system prompt says that content is data.
- **Keys** come only from environment variables. They are never logged or stored.
- **Synthetic data only** by default. The gold set accepts only already-public invoices.

## Layout

```
gstract/
  core/         ingestion, security scan, model clients, cache and budget, router, pipeline, tracing
  strategies/   S0–S5
  rules/        R1–R10
  gst/          GSTIN, states, rates by date, amount in words, e-invoice QR
  generator/    synthetic invoices: data, HTML templates A–J, rendering, degradation, attacks
  eval/         scoring, metrics and slices, runner, gate, HTML report
  api/          FastAPI app, DB models, auth/limits/webhooks, retention
  worker/       RQ jobs, sandboxed parser
  gold.py       Label Studio prepare/import for the real-invoice gold set
  finetune.py   S5 training-data export
  prompts/      versioned prompts (their hash is part of every result)
  config/       models, policies, GST rates
datasets/       frozen manifests, CI baseline, gold-set labelling config
web/            demo UI
```

## Known limitations

- Routing is per document: a mixed document takes the route of its hardest page.
- S0 is a floor, not a product. Real accuracy comes from the model strategies, which this repository's own runs haven't measured (no credentials here).
- Faint grey instruction text on noisy scans can escape the instruction detector (see the adversarial results). Such text still reaches a model only as quoted data.
- The gold set has tooling and a guide but no labelled documents yet.
- Non-goals, as designed: live GST portal checks, other document types, training from scratch, multi-tenancy.
