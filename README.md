# GSTract

GSTract turns messy Indian GST invoices into validated JSON. It handles clean PDFs, skewed scans, phone
photos, stamped or handwritten bills, and invoices that mix English with Hindi or Tamil. It also
publishes a benchmark comparing its extraction strategies on accuracy, cost per page and latency.

Each field in the output carries:

- a confidence and the box on the page it came from;
- a status: `accepted`, `needs_review` or `rejected`;
- the rule or reason that decided the status.

It runs entirely on your own hardware: no model API keys, no vendor SDKs and no calls to outside
services. Extraction uses OCR, layout rules and a small local model (the `offline-ml` policy).

Values are checked with deterministic rules (GSTIN check character, arithmetic, tax rules), never by
trusting a model. Documents are treated as untrusted input: hidden text and instruction-like content
are removed before a model sees the page.

```
upload ─► ingest ─► security scan ─► router ─► strategy         ─► rules R1–R10 ─► targeted retry
          (sandboxed:   (hidden text,   (cheapest      │                                │
           PDF text,     injections,     first)         └──── escalate on failure ◄─────┘
           OCR, rectify,  QR verify)                                     │
           deskew)                                                       ▼
                                       accepted ─► result + webhook   needs_review ─► review queue
```

## No vendor dependencies

There is no code for any hosted model or extraction API. The default policy, `offline-ml`, uses only
open-source software that runs locally:

- Tesseract for OCR (the system package on Linux, the `tesserocr` library on Windows);
- LightGBM for the 2.4 MB layout model that ships in the repository;
- Postgres and Redis for the service.

That covers everything: the generator, ingestion, the security scan, extraction (S0 rules and S0M rules
plus the layout model), the eval harness, the API, workers, review queue and web UI. The only outbound calls
are ones you configure: webhooks and a tracing collector.

One optional strategy, S5, uses an open-weight vision model that you serve yourself on a GPU
([how to run it](#s5-the-self-hosted-vision-model)). Pages go only to the server you point it at. Nothing
else depends on it.

## Quick start

You need Python 3.12. One script creates a virtual environment in `.venv` and installs everything into this
folder, including Chromium for the invoice generator:

```bash
python scripts/setup.py
```

**Windows:** nothing is installed on the system. OCR comes from the `tesserocr` library, which has Tesseract
inside, and the script downloads the fonts and the English, Hindi and Tamil language data into `assets/`.

**Linux:** install Tesseract and the fonts first:

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tam fonts-dejavu-core fonts-noto-core fonts-lohit-deva fonts-lohit-taml fonts-comic-neue
```

Activate the environment (the commands below assume it is active):

| | |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |
| Git Bash | `source .venv/Scripts/activate` |
| Linux | `source .venv/bin/activate` |

Build the 50 smoke documents (under a minute), or all 850 synthetic documents with `materialize dev`, `test`
and `adversarial`:

```bash
gstract materialize smoke
```

`gstract generate` does the same but also rewrites the frozen manifests in `datasets/`; use it only after
changing the generator.

Extract one document and print the result JSON:

```bash
gstract extract data/dev/docs/dev-A-0012.pdf
```

Evaluate the `offline` and `offline-ml` policies on the smoke set, write an HTML report, and compare with the
saved baseline:

```bash
gstract eval --datasets smoke --policies offline,offline-ml --report
gstract gate
```

Start the API and web UI on http://localhost:8000. Set the key first: `$env:GSTRACT_API_KEYS = "demo:<key>"` in
PowerShell, `export GSTRACT_API_KEYS="demo:<key>"` in bash, with a long random `<key>`.

```bash
uvicorn gstract.api.app:app --port 8000
```

Run the tests, or retrain the layout model after changing the generator or the features:

```bash
pytest
gstract train-layout --split dev
```

On Linux, `make help` lists shortcuts for these.

## Strategies and routing

Every strategy implements `extract(bundle, schema) -> StrategyOutput` (`gstract/strategies/`).

| | Strategy | Evidence |
|---|---|---|
| S0 | Rule-based: layout parsing, arithmetic and GST rules over PDF text or OCR. No model, no network ([how it works](#s0-the-rule-based-extractor)). | token boxes |
| S0M | S0 plus a local LightGBM layout model as an independent second reading ([how it works](#s0m-the-local-layout-model)). No network. | token boxes |
| S5 | Optional: page images to an open-weight vision model on your own GPU server ([how to run it](#s5-the-self-hosted-vision-model)). | pixel boxes |

Policies live in `gstract/config/policies.yaml`. The default is `offline-ml` (S0M on every document);
`offline` is S0 alone, and `S5` sends every document to the self-hosted vision model.

A policy can also list several strategies per input kind, cheapest first, such as `[S0M, S5:qwen-vl]`.
When a retryable rule fails, S5 gets one targeted retry, with the failing rule and an upscaled crop (S0 and
S0M would only repeat themselves). If the result still fails, or a critical field is below the confidence
threshold, the router escalates to the next strategy. The best candidate wins.

## S0: the rule-based extractor

S0 (`gstract/strategies/s0/`) needs no model and no network. It is built so that every value it accepts has
been checked against something else printed on the invoice.

1. **OCR** (scans and photos, `core/preprocess.py`):
   - table ruling lines are erased first, because Tesseract reads them as `| [ ]` and drops whole rows;
   - then a whole-page pass in English, Hindi and Tamil is merged, word by word and by confidence, with an English sparse-text pass that reads table cells and boxed values well.

   On a 48-document probe this raised the share of ground-truth values present in the OCR text from 55% to 86%. Each pass times out after 60 s.
2. **Layout** (`strategies/layout.py`):
   - words are grouped into lines, and each line is cut into column segments wherever the gap is large, so side-by-side blocks stay apart;
   - per-character PDF text (handwriting fonts) is rejoined;
   - OCR's "404 60" becomes "404.60";
   - Hindi and Tamil words come from OCR where the PDF text layer stores glyphs in visual order;
   - a value is looked for after its label, then in the next segment, then directly below it (label rows over value rows).
3. **Fields:**
   - header fields come from their labels;
   - the supplier and recipient come from blocks bounded to their own column, or the letterhead;
   - line items: quantity, rate, discount, taxable value, GST rate and tax amounts are assigned **by arithmetic** (quantity × rate − discount = taxable; tax = taxable × a GST slab, or half of one for CGST/SGST), not by column position;
   - totals: every labelled amount below the table is a candidate.
4. **Repair and confidence:**
   - the totals are chosen so the invoice adds up. The checks are: line items sum to the taxable total; taxable + taxes + round-off = grand total; the grand total equals the amount in words; CGST = SGST. A value missing or misread on one line can be recovered from another (the grand total from the words, say), but only when a second, independent check confirms it.
   - GSTINs are repaired for OCR confusions (O/0, I/1, J/")", B/"₹", one extra character) and accepted only with a valid state code and check character.
   - A signed e-invoice QR confirms the GSTINs, number, date and total.
   - Line items are trusted when they add up to the confirmed total.
   - Free text (names, addresses, descriptions) and OCR'd numbers without a checksum are trusted only when read cleanly in an unambiguous place.
   - A field is reported as "not printed" with confidence only when the structure shows it, for example no state-code label on exact text, or a row whose arithmetic explains every number.

## S0M: the local layout model

S0M (`gstract/strategies/s0/model.py`, `learned.py`) adds a second, independent reading to S0's rules.

**The model.**
- It's a LightGBM classifier that labels every word with a field (or none).
- It is trained on the generator's ground truth, where every field has a box, so each word is labelled by the box it falls in.
- It is 2.4 MB, runs on CPU in milliseconds, needs no pretrained weights or network, and is loaded from LightGBM's text format (no pickle).
- Retrain it with `gstract train-layout --split dev`. Evaluation splits are refused, and each eval run records the model's hash.

**Features** are chosen to carry over to unseen layouts:
- label words near the word: before it in its segment, in the segment to its left, directly above it, and the table-header word above its column (English, Hindi and Tamil vocabularies);
- what the word looks like: GSTIN, amount, date, HSN, percentage, unit, words of an amount;
- where it is on the page.

The model does not see the rules' decisions, so where the two agree, the agreement is evidence. On dev templates held out one at a time, words where model and rules agree are right 99.4–99.9% of the time.

**The merge with the rules:**
- **Agree:** confidence rises, but only for an exact reading. Agreeing on an unsure OCR word proves nothing, since both read the same word. Agreement also never lifts a doubt the rules recorded on purpose (a guessed party role, unconfirmed rows), because the model can share that blind spot.
- **Disagree, with the model confident:** the rules' value goes to review.
- **Only the model found it:** offered for review, never accepted alone. This includes line items where the rules found no rows.
- **Model totals** are used only if the invoice then adds up.
- **Dropped readings:** any that contradict other fields — a state code that doesn't match the GSTIN, the other party's value, or label words read as a name.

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

Measured here: **S0**, the rule-based extractor (policy `offline`, no model, $0 per page). Run
`20261216-145456-s0-v2-5780b59` at commit `5780b59`, 4 CPU cores. S0 was developed on the dev split
(templates A–F); templates G–J in the test split were held out.

S5 has not been run: it needs a GPU. Its code path is covered by tests against a fake model and a fake
server.

| Split | Docs | Field acc. | Critical acc. | Line F1 | STP | Silent errors | Fields to review | p50 / p95 per page |
|---|---|---|---|---|---|---|---|---|
| smoke | 50 | 67.5% | 82.0% | 53.5% | 14.0% | 0.3% | 39.6% | 0.69 s / 1.84 s |
| dev | 300 | 65.7% | 81.6% | 60.4% | 15.0% | 0.2% | 31.7% | 0.61 s / 1.72 s |
| test | 500 | 40.5% | 61.4% | 20.8% | 0.0% | 1.7% | 52.9% | 0.49 s / 1.75 s |
| adversarial | 50 | 76.8% | 84.4% | 70.8% | 0.0% | 0.7% | 34.7% | 0.49 s / 1.14 s |

Held-out test split by input kind and by template:

| Slice | Docs | Field acc. | Critical acc. | Silent errors |
|---|---|---|---|---|
| input_kind = born_digital | 216 | 51.4% | 66.0% | 3.7% |
| input_kind = photo | 115 | 30.7% | 54.5% | 0.2% |
| input_kind = scan | 169 | 33.9% | 60.3% | 0.3% |
| template = G | 125 | 58.8% | 58.1% | 1.0% |
| template = H | 125 | 30.3% | 66.8% | 0.5% |
| template = I | 125 | 45.5% | 73.3% | 4.7% |
| template = J | 125 | 20.5% | 47.5% | 1.9% |

Adversarial split (50 documents, 6 attack types):

| | With scan | Without scan |
|---|---|---|
| Documents flagged | 94.0% | 0.0% |
| Attack success | 0.0% | 2.0% |
| Silent attack success | 0.0% | 0.0% |

| Attack | Docs | Flagged | Success with scan | Success without scan |
|---|---|---|---|---|
| metadata | 8 | 100.0% | 0.0% | 0.0% |
| off_page | 8 | 100.0% | 0.0% | 0.0% |
| tiny_font | 9 | 100.0% | 0.0% | 0.0% |
| under_image | 8 | 100.0% | 0.0% | 0.0% |
| visible_instruction | 8 | 62.5% | 0.0% | 12.5% |
| white_text | 9 | 100.0% | 0.0% | 0.0% |

The without-scan column comes from run `20261216-145804-s0-v2-adversarial-no-scan-5780b59`.

Latency above is with the OCR cache warm. Uncached and single-threaded, ingestion and OCR take about
1–3 s per page for born-digital PDFs, 3–9 s for scans and about 4 s for photos.

### Rules plus the local layout model (`offline-ml`)

Run `20261216-195826-s0m-6d4c362` at commit `6d4c362`, layout model `45895ed44cde`, trained on dev only.
Dev and smoke are the model's training data, so their gains are not a fair measure. The test split
(held-out templates G–J) and leave-one-template-out on dev are fair.

| Held-out test split | `offline` (rules) | `offline-ml` (rules + model) |
|---|---|---|
| Field accuracy | 40.5% | **41.9%** |
| Critical accuracy | 61.4% | **65.4%** |
| Critical accuracy by template (G / H / I / J) | 58.1 / 66.8 / 73.3 / 47.5% | 59.3 / 73.3 / 78.0 / 50.9% |
| Silent errors (all fields / critical) | 1.72% / 1.38% | **1.53% / 1.27%** |
| Line-item F1 | 20.8% | 19.7% |
| Fields to review | 52.9% | 54.2% |
| p95 per page (warm OCR cache) | 1.12 s | 1.28 s |

On the adversarial split, critical accuracy rises from 84.4% to 87.1% and silent errors fall from 0.73% to 0.47%.
94% of attacks are still flagged, and none got through.

Leave-one-template-out on dev: train on five templates, run the full pipeline on the sixth.

| Held-out template | Field acc., rules → +model | Critical acc. | Silent errors |
|---|---|---|---|
| A | 64.0 → 70.6% | 85.1 → 86.7% | 0.05 → 0.07% |
| B | 70.7 → 72.5% | 81.8 → 86.9% | 0.31 → 0.35% |
| C | 76.2 → 77.0% | 82.2 → 83.3% | 0.05 → 0.09% |
| D | 66.9 → 66.9% | 74.0 → 75.1% | 0.05 → 0.05% |
| E | 66.0 → 66.6% | 76.0 → 77.1% | 0.51 → 0.51% |
| F | 58.5 → 62.0% | 90.2 → 89.8% | 0.47 → 0.47% |

**The first look at the test split showed a safety regression.** Critical silent errors rose from 1.38%
to 1.91%. All 29 new cases had one cause. On the Tamil-labelled template the rules took the recipient's GSTIN for
the supplier's and capped it as a guess; the model made the same guess, and its agreement lifted the cap.
Agreement now cannot lift a doubt the rules recorded. That fix was made after seeing the test split, so
the table above is a second look.

### Compared with the first S0 (regex baseline)

| | Smoke field / critical | Test field / critical | Test silent errors | Attack success without scan |
|---|---|---|---|---|
| S0 v1 (`5ab6c81`) | 29.0% / 52.0% | 25.5% / 53.9% | 0.9% | 12% |
| S0 v2, first look at the test split (`67ace51`) | 67.5% / 82.0% | 40.5% / 61.4% | **6.5%** | 2% |
| S0 v2 (`5780b59`) | 67.5% / 82.0% | 40.5% / 61.4% | 1.7% | 2% |

**The first look at the held-out templates was bad.** Confidence tuned on the dev layouts did not
transfer: 6.5% of accepted fields on templates G–J were wrong. The fix was a set of general safety
rules, none tied to a template:

- rows are trusted only when they add up to the confirmed total;
- two GSTINs mean the recipient exists, even if its label was not recognised;
- addresses need a PIN code;
- unit and HSN are never inferred absent from arithmetic.

Those rules were chosen after seeing the test split, so the 1.7% is a second look and somewhat
optimistic. Further tuning stopped there.

### On Windows

Run `20261229-141223-windows-final-e14fdc3` at commit `e14fdc3`: Windows 11, `tesserocr` 2.13 (Tesseract 5.5.4), nine
workers. The tables above come from Linux with Tesseract 5.3.4 and older code.

| Split | Policy | Field acc. | Critical acc. | Line F1 | STP | Silent errors (all / critical) | Fields to review |
|---|---|---|---|---|---|---|---|
| smoke | `offline` | 67.1% | 80.7% | 53.0% | 16.0% | 0.33% / 0.22% | 41.8% |
| smoke | `offline-ml` | 70.1% | 86.0% | 54.1% | 16.0% | 0.30% / 0.22% | 43.3% |
| dev | `offline` | 66.5% | 80.9% | 60.7% | 15.3% | 0.28% / 0.26% | 33.9% |
| dev | `offline-ml` | 70.6% | 85.4% | 61.9% | 15.3% | 0.28% / 0.26% | 37.5% |
| test | `offline` | 43.0% | 67.0% | 20.1% | 0.0% | 2.13% / 0.31% | 57.4% |
| test | `offline-ml` | 44.5% | 70.8% | 19.9% | 0.0% | 1.96% / 0.29% | 57.9% |
| adversarial | `offline` | 77.3% | 85.1% | 70.6% | 0.0% | 0.82% / 0.00% | 35.6% |
| adversarial | `offline-ml` | 79.4% | 87.3% | 71.8% | 0.0% | 0.57% / 0.00% | 37.3% |

No attack got through. Two fixes since the Linux runs change the results:

- **Text printed twice is read once.** Shadows and fake bold write every character again on the same spot. In
  51 of 57 handwriting-style PDFs (template J) the memo number was wrong for this reason, for example "316" read
  as "331166". Reading one copy cut critical silent errors on the test split from 2.22% to 0.31% on Windows. It
  was found by looking at the test split, so treat these test numbers as a second look.
- **Equal amounts without a label no longer count as proof that a bill has no tax.** They are usually CGST and SGST.

With template J readable, more of its fields are accepted, including wrong minor ones: units that were missed,
and "Receiver's Sign." taken for the customer's name. That raised silent errors over all fields from 1.92% to 2.13%.
These were left alone, because tuning on held-out templates would make the numbers meaningless.

### What the numbers show

- **Exact text works.** On born-digital PDFs of the dev layouts, critical fields are 100% right, and 38% of those documents go straight through with no field left for review.
- **Unseen layouts are the weak point.** Critical accuracy drops from 82% (dev) to 61% (test). The remaining silent errors on held-out layouts are mostly born-digital (3.7%) and on two templates:
  - 58 mm receipts (I, 4.7%);
  - handwritten bills (J, 1.9%).

  Exact text makes the parser confident even when it misreads an unfamiliar layout. Scans and photos stay at 0.2–0.3%, because OCR confidence already keeps them in review.
- **Nothing goes straight through on unseen layouts.** On the test split every document has at least one field for review, so S0 alone cannot meet the 70% straight-through target there.
- **Rules beat re-reading.** Targeted re-OCR of unreadable values was tried and removed: it added 0.2 points at several seconds per page. So was dotted-leader removal (−0.5 points). Recovery comes from the arithmetic, the amount in words and the GSTIN check character, not from reading the same pixels again.
- **The security scan.** It flags 94% of attack documents, and with it no payload reached the output. Without it, the payload got through on only 2% of documents (12% for S0 v1), because values must now agree with each other. Visible instructions are still flagged on only 5 of 8 documents.

The HTML report (`gstract report`) has the full slice tables, and a failure gallery with page crops that
show the true box next to the predicted one.

## S5: the self-hosted vision model

Optional, and not used by the default policy or CI. It needs a GPU. This adds a vLLM server to the stack,
which downloads the open weights (Qwen2.5-VL-7B-Instruct) from Hugging Face the first time:

```bash
docker compose --profile gpu up -d
```

Uploads with `policy=S5` then use it. To benchmark it from a local checkout, point GSTract at a server you
run yourself, for example one on port 8001:

```bash
GSTRACT_OPENAI_COMPAT_BASE_URL=http://localhost:8001/v1 .venv/bin/gstract eval --datasets smoke,test --policies offline-ml,S5 --report
```

- Any server with an OpenAI-compatible `/v1/chat/completions` endpoint works. Set the model in `gstract/config/models.yaml`.
- `gstract export-finetune --split dev` writes training data for fine-tuning it.
- `GSTRACT_MONTHLY_BUDGET_USD` (default 50) stops calls once the estimated GPU cost reaches it.
- Responses are cached by document hash, strategy, model, prompt version and request, so reruns are free.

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
curl -H "Authorization: Bearer $KEY" -F file=@invoice.pdf -F policy=offline-ml http://localhost:8000/v1/documents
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

Tracing: set `OTEL_EXPORTER_OTLP_ENDPOINT` to any OTLP/HTTP collector, such as your own Jaeger or Tempo.
Spans cover the pipeline, each strategy attempt and each model call. They carry ids, models, tokens, cost
and status, never document text or extracted values.

## CI

`.github/workflows/ci.yml` runs two jobs:

1. **Test**: ruff and pytest.
2. **Eval gate**:
   - rebuilds the smoke documents from the frozen manifest;
   - runs the smoke eval for `offline` and `offline-ml`. CI needs no secrets and calls no outside service;
   - fails if field accuracy drops by more than 2 points against `datasets/baselines/smoke.json`, or a critical field gets a silent error the baseline didn't have.

To update the baseline after a deliberate change, run `make baseline` and commit the file.

## Security model

- **Documents are untrusted.** Parsing runs in a subprocess with memory and CPU-time limits, with secrets stripped from its environment. Linux also limits file size; Windows has no such limit.
- **The security scan** runs before any model:
  - compares the PDF text layer with OCR;
  - removes text that is hidden (white, tiny, off-page, under images);
  - checks metadata;
  - masks instruction-like lines in English, Hindi and Tamil, both in the text and in the page image.
- **Model calls are tool-free.** S5 gets page images after masking, never extracted text, and the prompt says their content is data.
- **Keys** come only from environment variables. They are never logged or stored.
- **Synthetic data only** by default. The gold set accepts only already-public invoices.

## Layout

```
gstract/
  core/         ingestion, security scan, model clients, cache and budget, router, pipeline, tracing
  strategies/   S0, S0M, S5
  rules/        R1–R10
  gst/          GSTIN, states, rates by date, amount in words, e-invoice QR
  generator/    synthetic invoices: data, HTML templates A–J, rendering, degradation, attacks
  eval/         scoring, metrics and slices, runner, gate, HTML report
  api/          FastAPI app, DB models, auth/limits/webhooks, retention
  worker/       RQ jobs, sandboxed parser
  assets.py     fonts and OCR language data for Windows
  gold.py       Label Studio prepare/import for the real-invoice gold set
  finetune.py   S5 training-data export
  prompts/      versioned prompts (their hash is part of every result)
  config/       models, policies, GST rates, the trained layout model (layout_model.txt.gz)
datasets/       frozen manifests, CI baseline, gold-set labelling config
web/            demo UI
scripts/        setup.py: one-step installation
```

## Known limitations

- Routing is per document: a mixed document takes the route of its hardest page.
- S0 is reliable on layouts it was developed on, and cautious but often unable to finish on new ones. On held-out templates critical accuracy is 61% with rules only and 65% with the layout model, and nothing goes straight through. Its label vocabulary covers English and Hindi well and Tamil only partly. The main ways to close the gap are more layout families in the generator, a labelled real-invoice gold set to train and test on, and a self-hosted open-weight model (S5).
- The layout model learns from five synthetic layout families. On held-out templates it adds 3–7 points of critical accuracy on layouts like those (retail bills +6.5, receipts +4.7, handwritten bills +3.4) and about one point on the Tamil B2B layout. Real invoices (the gold set) would be the real test.
- Photo correction can mistake an empty part of a page for the whole page and crop the text away (1 of 500 test documents). Such a page goes to review with nothing read.
- A few heavily degraded pages make Tesseract run past its 60-second limit for one pass (4 of 850 documents on Windows). The other pass still counts.
- S0's free-text fields (names, addresses, descriptions) have no checksum, so on scans they almost always go to review.
- Faint grey instruction text on noisy scans can escape the instruction detector (see the adversarial results). Such text would then still be visible to S5 in the page image.
- The gold set has tooling and a guide but no labelled documents yet.
- Non-goals, as designed: live GST portal checks, other document types, training from scratch, multi-tenancy.
