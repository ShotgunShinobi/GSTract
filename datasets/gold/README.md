# Gold set: real invoices, labelled by hand

The synthetic splits measure progress quickly; the gold set checks that the numbers hold on real
documents. Target size: 30–50 invoices, with a spread of born-digital PDFs, scans and phone photos, and
some Hindi or Tamil.

This folder holds the labelling config and, once you have labelled documents, the frozen manifest.
The documents themselves stay out of git (`data/gold/`). The manifest records each document's
`source_url`, `license` and SHA-256, so others can fetch the same bytes and check them.

## What may go in

Only invoices that are **already public** and that you may use for research:

- sample and specimen invoices published by tax authorities, e-invoice portals and GSTN training material;
- sample invoices in open datasets whose license allows research use (check the license file; note it);
- vendor or template-gallery samples that are published as examples.

Never add:

- customer, client or employer documents, even with names blacked out;
- anything showing a private individual's name, address, phone number or PAN;
- photos of receipts taken from social media or forums, unless the post grants a license.

If a public sample shows a private individual's details, leave it out rather than redacting it:
redaction changes the document the benchmark is meant to measure.

## Workflow

1. Put the files (PDF, PNG or JPG) in a folder with a `sources.csv`:

   ```
   file,source_url,license
   sample-einvoice-1.pdf,https://example.gov.in/specimen.pdf,Government open data
   ```

2. Copy the documents into `data/gold/`, render page images and write Label Studio tasks:

   ```bash
   gstract gold prepare path/to/folder
   ```

3. Start Label Studio in its own virtualenv. It serves the page images from `data/`:

   ```bash
   LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data" label-studio start
   ```

   Then:
   - Create a project, open **Settings → Labeling Interface → Code**, and paste `datasets/gold/label_studio.xml`.
   - Under **Settings → Cloud Storage**, add a *Local files* source storage for `$PWD/data/gold/pages`. Label Studio needs this to allow access; don't sync it.
   - Import `data/gold/label_studio_tasks.json`.

4. Label every document (guide below), then **Export → JSON**.

5. Convert the export into ground truth and the frozen manifest:

   ```bash
   gstract gold import path/to/export.json
   ```

   Documents with labelling errors are not imported. The command prints the reason: a line box without a row number, a value it cannot read, or two different values for one field. It also runs rules R1–R10 on your labels. A failed rule is usually a labelling slip; if the invoice really has that error, say so in the notes.

6. Evaluate:

   ```bash
   gstract eval --datasets gold --policies offline,cascade --report
   ```

## Labelling guide

- Draw one box per field around the printed value. Type the value **exactly as printed** in the *value* box. The importer normalises it:
  - dates become ISO dates;
  - `₹ 1,23,456.00` becomes a number;
  - `27-Maharashtra` becomes state code `27`;
  - `Yes`/`No` become booleans.
- A field with no box is ground-truth *null*. Box every field that is printed. A missing box makes a correct extraction look like a hallucination.
- Don't box values that aren't printed. For example, if the place of supply is not stated, leave it null even when the GSTINs imply it.
- Line items:
  - Use the `line.*` labels and set **row** (1 for the first row).
  - Box every printed column of every row.
  - Use one row per printed row, even if a description wraps onto two lines (draw one box around both lines).
- Names and addresses may be drawn as several boxes. They are joined in reading order.
- `totals.*` are the invoice-level totals as printed. Don't compute missing ones.
- `invoice_type`: box the title (`Tax Invoice`, `Bill of Supply`, `Credit Note`).
- `reverse_charge`: box the printed Yes/No. If it isn't printed, leave it null.
- Set the three document choices:
  - **languages**: every script printed, not just the main one.
  - **condition**: born-digital PDF, scan, or phone photo.
  - **quality**: `clean` if nothing hampers reading.
- Use **notes** for anything a reviewer should know, such as arithmetic errors printed on the invoice or parts that can't be read.

A second person should review each labelled document before export. Mark the reviewed annotation as *ground truth* in Label Studio, and the importer will prefer it.
