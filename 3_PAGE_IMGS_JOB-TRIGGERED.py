# Databricks notebook source
# MAGIC %md
# MAGIC ### Document Processing Pipeline (DPP): PAGE IMAGES
# MAGIC
# MAGIC <br>
# MAGIC
# MAGIC ```
# MAGIC CREATED: 2026-03-05
# MAGIC AUTHORS: GENAI TEAM
# MAGIC ```
# MAGIC
# MAGIC **Inputs**:
# MAGIC - Reads unprocessed documents from `t_doc_metadata` (LEFT JOIN against `t_doc_page_imgs`).
# MAGIC - Loads original PDF bytes from ADLS using `BLOB_URL` stored in `t_doc_metadata`.
# MAGIC
# MAGIC **Processing steps include**:
# MAGIC 1. Render each PDF page to a JPEG image at 150 DPI using `pymupdf`.
# MAGIC 2. Write page image bytes to ADLS at `{source_path}/{stem}/page_imgs/{stem}_page_{n:04d}.jpg`.
# MAGIC 3. Record the ADLS path, doc GUID, and page number in `t_doc_page_imgs`.
# MAGIC
# MAGIC **Output**: Writes to `t_doc_page_imgs` in Azure Datalake.
# MAGIC
# MAGIC **Trigger**: Downstream task of `CHUNKING_JOB-TRIGGERED` in the Databricks multi-task Job
# MAGIC (runs in parallel with `DOC_IMGS_JOB-TRIGGERED`).

# COMMAND ----------

%pip install pymupdf azure-identity

# COMMAND ----------

# MAGIC %md
# MAGIC #### Imports

# COMMAND ----------

import os
import uuid
import logging
import tempfile
import traceback
from datetime import datetime

import fitz  # pymupdf
from pyspark.sql.functions import col

# COMMAND ----------

# MAGIC %md
# MAGIC #### Configs

# COMMAND ----------

# ── Job trigger routing ──────────────────────────────────────────────────────
dbutils.widgets.text("file_arrival_location", "system_safety")
file_arrival_location = dbutils.widgets.get("file_arrival_location")

if "labor_relations" in file_arrival_location:
    SOURCE_PATH   = "abfss://dataai@stgbnsfbiinternaldev.dfs.core.windows.net/labor_relations/"
    ADLS_SCHEMA   = "ops_lab_rel_prep"
    DELTA_SUBPATH = "labor_relations"
else:
    SOURCE_PATH   = "abfss://dataai@stgbnsfbiinternaldev.dfs.core.windows.net/system_safety/"
    ADLS_SCHEMA   = "ops_saf_prep"
    DELTA_SUBPATH = "safety"

CATALOG    = "dev"
DELTA_BASE = ("abfss://bnsf@stgbnsfbientdatalakedev.dfs.core.windows.net"
              "/datalake/operations/delta_prep/" + DELTA_SUBPATH)

print("Schema   : " + CATALOG + "." + ADLS_SCHEMA)
print("Source   : " + SOURCE_PATH)

PIPELINE_CONFIGS = [
    {
        "source_path": SOURCE_PATH,
        "delta_table": CATALOG + "." + ADLS_SCHEMA + ".t_doc_metadata",
    }
]

METADATA_TABLE   = CATALOG + "." + ADLS_SCHEMA + ".t_doc_metadata"
PAGE_IMGS_TABLE  = CATALOG + "." + ADLS_SCHEMA + ".t_doc_page_imgs"

PAGE_IMG_DPI     = 150   # render resolution
PAGE_IMG_QUALITY = 85    # JPEG quality (0-100)

# COMMAND ----------

# MAGIC %md
# MAGIC #### ADLS utils

# COMMAND ----------

def read_bytes_from_adls(abfss_path: str) -> bytes:
    """Copy a binary file from ADLS to a local temp file and return its bytes."""
    suffix = os.path.splitext(abfss_path)[1] or '.bin'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
    try:
        dbutils.fs.cp(abfss_path, f"file://{tmp_path}")
        with open(tmp_path, 'rb') as f:
            return f.read()
    finally:
        os.unlink(tmp_path)


def write_bytes_to_adls(abfss_path: str, data: bytes) -> None:
    """Stage bytes to a local temp file, then copy to ADLS via dbutils.fs.cp()."""
    suffix = os.path.splitext(abfss_path)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        dbutils.fs.cp(f"file://{tmp_path}", abfss_path)
    finally:
        os.unlink(tmp_path)

# COMMAND ----------

# MAGIC %md
# MAGIC #### PDF page renderer

# COMMAND ----------

def render_pdf_pages(pdf_bytes: bytes, dpi: int = PAGE_IMG_DPI, quality: int = PAGE_IMG_QUALITY) -> list[bytes]:
    """
    Render each page of a PDF to a JPEG image.

    Args:
        pdf_bytes: Raw PDF file bytes.
        dpi:       Render resolution (dots per inch). 150 DPI balances quality and file size.
        quality:   JPEG quality (0-100).

    Returns:
        List of JPEG image bytes, one entry per page (1-indexed order).
    """
    mat = fitz.Matrix(dpi / 72, dpi / 72)  # scale from 72 pt/inch to target DPI
    page_images = []

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=mat)
            page_images.append(pix.tobytes("jpeg", jpg_quality=quality))

    return page_images

# COMMAND ----------

# MAGIC %md
# MAGIC #### Job batch runner
# MAGIC
# MAGIC > **DDL**: Table DDL has been moved to `0_DDL_SETUP.py` (Task 0 in the Job DAG).

# COMMAND ----------

ERRORS_TABLE = CATALOG + "." + ADLS_SCHEMA + ".t_doc_proc_errors"
NOTEBOOK_NM  = "3_PAGE_IMGS_JOB-TRIGGERED"


def _write_records(records, table_name):
    """Checkpoint: write one document's records to Delta immediately."""
    if not records:
        return
    df = spark.createDataFrame(records)
    df = df.withColumn("AZURE_LOAD_DTTM", df["AZURE_LOAD_DTTM"].cast("timestamp_ntz"))
    df.write.format("delta").mode("append").saveAsTable(table_name)


def _log_error(file_nm, blob_url, exc, file_guid=None):
    """Log a per-document processing error to the persistent error table."""
    record = [{
        "ERROR_GUID":      str(uuid.uuid4()),
        "NOTEBOOK_NM":     NOTEBOOK_NM,
        "FILE_GUID":       file_guid,
        "FILE_NM":         file_nm,
        "BLOB_URL":        blob_url,
        "ERROR_MSG":       str(exc),
        "ERROR_TRACEBACK": traceback.format_exc(),
        "CRET_DT":         str(datetime.now().date()),
        "AZURE_LOAD_DTTM": str(datetime.now()),
    }]
    (spark.createDataFrame(record)
         .withColumn("AZURE_LOAD_DTTM", col("AZURE_LOAD_DTTM").cast("timestamp_ntz"))
         .withColumn("CRET_DT", col("CRET_DT").cast("date"))
         .write.format("delta").mode("append").saveAsTable(ERRORS_TABLE))


for config in PIPELINE_CONFIGS:
    source_path = config["source_path"].rstrip("/")

    # Find documents in doc_metadata that have no page images yet
    unprocessed = spark.sql("""
        SELECT m.FILE_GUID, m.FILE_NM, m.FILE_EXT, m.BLOB_URL, m.PAGE_CNT
        FROM {metadata_table} m
        LEFT JOIN {page_imgs_table} p ON m.FILE_GUID = p.FILE_GUID
        WHERE p.FILE_GUID IS NULL
          AND m.BLOB_URL LIKE '{source_path}%'
    """.format(
        metadata_table=METADATA_TABLE,
        page_imgs_table=PAGE_IMGS_TABLE,
        source_path=source_path
    )).collect()

    total = len(unprocessed)
    print(f'\n{"="*60}')
    print(f'[JOB START] {total} document(s) to screenshot from:')
    print(f'            {source_path}')
    print(f'{"="*60}')

    if not unprocessed:
        print('[JOB] No unprocessed documents — done.')
        continue

    succeeded, failed = 0, []

    for i, row in enumerate(unprocessed, 1):
        file_guid = row["FILE_GUID"]
        file_nm   = row["FILE_NM"]
        blob_url  = row["BLOB_URL"]
        print(f'\n--- Document {i}/{total}: {file_nm} ---')

        try:
            pdf_bytes   = read_bytes_from_adls(blob_url)
            page_images = render_pdf_pages(pdf_bytes)
            print(f'  Pages rendered: {len(page_images)}')

            now = datetime.now()
            doc_page_records = []
            for page_num, img_bytes in enumerate(page_images, 1):
                img_path = f"{source_path}/{file_nm}/page_imgs/{file_nm}_page_{page_num:04d}.jpg"
                write_bytes_to_adls(img_path, img_bytes)
                doc_page_records.append({
                    "PAGE_IMG_GUID":   str(uuid.uuid4()),
                    "FILE_GUID":       file_guid,
                    "DOC_PAGE_NUM":    page_num,
                    "BLOB_URL":        img_path,
                    "CRET_DT":         now.date(),
                    "AZURE_LOAD_DTTM": now,
                })

            print(f'  Images written: {len(page_images)} → {source_path}/{file_nm}/page_imgs/')

            _write_records(doc_page_records, PAGE_IMGS_TABLE)
            succeeded += 1
            print(f'  ✓ [{succeeded}] {file_nm} — {len(doc_page_records)} page(s) written')

        except Exception as e:
            # CRITICAL: do NOT raise — log the error and continue to the next document
            failed.append(file_nm)
            print(f'[ERROR] {file_nm}: {e}')
            logging.error(f'### Failed to process page images for {file_nm}: {e}')
            _log_error(file_nm, blob_url, e, file_guid=file_guid)

    print(f'\n{"="*60}')
    print(f'[DONE] {succeeded}/{total} succeeded, {len(failed)} errored.')
    if failed:
        print('Errored documents (logged to t_doc_proc_errors):')
        for f in failed:
            print(f'  - {f}')
    print(f'{"="*60}\n')

# COMMAND ----------

# MAGIC %md
# MAGIC #### Inspect results

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     FILE_GUID,
# MAGIC     DOC_PAGE_NUM,
# MAGIC     BLOB_URL,
# MAGIC     CRET_DT
# MAGIC FROM dev.ops_saf_prep.t_doc_page_imgs
# MAGIC ORDER BY FILE_GUID, DOC_PAGE_NUM
