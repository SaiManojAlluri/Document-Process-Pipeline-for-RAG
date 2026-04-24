# Databricks notebook source
# MAGIC %md
# MAGIC ### Document Processing Pipeline (DPP): DOCUMENT IMAGES
# MAGIC
# MAGIC <br>
# MAGIC
# MAGIC ```
# MAGIC CREATED: 2026-03-05
# MAGIC AUTHORS: GENAI TEAM
# MAGIC ```
# MAGIC
# MAGIC **Inputs**:
# MAGIC - Reads unprocessed documents from `t_doc_metadata` (LEFT JOIN against `t_doc_imgs`).
# MAGIC - Loads OCR JSON from ADLS at `{source_path}/{stem}/ocr_results/{stem}_SEMANTIC.json`.
# MAGIC - Loads original PDF bytes from ADLS using `BLOB_URL` stored in `t_doc_metadata`.
# MAGIC
# MAGIC **Processing steps include**:
# MAGIC 1. Extract embedded figure bounding regions from the Doc Intel OCR JSON (`figures[]` array).
# MAGIC 2. Render the relevant PDF page(s) with `pymupdf` and crop to each figure's bounding polygon.
# MAGIC 3. Write the cropped figure JPEG to ADLS at `{source_path}/{stem}/doc_imgs/`.
# MAGIC 4. Send the cropped image to `gpt-4o` (vision) for a detailed text description.
# MAGIC 5. Vectorize the description using `text-embedding-3-large`.
# MAGIC 6. Write results to `t_doc_imgs`.
# MAGIC
# MAGIC **Output**: Writes to `t_doc_imgs` in Azure Datalake.
# MAGIC
# MAGIC **Trigger**: Downstream task of `CHUNKING_JOB-TRIGGERED` in the Databricks multi-task Job
# MAGIC (runs in parallel with `PAGE_IMGS_JOB-TRIGGERED`).

# COMMAND ----------

# MAGIC %pip install pymupdf azure-identity nest-asyncio openai typing-extensions

# COMMAND ----------

# MAGIC %md
# MAGIC #### Imports

# COMMAND ----------

import os
import re
import json
import uuid
import base64
import logging
import tempfile
import traceback
from datetime import datetime

import asyncio
import fitz  # pymupdf
import nest_asyncio
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure_openai_service import AzureOpenAIService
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

AOAI_RESOURCE    = "aoai-instance-2"
AOAI_API_VERSION = "2025-01-01-preview"
VISION_MODEL     = "gpt-4o"             # multi-modal vision model for figure description
EMBED_MODEL      = "text-embedding-3-large"
AOAI_SCOPE       = "https://cognitiveservices.azure.com/.default"

METADATA_TABLE   = CATALOG + "." + ADLS_SCHEMA + ".t_doc_metadata"
DOC_IMGS_TABLE   = CATALOG + "." + ADLS_SCHEMA + ".t_doc_imgs"

PAGE_IMG_DPI     = 150   # render resolution for page before cropping
PAGE_IMG_QUALITY = 85    # JPEG quality
FIG_PADDING_PT   = 8     # padding around figure crop rect, in points (1 pt = 1/72 inch)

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


def read_text_from_adls(abfss_path: str) -> str:
    """Copy a text file from ADLS to a local temp file and return its contents."""
    with tempfile.NamedTemporaryFile(delete=False, suffix='.tmp') as tmp:
        tmp_path = tmp.name
    try:
        dbutils.fs.cp(abfss_path, f"file://{tmp_path}")
        with open(tmp_path, 'r', encoding='utf-8') as f:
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
# MAGIC #### Figure extraction utils

# COMMAND ----------

def crop_figure_from_page(pdf_bytes: bytes, page_num: int, polygon: list[float]) -> bytes:
    """
    Render a single PDF page and crop to the bounding box of a Doc Intel polygon.

    Args:
        pdf_bytes:  Raw PDF file bytes.
        page_num:   1-based page number where the figure appears.
        polygon:    Doc Intel polygon as [x0,y0,x1,y1,x2,y2,x3,y3] in inches
                    from the top-left corner of the page.

    Returns:
        JPEG bytes of the cropped figure region.

    Notes:
        - Doc Intel polygon coordinates are in inches; pymupdf uses points (1 pt = 1/72 inch).
        - A small padding (FIG_PADDING_PT) is added around the crop to avoid tight cuts.
        - Pages are rendered at PAGE_IMG_DPI for good readability of text within figures.
    """
    mat = fitz.Matrix(PAGE_IMG_DPI / 72, PAGE_IMG_DPI / 72)

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[page_num - 1]  # fitz is 0-indexed

        # Convert inch coords to points, compute bounding rect with padding
        xs = polygon[0::2]
        ys = polygon[1::2]
        rect = fitz.Rect(
            max(0,                     min(xs) * 72 - FIG_PADDING_PT),
            max(0,                     min(ys) * 72 - FIG_PADDING_PT),
            min(page.rect.width,  max(xs) * 72 + FIG_PADDING_PT),
            min(page.rect.height, max(ys) * 72 + FIG_PADDING_PT),
        )

        pix = page.get_pixmap(matrix=mat, clip=rect)
        return pix.tobytes("jpeg", jpg_quality=PAGE_IMG_QUALITY)


def extract_figures(ocr_json: dict) -> list[dict]:
    """
    Parse the Doc Intel figures[] array and return a flat list of figure dicts.

    Each returned dict has:
        page_num (int):   1-based page number of the figure.
        polygon  (list):  8-float bounding polygon [x0,y0,...,x3,y3] in inches.
        fig_id   (str):   Doc Intel figure ID (e.g. "fig-1").

    Figures spanning multiple pages take only the first bounding region.
    Figures with no bounding regions are skipped.
    """
    figures = []
    for fig in ocr_json.get("figures", []):
        brs = fig.get("boundingRegions", [])
        if not brs:
            continue
        br = brs[0]  # use first bounding region for multi-page figures
        polygon = br.get("polygon", [])
        if len(polygon) < 8:
            continue  # malformed polygon — skip
        figures.append({
            "fig_id":   fig.get("id", ""),
            "page_num": br["pageNumber"],
            "polygon":  polygon,
        })
    return figures

# COMMAND ----------

# MAGIC %md
# MAGIC #### LLM calls

# COMMAND ----------

VISION_PROMPT = (
    "Describe this figure from a railroad operations document in detail "
    "for use in a vector search index. Include all visible text, data "
    "values, labels, chart titles, axis labels, table content, diagram "
    "annotations, and any other visual content. Be thorough and specific "
    "so the description can be matched by a semantic search query."
)

nest_asyncio.apply()

WINDOW_SIZE    = 50
MAX_CONCURRENT = 8

token_provider = get_bearer_token_provider(DefaultAzureCredential(), AOAI_SCOPE)


async def process_doc_figures(row, source_path, service):
    """Process all figures for a single document. Returns True if succeeded."""
    file_guid = row["FILE_GUID"]
    file_nm   = row["FILE_NM"]
    blob_url  = row["BLOB_URL"]

    ocr_path = f"{source_path}/{file_nm}/ocr_results/{file_nm}_SEMANTIC.json"
    ocr_str  = await asyncio.to_thread(read_text_from_adls, ocr_path)
    ocr_json = json.loads(ocr_str)

    figures = extract_figures(ocr_json)
    print(f'  Figures found: {len(figures)}')

    if not figures:
        now = datetime.now()
        sentinel = [{
            "DOC_IMG_GUID":    str(uuid.uuid4()),
            "FILE_GUID":       file_guid,
            "DOC_PAGE_NUM":    0,
            "IMG_IDX":         -1,
            "BLOB_URL":        None,
            "IMG_DESC_TXT":    None,
            "IMG_DESC_VCTR":   None,
            "CRET_DT":         now.date(),
            "AZURE_LOAD_DTTM": now,
        }]
        _write_records(sentinel, DOC_IMGS_TABLE)
        print(f'  [INFO] No figures — sentinel record written.')
        return True

    pdf_bytes = await asyncio.to_thread(read_bytes_from_adls, blob_url)

    now = datetime.now()
    descriptions = []
    fig_meta = []

    for fig_idx, fig in enumerate(figures):
        page_num = fig["page_num"]
        polygon  = fig["polygon"]
        print(f'  Figure {fig_idx + 1}/{len(figures)} on page {page_num} ...', end=' ')

        try:
            fig_bytes = crop_figure_from_page(pdf_bytes, page_num, polygon)

            img_path = (
                f"{source_path}/{file_nm}/doc_imgs/"
                f"{file_nm}_fig_p{page_num}_{fig_idx:04d}.jpg"
            )
            await asyncio.to_thread(write_bytes_to_adls, img_path, fig_bytes)

            desc = await service.query_vision(fig_bytes, VISION_PROMPT, model=VISION_MODEL)
            descriptions.append(desc)
            fig_meta.append({
                "page_num": page_num,
                "fig_idx":  fig_idx,
                "img_path": img_path,
            })
            print('done')

        except Exception as fig_exc:
            print(f'\n  [ERROR] Figure {fig_idx + 1} skipped: {fig_exc}')
            logging.error(f'### Figure {fig_idx} in {file_nm} failed: {fig_exc}')
            _log_error(file_nm, blob_url, fig_exc, file_guid=file_guid)

    if not descriptions:
        print(f'  [WARN] All figures failed for {file_nm} — no records written, will retry.')
        return False

    vectors = await service.embed_batch(descriptions, model=EMBED_MODEL)

    doc_fig_records = []
    for meta, desc, vec in zip(fig_meta, descriptions, vectors):
        doc_fig_records.append({
            "DOC_IMG_GUID":    str(uuid.uuid4()),
            "FILE_GUID":       file_guid,
            "DOC_PAGE_NUM":    meta["page_num"],
            "IMG_IDX":         meta["fig_idx"],
            "BLOB_URL":        meta["img_path"],
            "IMG_DESC_TXT":    desc,
            "IMG_DESC_VCTR":   vec,
            "CRET_DT":         now.date(),
            "AZURE_LOAD_DTTM": now,
        })

    print(f'  Figures processed: {len(doc_fig_records)}/{len(figures)} → {source_path}/{file_nm}/doc_imgs/')
    _write_records(doc_fig_records, DOC_IMGS_TABLE)
    return True

# COMMAND ----------

# MAGIC %md
# MAGIC #### Job batch runner
# MAGIC
# MAGIC > **DDL**: Table DDL has been moved to `0_DDL_SETUP.py` (Task 0 in the Job DAG).

# COMMAND ----------

ERRORS_TABLE = CATALOG + "." + ADLS_SCHEMA + ".t_doc_proc_errors"
NOTEBOOK_NM  = "3_DOC_IMGS_JOB-TRIGGERED"


def _write_records(records, table_name):
    """Checkpoint: write one document's records to Delta immediately."""
    if not records:
        return
    df = spark.createDataFrame(records)
    df = df.withColumn("AZURE_LOAD_DTTM", df["AZURE_LOAD_DTTM"].cast("timestamp_ntz"))
    df.write.format("delta").mode("append").saveAsTable(table_name)


def _log_error(file_nm, blob_url, exc, file_guid=None):
    """Log a per-document (or per-figure) processing error to the persistent error table."""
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


async def run_doc_imgs_pipeline():
    async with AzureOpenAIService(
        resource_name=AOAI_RESOURCE,
        api_version=AOAI_API_VERSION,
        token_provider=token_provider,
    ) as service:
        for config in PIPELINE_CONFIGS:
            source_path = config["source_path"].rstrip("/")

            unprocessed = spark.sql("""
                SELECT m.FILE_GUID, m.FILE_NM, m.FILE_EXT, m.BLOB_URL, m.IMG_CNT
                FROM {metadata_table} m
                LEFT JOIN {doc_imgs_table} d ON m.FILE_GUID = d.FILE_GUID
                WHERE d.FILE_GUID IS NULL
                  AND m.BLOB_URL LIKE '{source_path}%'
            """.format(
                metadata_table=METADATA_TABLE,
                doc_imgs_table=DOC_IMGS_TABLE,
                source_path=source_path
            )).collect()

            total = len(unprocessed)
            print(f'\n{"="*60}')
            print(f'[JOB START] {total} document(s) to extract figures from:')
            print(f'            {source_path}')
            print(f'{"="*60}')

            if not unprocessed:
                print('[JOB] No unprocessed documents — done.')
                continue

            sem = asyncio.Semaphore(MAX_CONCURRENT)
            succeeded, failed = 0, []

            async def process_one(i, row):
                nonlocal succeeded
                async with sem:
                    file_nm  = row["FILE_NM"]
                    blob_url = row["BLOB_URL"]
                    img_cnt  = row["IMG_CNT"]
                    print(f'\n--- Document {i}/{total}: {file_nm} (DocIntel reports {img_cnt} figure(s)) ---')

                    try:
                        ok = await process_doc_figures(row, source_path, service)
                        if ok:
                            succeeded += 1
                            print(f'  ✓ [{succeeded}] {file_nm}')
                    except Exception as e:
                        failed.append(file_nm)
                        print(f'[ERROR] {file_nm}: {e}')
                        logging.error(f'### Failed to process doc images for {file_nm}: {e}')
                        _log_error(file_nm, blob_url, e, file_guid=row["FILE_GUID"])

            num_windows = -(-total // WINDOW_SIZE)
            for win_start in range(0, total, WINDOW_SIZE):
                window = unprocessed[win_start : win_start + WINDOW_SIZE]
                win_num = win_start // WINDOW_SIZE + 1
                print(f'\n[Window {win_num}/{num_windows}] Processing {len(window)} document(s)...')

                tasks = [
                    process_one(win_start + j + 1, row)
                    for j, row in enumerate(window)
                ]
                await asyncio.gather(*tasks, return_exceptions=True)

            print(f'\n{"="*60}')
            print(f'[DONE] {succeeded}/{total} succeeded, {len(failed)} errored.')
            if failed:
                print('Errored documents (logged to t_doc_proc_errors):')
                for f in failed:
                    print(f'  - {f}')
            print(f'{"="*60}\n')


asyncio.run(run_doc_imgs_pipeline())

# COMMAND ----------

# MAGIC %md
# MAGIC #### Inspect results

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     FILE_GUID,
# MAGIC     DOC_PAGE_NUM,
# MAGIC     IMG_IDX,
# MAGIC     BLOB_URL,
# MAGIC     LEFT(IMG_DESC_TXT, 300) AS DESC_PREVIEW,
# MAGIC     CRET_DT
# MAGIC FROM dev.ops_saf_prep.t_doc_imgs
# MAGIC WHERE IMG_IDX >= 0   -- exclude sentinel rows
# MAGIC ORDER BY FILE_GUID, IMG_IDX