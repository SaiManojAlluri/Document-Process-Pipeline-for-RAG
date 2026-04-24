# Databricks notebook source
# MAGIC %md
# MAGIC ### Document Processing Pipeline (DPP): CHUNKER
# MAGIC
# MAGIC <br>
# MAGIC
# MAGIC ```
# MAGIC CREATED: 2026-03-05
# MAGIC AUTHORS: GENAI TEAM
# MAGIC ```
# MAGIC
# MAGIC **Inputs**:
# MAGIC - Reads unprocessed documents from `t_doc_metadata` (LEFT JOIN against `t_doc_chunks`).
# MAGIC - Loads OCR JSON from ADLS at `{source_path}/{stem}/ocr_results/{stem}_SEMANTIC.json`.
# MAGIC
# MAGIC **Processing steps include**:
# MAGIC 1. Semantic chunking using Doc Intel `paragraph.role` objects as section boundaries.
# MAGIC    - `title` / `sectionHeading` roles flush the current chunk and anchor a new one.
# MAGIC    - `pageHeader` / `pageFooter` / `pageNumber` roles are skipped (navigation noise).
# MAGIC    - `footnote` and body paragraphs (no role) accumulate in the current chunk.
# MAGIC    - When accumulated body text exceeds 500 tokens, split at the last sentence boundary.
# MAGIC 2. Vectorize each text chunk using `text-embedding-3-large`.
# MAGIC
# MAGIC **Output**: Writes to `t_doc_chunks` in Azure Datalake.
# MAGIC
# MAGIC **Trigger**: Downstream task of `INGESTION_JOB-TRIGGERED` in the Databricks multi-task Job.

# COMMAND ----------

%pip install tiktoken azure-identity nest-asyncio openai typing-extensions

# COMMAND ----------

# MAGIC %md
# MAGIC #### Imports

# COMMAND ----------

import mlflow
mlflow.tracing.disable()   # suppress auto-tracing of OpenAI calls (payloads exceed 10MB limit)

import os
import re
import json
import uuid
import logging
import tempfile
import traceback
from datetime import datetime

import asyncio
import tiktoken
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
EMBED_MODEL      = "text-embedding-3-large"
AOAI_SCOPE       = "https://cognitiveservices.azure.com/.default"
ENCODING_TYPE    = "cl100k_base"

METADATA_TABLE   = CATALOG + "." + ADLS_SCHEMA + ".t_doc_metadata"
CHUNKS_TABLE     = CATALOG + "." + ADLS_SCHEMA + ".t_doc_chunks"

CHUNK_TOKEN_LIMIT = 500   # max tokens per body-text chunk before splitting at sentence boundary

# COMMAND ----------

# MAGIC %md
# MAGIC #### Text utils

# COMMAND ----------

def unicode_to_ascii(text):
    replacements = {
        '\u2265': '>=',
        '\u2264': '<=',
        '\u00a7': 'Section',
        '\u00bf': '¿',
        '\u2260': '!=',
        '\u003c': '<',
        '\u003e': '>',
    }
    for unicode_char, ascii_char in replacements.items():
        text = text.replace(unicode_char, ascii_char)
    return text


def normalize_text(text):
    text = unicode_to_ascii(text)
    text = re.sub(r'\s', ' ', text)
    text = re.sub(r'[\r\t]', ' ', text)
    text = ''.join(ch for ch in text if ch.isprintable())
    text = re.sub(r' +', ' ', text)
    return text.strip()


def truncate_text_by_token_count(text, max_token_count, encoding):
    tokens = encoding.encode(text)
    truncated_tokens = tokens[:max_token_count]
    return encoding.decode(truncated_tokens)

# COMMAND ----------

# MAGIC %md
# MAGIC #### ADLS utils

# COMMAND ----------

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

# COMMAND ----------

# MAGIC %md
# MAGIC #### Chunking algorithm

# COMMAND ----------

SKIP_ROLES     = frozenset({"pageHeader", "pageFooter", "pageNumber"})
BOUNDARY_ROLES = frozenset({"title", "sectionHeading"})


def find_sentence_split(text: str, max_tokens: int, encoding) -> tuple[str, str]:
    """
    Split `text` at the last sentence boundary (. ? !) that keeps the first
    part within `max_tokens`. Returns (before, after).

    If no sentence boundary is found within the limit, falls back to the last
    word boundary. If no word boundary, returns (text[:token_limit_chars], rest).
    """
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text, ""

    # Decode just the first max_tokens — this is the region we search for a boundary
    at_limit = encoding.decode(tokens[:max_tokens])

    # Look for last sentence ending (. ? !) followed by whitespace within at_limit
    sentence_matches = list(re.finditer(r'(?<=[.?!])\s+', at_limit))
    if sentence_matches:
        pos = sentence_matches[-1].end()
        return text[:pos].strip(), text[pos:].strip()

    # Fall back: last whitespace boundary within at_limit
    word_matches = list(re.finditer(r'\s+', at_limit))
    if word_matches:
        pos = word_matches[-1].start()
        return text[:pos].strip(), text[pos:].strip()

    # Last resort: split exactly at the decoded token boundary
    return at_limit.strip(), text[len(at_limit):].strip()


def chunk_paragraphs(paragraphs: list, encoding) -> list[dict]:
    """
    Semantically chunk a Doc Intel paragraphs array.

    Strategy:
      - title / sectionHeading  → flush current chunk, start new chunk anchored by heading
      - pageHeader / pageFooter / pageNumber → skip
      - footnote                → append to current chunk
      - body (no role)          → accumulate; split at sentence boundary when token limit reached

    Returns a list of chunk dicts with keys: text, pages, role, tokens.
    Documents with no roles fall entirely into the token-based splitting path.
    """
    chunks  = []
    texts   = []       # accumulated paragraph contents for current chunk
    pages   = set()    # page numbers covered by current chunk
    role    = "body"   # role label for current chunk
    tokens  = 0        # running token count for current chunk

    def flush():
        nonlocal texts, pages, role, tokens
        if not texts:
            return
        chunk_text = " ".join(texts).strip()
        if chunk_text:
            chunks.append({
                "text":   chunk_text,
                "pages":  sorted(pages),
                "role":   role,
                "tokens": tokens,
            })
        texts, pages, role, tokens = [], set(), "body", 0

    for para in paragraphs:
        para_role    = para.get("role")
        para_content = normalize_text(para.get("content", ""))
        if not para_content:
            continue

        brs      = para.get("boundingRegions", [])
        para_pgs = {br["pageNumber"] for br in brs}
        para_tok = len(encoding.encode(para_content))

        # Skip navigation artifacts
        if para_role in SKIP_ROLES:
            continue

        # Headings: flush current chunk, start a new one anchored by this heading
        if para_role in BOUNDARY_ROLES:
            flush()
            role   = para_role
            texts  = [para_content]
            pages  = para_pgs
            tokens = para_tok
            continue

        # Footnotes and body text: accumulate with token-based sentence-boundary splitting
        combined_text   = (" ".join(texts) + " " + para_content).strip() if texts else para_content
        combined_tokens = tokens + para_tok

        if combined_tokens >= CHUNK_TOKEN_LIMIT and texts:
            # We're at or over the limit — split at a sentence boundary
            before, after = find_sentence_split(combined_text, CHUNK_TOKEN_LIMIT, encoding)
            texts  = [before]
            pages |= para_pgs
            tokens = len(encoding.encode(before))
            flush()
            if after:
                texts  = [after]
                pages  = para_pgs
                tokens = len(encoding.encode(after))
            else:
                texts, pages, tokens = [], para_pgs, 0
        else:
            texts.append(para_content)
            pages |= para_pgs
            tokens = combined_tokens

    flush()
    return chunks

# COMMAND ----------

# MAGIC %md
# MAGIC #### Async service setup

# COMMAND ----------

nest_asyncio.apply()

WINDOW_SIZE    = 50   # max coroutines alive per processing window
MAX_CONCURRENT = 8    # max docs actively calling AOAI at once

token_provider = get_bearer_token_provider(DefaultAzureCredential(), AOAI_SCOPE)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Job batch runner
# MAGIC
# MAGIC > **DDL**: Table DDL has been moved to `0_DDL_SETUP.py` (Task 0 in the Job DAG).

# COMMAND ----------

ERRORS_TABLE = CATALOG + "." + ADLS_SCHEMA + ".t_doc_proc_errors"
NOTEBOOK_NM  = "2_CHUNKING_JOB-TRIGGERED"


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


def get_source_path_for_blob(blob_url: str) -> str:
    """Return the matching PIPELINE_CONFIGS source_path for a given BLOB_URL."""
    for config in PIPELINE_CONFIGS:
        if blob_url.startswith(config["source_path"]):
            return config["source_path"].rstrip("/")
    raise ValueError(f"No PIPELINE_CONFIG matches BLOB_URL: {blob_url}")


encoding = tiktoken.get_encoding(ENCODING_TYPE)


async def run_chunking_pipeline():
    async with AzureOpenAIService(
        resource_name=AOAI_RESOURCE,
        api_version=AOAI_API_VERSION,
        token_provider=token_provider,
        default_model=EMBED_MODEL,
    ) as service:
        sem = asyncio.Semaphore(MAX_CONCURRENT)

        for config in PIPELINE_CONFIGS:
            source_path = config["source_path"].rstrip("/")

            # Find documents in doc_metadata that have not yet been chunked
            unprocessed = spark.sql("""
                SELECT m.FILE_GUID, m.FILE_NM, m.FILE_EXT, m.BLOB_URL
                FROM {metadata_table} m
                LEFT JOIN {chunks_table} c ON m.FILE_GUID = c.FILE_GUID
                WHERE c.FILE_GUID IS NULL
                  AND m.BLOB_URL LIKE '{source_path}%'
            """.format(
                metadata_table=METADATA_TABLE,
                chunks_table=CHUNKS_TABLE,
                source_path=source_path
            )).collect()

            total = len(unprocessed)
            print(f'\n{"="*60}')
            print(f'[JOB START] {total} document(s) to chunk from:')
            print(f'            {source_path}')
            print(f'{"="*60}')

            if not unprocessed:
                print('[JOB] No unprocessed documents — done.')
                continue

            succeeded, failed = 0, []

            async def process_doc(doc_num, row):
                nonlocal succeeded
                async with sem:
                    file_guid = row["FILE_GUID"]
                    file_nm   = row["FILE_NM"]
                    blob_url  = row["BLOB_URL"]
                    ocr_path  = f"{source_path}/{file_nm}/ocr_results/{file_nm}_SEMANTIC.json"

                    try:
                        ocr_str  = await asyncio.to_thread(read_text_from_adls, ocr_path)
                        ocr_json = json.loads(ocr_str)

                        paragraphs = ocr_json.get("paragraphs", [])
                        chunks = chunk_paragraphs(paragraphs, encoding)

                        if not chunks:
                            print(f'  [{doc_num}/{total}] [WARN] No chunks for {file_nm} — skipping.')
                            return

                        # Batch-embed all chunks in a single API call
                        chunk_texts = [c["text"] for c in chunks]
                        vectors = await service.embed_batch(chunk_texts)

                        now = datetime.now()
                        doc_chunks = []
                        for idx, chunk in enumerate(chunks):
                            doc_chunks.append({
                                "FILE_GUID":       file_guid,
                                "CHUNK_GUID":      str(uuid.uuid4()),
                                "CHUNK_IDX":       idx,
                                "CHUNK_TXT":       chunk["text"],
                                "CHUNK_VCTR":      vectors[idx],
                                "CHUNK_ROLE":      chunk["role"],
                                "PAGE_NUMS":       chunk["pages"],
                                "TOKEN_CNT":       chunk["tokens"],
                                "CRET_DT":         now.date(),
                                "AZURE_LOAD_DTTM": now,
                            })

                        _write_records(doc_chunks, CHUNKS_TABLE)
                        succeeded += 1
                        print(f'  ✓ [{doc_num}/{total}] {file_nm} — {len(doc_chunks)} chunk(s)')

                    except Exception as e:
                        failed.append(file_nm)
                        print(f'  [ERROR] [{doc_num}/{total}] {file_nm}: {e}')
                        logging.error(f'### Failed to chunk {file_nm}: {e}')
                        _log_error(file_nm, blob_url, e, file_guid=file_guid)

            # Process in bounded windows — NOT all docs at once
            num_windows = -(-total // WINDOW_SIZE)
            for win_start in range(0, total, WINDOW_SIZE):
                window = unprocessed[win_start : win_start + WINDOW_SIZE]
                win_num = win_start // WINDOW_SIZE + 1
                print(f'\n[Window {win_num}/{num_windows}] Processing {len(window)} document(s)...')

                tasks = [
                    process_doc(win_start + j + 1, row)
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


asyncio.run(run_chunking_pipeline())

# COMMAND ----------

# MAGIC %md
# MAGIC #### Inspect results

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     FILE_GUID,
# MAGIC     CHUNK_IDX,
# MAGIC     CHUNK_ROLE,
# MAGIC     PAGE_NUMS,
# MAGIC     TOKEN_CNT,
# MAGIC     LEFT(CHUNK_TXT, 200) AS CHUNK_PREVIEW
# MAGIC FROM dev.ops_saf_prep.t_doc_chunks
# MAGIC ORDER BY FILE_GUID, CHUNK_IDX
