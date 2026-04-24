# Databricks notebook source
# MAGIC %md
# MAGIC ### Document Processing Pipeline (DPP): INGESTOR
# MAGIC
# MAGIC <br>
# MAGIC
# MAGIC ```
# MAGIC CREATED: 2026-03-03T20:00:10-08:00
# MAGIC UPDATED: 2026-03-04T09:41:10-08:00
# MAGIC AUTHORS: GENAI TEAM
# MAGIC ``` 
# MAGIC
# MAGIC **Inputs**: 
# MAGIC - This notebook processes documents from multiple secure Blob Storage locations.
# MAGIC - It is triggered by Databricks Workflow Job whenever new files are added to a given source path. 
# MAGIC
# MAGIC **Processing steps include**: 
# MAGIC 1. Create basic doc metadata (guid, sha265, filename, file extension, blob url, etc.)
# MAGIC 2. OCR using Azure DocIntel
# MAGIC 3. Create advanced doc metadata (counts of tables/figures/pages/paragraphs/lines/words/tokens)
# MAGIC 4. Create synopsis of doc
# MAGIC 5. Create vector of synopsis
# MAGIC
# MAGIC **Output**: Writes to `doc_metadata` in Azure Datalake.

# COMMAND ----------

# %python
# import sys
# sys.version

%pip install openai typing-extensions azure-ai-documentintelligence tiktoken azure-identity azure-storage-blob nest-asyncio

# COMMAND ----------

# MAGIC %md
# MAGIC #### Imports

# COMMAND ----------

import os
import re
import json
import uuid
import base64
import hashlib
import logging
import traceback
from datetime import datetime

import asyncio
import tiktoken
import nest_asyncio
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
from azure_openai_service import AzureOpenAIService
from pyspark.sql.functions import udf, col
from pyspark.sql.types import StringType

# RESERVED WHEN MOSAIC PERMISSION ISSUES ARE RESOLVED
# deploy_client = mlflow.deployments.get_deploy_client("databricks")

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

# MOSAIC_ENDPOINT       = "databricks-claude-opus-4-6"
# MOSAIC_EMBED_ENDPOINT = "aoai-embedding"
# BACKUP LLM-------------------------------
AOAI_RESOURCE    = "aoai-instance-2"
AOAI_API_VERSION = "2025-01-01-preview"
#------------------------------------------
AOAI_MODEL       = "gpt-5"
EMBED_MODEL      = "text-embedding-3-large"
AOAI_SCOPE       = "https://cognitiveservices.azure.com/.default"

DOC_INTEL_RESOURCE    = "docintel-service-nonprod"
MAX_INFERENCE_TOKENS  = 120000
MAX_EMBED_TOKENS      = 6000
ENCODING_TYPE         = "cl100k_base"
ALLOWED_FILE_TYPES    = {"pdf"} # {"pdf", "docx", "xlsx", "pptx", "txt", "html", "jpg", "jpeg", "png"}

# COMMAND ----------

# MAGIC %md
# MAGIC #### Doc utils

# COMMAND ----------

def calculate_sha256(blob_data):
    sha256_hash = hashlib.sha256()
    sha256_hash.update(blob_data)
    sha256_hash = base64.b64encode(sha256_hash.digest()).decode()
    return sha256_hash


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
    return text


def truncate_text_by_token_count(text, max_token_count, encoding):
    tokens = encoding.encode(text)
    truncated_tokens = tokens[:max_token_count]
    truncated_text = encoding.decode(truncated_tokens)
    return truncated_text


def process_raw_file_name(raw_file_name):
    base, extension = os.path.splitext(raw_file_name)
    proc_base = re.sub(r'[^\w\s]', '_', base)
    proc_base = re.sub(r'_+', '_', proc_base).replace(' ', '_')
    return proc_base + extension.lower()


def get_doc_stats(json_data):
    document_statistics = {}
    try:
        data = json.loads(json_data)
        document_statistics['word_count']      = sum(len(page.get("words", [])) for page in data.get("pages", []))
        document_statistics['line_count']      = sum(len(page.get("lines", [])) for page in data.get("pages", []))
        document_statistics['paragraph_count'] = len(data.get("paragraphs", []))
        document_statistics['image_count']     = len(data.get("figures", []))
        document_statistics['table_count']     = len(data.get("tables", []))
        document_statistics['page_count']      = len(data.get("pages", []))
    except Exception as e:
        logging.error(f'Error processing document statistics: {e}')
        raise
    return document_statistics

# COMMAND ----------

# MAGIC %md
# MAGIC #### LLM clients and calls

# COMMAND ----------

def get_doc_intel_client():
    return DocumentIntelligenceClient(
        endpoint=f"https://{DOC_INTEL_RESOURCE}.cognitiveservices.azure.com/",
        credential=DefaultAzureCredential()
    )


def get_doc_layout_from_bytes(client, file_bytes):
    # Uses bytes_source — no SAS URL needed, bytes already in memory from Auto Loader
    try:
        poller = client.begin_analyze_document(
            "prebuilt-layout",
            AnalyzeDocumentRequest(bytes_source=file_bytes)
        )
        result = poller.result()
        logging.info('#### Document OCR complete.')
        return json.dumps(result.as_dict())
    except Exception as e:
        logging.error(f'#### Failed to get doc layout: {e}')
        raise


SYNOPSIS_SYSTEM_PROMPT = (
    "Assume the role of an expert Database Search Optimizer. Create a synopsis of the "
    "user-supplied document. The synopsis will be vectorized and queried by the retriever "
    "component in a Retrieval Augmented Generation (RAG) system. Focus on creating a synopsis "
    "that will result in high cosine relevance when queried."
)

SYNOPSIS_USER_PROMPT = (
    "Create a thorough synopsis of the following text content. Users will be querying a RAG "
    "system with questions that may relate to this document. Your synopsis should result in "
    "high cosine relevance for a multitude of questions related to this document.\n\n"
    "**Document**:\n{text}"
)

SYNOPSIS_SCHEMA = {
    "type": "object",
    "properties": {"synopsis": {"type": "string"}},
    "required": ["synopsis"],
    "additionalProperties": False,
}

# COMMAND ----------

# MAGIC %md
# MAGIC #### ADLS utils

# COMMAND ----------

import tempfile

def write_bytes_to_adls(abfss_path: str, data: bytes) -> None:
    """Stage bytes to a local temp file, then copy to ADLS via dbutils.fs.cp() (Unity Catalog credential vending)."""
    suffix = os.path.splitext(abfss_path)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        dbutils.fs.cp(f"file://{tmp_path}", abfss_path)
    finally:
        os.unlink(tmp_path)

# TRIED WRITING DIRECTLY TO ADLS. DID NOT WORK

# from azure.storage.blob import BlobClient

# def write_bytes_to_adls(abfss_path: str, data: bytes) -> None:
#     """Writes raw bytes to ADLS via BlobClient + managed identity. Bypasses Hadoop OAuth config."""
#     # Parse abfss://<container>@<account>.dfs.core.windows.net/<blob/path>
#     path = abfss_path.replace("abfss://", "")
#     container, rest = path.split("@", 1)
#     host, blob_name = rest.split("/", 1)
#     account_name = host.split(".")[0]

#     blob_client = BlobClient(
#         account_url=f"https://{account_name}.blob.core.windows.net",
#         container_name=container,
#         blob_name=blob_name,
#         credential=DefaultAzureCredential()
#     )
#     blob_client.upload_blob(data, overwrite=True)


# FOR STREAMING ONLY. ALSO DID NOT WORK

# def write_bytes_to_adls(path, data):
#     """Writes raw bytes to ADLS using the cluster's managed identity via Hadoop FS API."""
#     sc     = spark.sparkContext
#     hadoop = sc._jvm.org.apache.hadoop
#     fs     = hadoop.fs.FileSystem.get(
#                  hadoop.fs.Path(path).toUri(),
#                  sc._jsc.hadoopConfiguration()
#              )
#     out = fs.create(hadoop.fs.Path(path), True)  # True = overwrite
#     out.write(data)
#     out.close()


# COMMAND ----------

# MAGIC %md
# MAGIC #### Document processor

# COMMAND ----------

async def process_document(row, source_path, doc_intel_client, encoding, service):
    file_bytes = bytes(row["content"])
    file_path  = row["path"]
    file_name  = file_path.split("/")[-1]
    _, ext     = os.path.splitext(file_name)
    ext_clean  = ext.lower().lstrip(".")

    if ext_clean not in ALLOWED_FILE_TYPES:
        print(f'[SKIP] Unsupported file type "{ext_clean}": {file_name}')
        return None

    blob_guid      = str(uuid.uuid4())
    file_hash      = calculate_sha256(file_bytes)
    base_file_name = process_raw_file_name(file_name)
    stem           = os.path.splitext(base_file_name)[0]

    print(f'[1/6] START      | {file_name}')
    print(f'      guid       = {blob_guid}')
    print(f'      size       = {len(file_bytes):,} bytes')

    ocr_str    = await asyncio.to_thread(get_doc_layout_from_bytes, doc_intel_client, file_bytes)
    file_table = get_doc_stats(ocr_str)
    print(f'[2/6] OCR DONE   | pages={file_table["page_count"]}  words={file_table["word_count"]}  tables={file_table["table_count"]}  images={file_table["image_count"]}')

    ocr_json            = json.loads(ocr_str)
    process_content_obj = normalize_text(ocr_json['content'])
    file_table['token_count'] = len(encoding.encode(process_content_obj))
    truncated_content_obj     = truncate_text_by_token_count(process_content_obj, MAX_INFERENCE_TOKENS, encoding)
    print(f'[3/6] TEXT READY | tokens={file_table["token_count"]:,}  sending={min(file_table["token_count"], MAX_INFERENCE_TOKENS):,} to LLM')

    synopsis_result = await service.query_structured(
        system_prompt=SYNOPSIS_SYSTEM_PROMPT,
        user_prompt=SYNOPSIS_USER_PROMPT.format(text=truncated_content_obj),
        schema_dict=SYNOPSIS_SCHEMA,
        model=AOAI_MODEL,
        temperature=1,
    )
    synopsis = synopsis_result["synopsis"]
    truncated_synopsis = truncate_text_by_token_count(synopsis, MAX_EMBED_TOKENS, encoding)
    print(f'[4/6] SYNOPSIS   | length={len(synopsis):,} chars')

    vectors = await service.embed_batch([truncated_synopsis], model=EMBED_MODEL)
    synopsis_vector = vectors[0]
    print(f'[5/6] EMBEDDINGS | dims={len(synopsis_vector)}')

    now = datetime.now()
    record = {
        "FILE_GUID":       blob_guid,
        "FILE_HASH":       file_hash,
        "FILE_NM":         stem,
        "FILE_EXT":        ext_clean,
        "BLOB_URL":        file_path,
        "TOKEN_CNT":       file_table['token_count'],
        "WORD_CNT":        file_table['word_count'],
        "LINE_CNT":        file_table['line_count'],
        "PARA_CNT":        file_table['paragraph_count'],
        "IMG_CNT":         file_table['image_count'],
        "TBL_CNT":         file_table['table_count'],
        "PAGE_CNT":        file_table['page_count'],
        "SYNOPSIS_TXT":    synopsis,
        "SYNOPSIS_VCTR":   synopsis_vector,
        "CRET_DT":         now.date(),
        "AZURE_LOAD_DTTM": now,
    }

    base     = source_path.rstrip("/")
    file_out = f"{base}/{stem}/{base_file_name}"
    ocr_out  = f"{base}/{stem}/ocr_results/{stem}_SEMANTIC.json"

    print(f'[6/6] RECORD BUILT')
    return record, file_bytes, ocr_str, file_out, ocr_out

# COMMAND ----------

# MAGIC %md
# MAGIC #### Batch Processor

# COMMAND ----------

ERRORS_TABLE = CATALOG + "." + ADLS_SCHEMA + ".t_doc_proc_errors"
NOTEBOOK_NM  = "1_INGESTION_JOB-TRIGGERED"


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
        "FILE_GUID":       file_guid or "",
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


nest_asyncio.apply()

WINDOW_SIZE    = 50
MAX_CONCURRENT = 8

token_provider = get_bearer_token_provider(DefaultAzureCredential(), AOAI_SCOPE)


async def run_ingestion_batch(config, batch_df, service):
    """Process a batch of new files with async concurrency."""
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    doc_intel_client = get_doc_intel_client()
    encoding = tiktoken.get_encoding(ENCODING_TYPE)

    rows = batch_df.collect()
    total = len(rows)
    print(f'\n{"="*60}')
    print(f'[BATCH] {total} file(s) to process')
    print(f'{"="*60}')

    succeeded, failed = 0, []

    async def process_one(i, row):
        nonlocal succeeded
        async with sem:
            file_path = row["path"]
            file_nm = file_path.split("/")[-1]
            print(f'\n--- File {i}/{total} ---')
            try:
                result = await process_document(
                    row, config["source_path"], doc_intel_client, encoding, service
                )

                if result is None:
                    return

                record, file_bytes, ocr_str, file_out, ocr_out = result

                await asyncio.to_thread(write_bytes_to_adls, file_out, file_bytes)
                print(f'      → Original saved : {file_out.split("/")[-1]}')

                await asyncio.to_thread(dbutils.fs.put, ocr_out, ocr_str, True)
                print(f'      → OCR saved       : {ocr_out.split("/")[-1]}')

                _write_records([record], config["delta_table"])
                succeeded += 1
                print(f'      → Delta written   : {config["delta_table"]}')

            except Exception as e:
                failed.append(file_nm)
                print(f'[ERROR] File {i}/{total} failed: {file_path}')
                print(f'        Reason: {e}')
                logging.error(f'### Failed to process {file_path}: {e}')
                try:
                    _log_error(file_nm, file_path, e)
                except Exception as log_exc:
                    print(f'[WARN]  Error-log write failed for {file_nm}: {log_exc}')
                    logging.error(f'### Could not write error log for {file_nm}: {log_exc}')

    num_windows = -(-total // WINDOW_SIZE)
    for win_start in range(0, total, WINDOW_SIZE):
        window = rows[win_start : win_start + WINDOW_SIZE]
        win_num = win_start // WINDOW_SIZE + 1
        print(f'\n[Window {win_num}/{num_windows}] Processing {len(window)} file(s)...')

        tasks = [
            process_one(win_start + j + 1, row)
            for j, row in enumerate(window)
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

    print(f'\n[BATCH] DONE — {succeeded}/{total} succeeded, {len(failed)} errored.')
    if failed:
        print('Errored documents (logged to t_doc_proc_errors):')
        for f in failed:
            print(f'  - {f}')
    print(f'{"="*60}\n')

# COMMAND ----------

# MAGIC %md
# MAGIC #### Job batch runner

# COMMAND ----------

hash_udf = udf(calculate_sha256, StringType())

def list_files_recursive(path):
    """Return a flat list of FileInfo objects for all files under path."""
    results = []
    for item in dbutils.fs.ls(path):
        if item.name.endswith('/'):
            results.extend(list_files_recursive(item.path))
        else:
            results.append(item)
    return results


for config in PIPELINE_CONFIGS:
    logging.info(f'[JOB START] Scanning: {config["source_path"]}')

    # --- Stage 1: metadata-only scan — no file content I/O ---

    all_files = list_files_recursive(config["source_path"])

    # {BLOB_URL -> AZURE_LOAD_DTTM} for already-processed files
    processed = {
        row.BLOB_URL: row.AZURE_LOAD_DTTM
        for row in spark.table(config["delta_table"]).select("BLOB_URL", "AZURE_LOAD_DTTM").collect()
    }

    candidate_paths = []
    for f in all_files:
        if f.path not in processed:
            candidate_paths.append(f.path)                    # new path — never seen
        else:
            file_mtime = datetime.fromtimestamp(f.modificationTime / 1000)
            if file_mtime > processed[f.path]:
                candidate_paths.append(f.path)                # same path, newer content

    logging.info(f'[JOB] {len(all_files)} total file(s) | {len(candidate_paths)} candidate(s) after Stage 1')

    if not candidate_paths:
        logging.info('[JOB] No new or modified files — done.')
        continue

    # --- Stage 2: content I/O for candidates only, SHA-256 dedup ---

    candidates_df = (
        spark.read
            .format("binaryFile")
            .load(candidate_paths)
            .withColumn("FILE_HASH", hash_udf(col("content")))
    )

    known_hashes_df = spark.table(config["delta_table"]).select("FILE_HASH")
    new_files_df    = candidates_df.join(known_hashes_df, on="FILE_HASH", how="left_anti")

    new_count = new_files_df.count()
    logging.info(f'[JOB] {new_count} truly new file(s) after Stage 2 SHA-256 filter')

    if new_count == 0:
        logging.info('[JOB] All candidates were duplicate content — done.')
        continue

    async def _run_batch():
        async with AzureOpenAIService(
            resource_name=AOAI_RESOURCE,
            api_version=AOAI_API_VERSION,
            token_provider=token_provider,
        ) as service:
            await run_ingestion_batch(config, new_files_df, service)

    asyncio.run(_run_batch())

logging.info('[DONE] Job finished.')

# COMMAND ----------

# MAGIC %md
# MAGIC #### Inspect results

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT * FROM dev.ops_saf_prep.t_doc_metadata