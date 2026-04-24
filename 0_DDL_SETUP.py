# Databricks notebook source
# MAGIC %md
# MAGIC ### Document Processing Pipeline (DPP): DDL SETUP
# MAGIC
# MAGIC <br>
# MAGIC
# MAGIC ```
# MAGIC CREATED: 2026-03-10
# MAGIC AUTHORS: ERIC THOMAS
# MAGIC ```
# MAGIC
# MAGIC **Purpose**:
# MAGIC Idempotent DDL setup for all Delta tables used by the Document Processing Pipeline.
# MAGIC Run once as **Task 0** in the Databricks multi-task Job (all processing tasks depend on this).
# MAGIC Safe to re-run at any time — all statements use `CREATE TABLE IF NOT EXISTS`.
# MAGIC
# MAGIC **Tables created** (in the schema resolved from `file_arrival_location`):
# MAGIC - `t_doc_metadata`    — one row per source document (ingestion output)
# MAGIC - `t_doc_chunks`      — semantic text chunks (chunking output)
# MAGIC - `t_doc_page_imgs`   — page screenshot metadata (page images output)
# MAGIC - `t_doc_imgs`        — figure images + GPT-4o descriptions (doc images output)
# MAGIC - `t_doc_proc_errors` — persistent per-document error log
# MAGIC - `t_sme_evaluations` — SME quality ratings for RAG assistant responses
# MAGIC - `t_prompt_versions` — versioned prompt configurations per project
# MAGIC - `t_app_config`      — versioned runtime settings (model, retrieval, etc.)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Routing

# COMMAND ----------

import os

# Register widget — provides a default for interactive runs; overridden by job base_parameters at runtime.
dbutils.widgets.text("file_arrival_location", "system_safety")
file_arrival_location = dbutils.widgets.get("file_arrival_location")

# ---------------------------------------------------------------------------
# File-type guard — fail fast on self-triggered runs (OCR JSON, page/fig images).
# DDL_CREATION failing causes all downstream tasks to be skipped (depends_on + ALL_SUCCESS).
# ---------------------------------------------------------------------------
ALLOWED_FILE_TYPES = {"pdf"}  # {"pdf", "docx", "xlsx", "pptx", "txt", "html", "jpg", "jpeg", "png"}

trigger_ext = os.path.splitext(file_arrival_location)[1].lower().lstrip(".")
if trigger_ext and trigger_ext not in ALLOWED_FILE_TYPES:
    raise Exception(
        "NON-PROCESSABLE TRIGGER — skipping run. "
        "Extension '" + trigger_ext + "' not in ALLOWED_FILE_TYPES. "
        "Triggered by: " + file_arrival_location
    )
print("Trigger file type : ." + trigger_ext + " — OK")

if "labor_relations" in file_arrival_location:
    ADLS_SCHEMA   = "ops_lab_rel_prep"
    DELTA_SUBPATH = "labor_relations"
else:
    ADLS_SCHEMA   = "ops_saf_prep"
    DELTA_SUBPATH = "safety"

CATALOG    = "dev"
DELTA_BASE = ("abfss://bnsf@stgbnsfbientdatalakedev.dfs.core.windows.net"
              "/datalake/operations/delta_prep/" + DELTA_SUBPATH)

print("Schema            : " + CATALOG + "." + ADLS_SCHEMA)
print("Delta base        : " + DELTA_BASE)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Create tables

# COMMAND ----------

# ---------------------------------------------------------------------------
# t_doc_metadata: one row per source document
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_doc_metadata (
        FILE_GUID       STRING         COMMENT 'Unique identifier (UUID) for this document',
        FILE_HASH       STRING         COMMENT 'Base64-encoded SHA-256 hash of raw file bytes',
        FILE_NM         STRING         COMMENT 'Sanitized base filename without extension',
        FILE_EXT        STRING         COMMENT 'Lowercase file extension without leading dot',
        BLOB_URL        STRING         COMMENT 'Full abfss:// source path of the original file',
        TOKEN_CNT       BIGINT         COMMENT 'tiktoken cl100k_base token count of normalized OCR text',
        WORD_CNT        BIGINT         COMMENT 'Word count from Doc Intel OCR result',
        LINE_CNT        BIGINT         COMMENT 'Line count from Doc Intel OCR result',
        PARA_CNT        BIGINT         COMMENT 'Paragraph count from Doc Intel OCR result',
        IMG_CNT         BIGINT         COMMENT 'Figure/image count from Doc Intel OCR result',
        TBL_CNT         BIGINT         COMMENT 'Table count from Doc Intel OCR result',
        PAGE_CNT        BIGINT         COMMENT 'Page count from Doc Intel OCR result',
        SYNOPSIS_TXT    STRING         COMMENT 'LLM-generated RAG-optimized synopsis',
        SYNOPSIS_VCTR   ARRAY<DOUBLE>  COMMENT 'Embedding vector of the synopsis',
        CRET_DT         DATE           COMMENT 'Partition key — date the record was created',
        AZURE_LOAD_DTTM TIMESTAMP_NTZ  COMMENT 'Timestamp when the record was loaded'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_doc_metadata'
    COMMENT 'Document Intelligence ingestion metadata for RAG pipeline — one row per source document'
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_doc_metadata")

# ---------------------------------------------------------------------------
# t_doc_chunks: semantic text chunks, one row per chunk per document
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_doc_chunks (
        FILE_GUID       STRING         COMMENT 'FK — references t_doc_metadata.FILE_GUID',
        CHUNK_GUID      STRING         COMMENT 'Unique identifier (UUID) for this chunk',
        CHUNK_IDX       BIGINT         COMMENT 'Zero-based sequential index of chunk within document',
        CHUNK_TXT       STRING         COMMENT 'Text content of the chunk',
        CHUNK_VCTR      ARRAY<DOUBLE>  COMMENT 'text-embedding-3-large vector of CHUNK_TXT',
        CHUNK_ROLE      STRING         COMMENT 'Doc Intel paragraph role anchoring this chunk (title, sectionHeading, body)',
        PAGE_NUMS       ARRAY<BIGINT>  COMMENT 'Page numbers (1-based) spanned by this chunk',
        TOKEN_CNT       BIGINT         COMMENT 'tiktoken cl100k_base token count of CHUNK_TXT',
        CRET_DT         DATE           COMMENT 'Partition key — date the record was created',
        AZURE_LOAD_DTTM TIMESTAMP_NTZ  COMMENT 'Timestamp when the record was loaded'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_doc_chunks'
    COMMENT 'Semantic text chunks for RAG retrieval — one row per chunk per document'
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_doc_chunks")

# ---------------------------------------------------------------------------
# t_doc_page_imgs: page screenshot metadata, one row per page per document
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_doc_page_imgs (
        PAGE_IMG_GUID   STRING        COMMENT 'Unique identifier (UUID) for this page image record',
        FILE_GUID       STRING        COMMENT 'FK — references t_doc_metadata.FILE_GUID',
        DOC_PAGE_NUM    BIGINT        COMMENT '1-based page number within the source document',
        BLOB_URL        STRING        COMMENT 'Full abfss:// path to the JPEG page image in ADLS',
        CRET_DT         DATE          COMMENT 'Partition key — date the record was created',
        AZURE_LOAD_DTTM TIMESTAMP_NTZ COMMENT 'Timestamp when the record was loaded'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_doc_page_imgs'
    COMMENT 'Page-level JPEG screenshots for RAG citation and multi-modal display — one row per page per document'
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_doc_page_imgs")

# ---------------------------------------------------------------------------
# t_doc_imgs: figure images + GPT-4o descriptions, one row per figure per document
# Sentinel rows (DOC_PAGE_NUM=0, IMG_IDX=-1) mark documents with no figures.
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_doc_imgs (
        DOC_IMG_GUID    STRING        COMMENT 'Unique identifier (UUID) for this figure record',
        FILE_GUID       STRING        COMMENT 'FK — references t_doc_metadata.FILE_GUID',
        DOC_PAGE_NUM    BIGINT        COMMENT '1-based page number where the figure appears (0 = sentinel for no-figure doc)',
        IMG_IDX         BIGINT        COMMENT 'Zero-based index of this figure within the document (-1 = sentinel)',
        BLOB_URL        STRING        COMMENT 'Full abfss:// path to the cropped figure JPEG in ADLS',
        IMG_DESC_TXT    STRING        COMMENT 'gpt-4o multi-modal description of the figure',
        IMG_DESC_VCTR   ARRAY<DOUBLE> COMMENT 'text-embedding-3-large vector of IMG_DESC_TXT',
        CRET_DT         DATE          COMMENT 'Partition key — date the record was created',
        AZURE_LOAD_DTTM TIMESTAMP_NTZ COMMENT 'Timestamp when the record was loaded'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_doc_imgs'
    COMMENT 'Embedded figure images with multi-modal descriptions for RAG — one row per figure per document'
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_doc_imgs")

# ---------------------------------------------------------------------------
# t_doc_proc_errors: persistent per-document error log
# Written by all four processing notebooks on per-document failure.
# Does NOT affect idempotency — processing notebooks filter via LEFT JOIN on
# their output tables, not on this table.
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_doc_proc_errors (
        ERROR_GUID       STRING        COMMENT 'Unique identifier (UUID) for this error record',
        NOTEBOOK_NM      STRING        COMMENT 'Name of the notebook that logged the error',
        FILE_GUID        STRING        COMMENT 'FK — references t_doc_metadata.FILE_GUID (null if error preceded GUID creation)',
        FILE_NM          STRING        COMMENT 'Filename or sanitized stem that failed',
        BLOB_URL         STRING        COMMENT 'Full abfss:// source path of the document that failed',
        ERROR_MSG        STRING        COMMENT 'str(exception) — short error message',
        ERROR_TRACEBACK  STRING        COMMENT 'Full Python traceback from traceback.format_exc()',
        CRET_DT          DATE          COMMENT 'Partition key — date the error was recorded',
        AZURE_LOAD_DTTM  TIMESTAMP_NTZ COMMENT 'Timestamp when the error was recorded'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_doc_proc_errors'
    COMMENT 'Persistent per-document error log for Document Processing Pipeline — one row per error event'
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_doc_proc_errors")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Verify tables exist

# COMMAND ----------

spark.sql("SHOW TABLES IN " + CATALOG + "." + ADLS_SCHEMA + " LIKE 't_doc*'").show()

# COMMAND ----------

# MAGIC %md
# MAGIC #### SME Evaluation table

# COMMAND ----------

# ---------------------------------------------------------------------------
# t_sme_evaluations: SME quality ratings for RAG assistant responses
# Written by the Streamlit app when an evaluator submits a response rating.
# One row per response (upsert on RESPONSE_ID — re-evaluations overwrite).
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_sme_evaluations (
        RESPONSE_ID      STRING         COMMENT 'UUID4 assigned to the assistant response at generation time',
        SESSION_ID       STRING         COMMENT 'UUID4 of the browser session that submitted the evaluation',
        QUALITY_RATING   TINYINT        COMMENT 'Likert 1-5: 1=Poor, 2=Below Avg, 3=Average, 4=Good, 5=Excellent',
        IS_RELEVANT      BOOLEAN        COMMENT 'Was the response relevant to the question?',
        IS_ACCURATE      BOOLEAN        COMMENT 'Was the response factually accurate per the source documents?',
        NOTES            STRING         COMMENT 'Freetext SME comments',
        USER_QUERY       STRING         COMMENT 'The original user question submitted to the pipeline',
        MODEL_NM            STRING         COMMENT 'LLM model name that generated the response',
        RETRIEVAL_MODE      STRING         COMMENT 'Retrieval strategy used: rrf or standard',
        PROMPT_VERSION_ID   STRING         COMMENT 'FK to t_prompt_versions.VERSION_ID — prompt config active at response time',
        CONFIG_VERSION_ID   STRING         COMMENT 'FK to t_app_config.CONFIG_ID — system config active at response time',
        CRET_DT             DATE           COMMENT 'Partition key — date the evaluation was submitted',
        AZURE_LOAD_DTTM     TIMESTAMP_NTZ  COMMENT 'Timestamp when the evaluation row was written'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_sme_evaluations'
    COMMENT 'SME quality evaluations of RAG assistant responses — one row per response'
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_sme_evaluations")

# COMMAND ----------

# MAGIC %md

# COMMAND ----------

# ---------------------------------------------------------------------------
# t_prompt_versions: versioned prompt configurations per project
# One row per prompt version. App loads latest active version on startup.
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_prompt_versions (
        VERSION_ID         STRING         COMMENT 'UUID4 unique identifier for this prompt version',
        PROJECT_NM         STRING         COMMENT 'Project this prompt belongs to',
        VERSION_NUM        INT            COMMENT 'Sequential version number within the project (1, 2, 3...)',
        SYSTEM_PROMPT      STRING         COMMENT 'The system prompt template text',
        USER_PROMPT_TMPL   STRING         COMMENT 'The user prompt template (with {{user_question}} and {{retrieved_context}} placeholders)',
        MODEL_NM           STRING         COMMENT 'Target model name for this prompt config',
        DESCRIPTION        STRING         COMMENT 'Human-readable description of what changed in this version',
        EFFECTIVE_DT       TIMESTAMP_NTZ  COMMENT 'When this version became active — used for trend annotation',
        CREATED_BY         STRING         COMMENT 'Who created this version',
        CRET_DT            DATE           COMMENT 'Partition key — date created'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_prompt_versions'
    COMMENT 'Versioned prompt configurations per project — linked to evaluations via PROMPT_VERSION_ID'
    TBLPROPERTIES (
        'delta.enableChangeDataFeed' = 'true'
    )
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_prompt_versions")

# COMMAND ----------

# ---------------------------------------------------------------------------
# t_app_config: versioned runtime settings that affect AI response quality
# One row per config version. App loads latest active version on startup.
# ---------------------------------------------------------------------------
spark.sql("""
    CREATE TABLE IF NOT EXISTS {catalog}.{schema}.t_app_config (
        CONFIG_ID        STRING         COMMENT 'UUID4 unique identifier for this config version',
        PROJECT_NM       STRING         COMMENT 'Project identifier — labor_relations | system_safety',
        VERSION_NUM      INT            COMMENT 'Sequential version number within the project (1, 2, 3...)',
        MODEL_NM         STRING         COMMENT 'LLM model name, e.g. gpt-5, claude-opus-4-5',
        TEMPERATURE      DOUBLE         COMMENT 'Sampling temperature (0.0-2.0)',
        MAX_TOKENS       INT            COMMENT 'Max completion tokens',
        REASONING_LEVEL  STRING         COMMENT 'Reasoning effort for o-series models: low | medium | high | NULL',
        RETRIEVAL_MODE   STRING         COMMENT 'Retrieval strategy: rrf | standard',
        TOP_K            INT            COMMENT 'Number of chunks returned by retriever',
        CHUNK_SIZE       INT            COMMENT 'Token size per chunk at index time',
        CHUNK_OVERLAP    INT            COMMENT 'Token overlap between chunks',
        EMBEDDING_MODEL  STRING         COMMENT 'Embedding model name used for vector search',
        DESCRIPTION      STRING         COMMENT 'Human-readable summary of what changed in this version',
        EFFECTIVE_DT     TIMESTAMP_NTZ  COMMENT 'When this config became active',
        CREATED_BY       STRING         COMMENT 'Who created this version',
        CRET_DT          DATE           COMMENT 'Partition key — date created'
    )
    USING delta
    PARTITIONED BY (CRET_DT)
    LOCATION '{delta_base}/t_app_config'
    COMMENT 'Versioned runtime configuration for RAG apps — one row per config change'
    TBLPROPERTIES (
        'delta.enableChangeDataFeed' = 'true'
    )
""".format(catalog=CATALOG, schema=ADLS_SCHEMA, delta_base=DELTA_BASE))
print("OK: " + CATALOG + "." + ADLS_SCHEMA + ".t_app_config")

# COMMAND ----------

# MAGIC %md
# MAGIC #### Verify all tables exist

# COMMAND ----------

spark.sql("SHOW TABLES IN " + CATALOG + "." + ADLS_SCHEMA + " LIKE 't_*'").show()