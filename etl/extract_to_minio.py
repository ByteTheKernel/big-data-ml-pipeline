"""
extract_to_minio.py
────────────────────────────────────────────
Полная выгрузка таблиц из PostgreSQL в MinIO (S3).
Формат: Parquet с партиционированием по дате.

Запуск:
    python extract_to_minio.py [--table TABLE] [--format parquet|csv]
"""

import os
import io
import logging
import argparse
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import create_engine, text
from minio import Minio
from minio.error import S3Error

# ─── Логирование ──────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ─── Конфиг из переменных окружения ───────────
PG_HOST     = os.getenv("POSTGRES_HOST",     "localhost")
PG_PORT     = os.getenv("POSTGRES_PORT",     "5432")
PG_DB       = os.getenv("POSTGRES_DB",       "oildb")
PG_USER     = os.getenv("POSTGRES_USER",     "postgres")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")

MINIO_ENDPOINT   = os.getenv("MINIO_ENDPOINT",   "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY",  "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY",  "minioadmin")
MINIO_BUCKET     = os.getenv("MINIO_BUCKET",      "oil-pipeline")

# Какие таблицы выгружать и как партиционировать
TABLES_CONFIG = {
    "production": {
        "query": "SELECT * FROM production ORDER BY date",
        "partition_col": "date",
        "date_col": "date",
    },
    "well_telemetry": {
        "query": "SELECT * FROM well_telemetry ORDER BY timestamp",
        "partition_col": "timestamp",
        "date_col": "timestamp",
    },
    "pump_sensors": {
        "query": "SELECT * FROM pump_sensors ORDER BY timestamp",
        "partition_col": "timestamp",
        "date_col": "timestamp",
    },
    "deliveries": {
        "query": "SELECT * FROM deliveries ORDER BY date",
        "partition_col": "date",
        "date_col": "date",
    },
    "wells": {
        "query": "SELECT * FROM wells",
        "partition_col": None,
        "date_col": None,
    },
    "pumps": {
        "query": "SELECT * FROM pumps",
        "partition_col": None,
        "date_col": None,
    },
    "pump_failures": {
        "query": "SELECT * FROM pump_failures",
        "partition_col": None,
        "date_col": None,
    },
    "drivers": {
        "query": "SELECT * FROM drivers",
        "partition_col": None,
        "date_col": None,
    },
    "vehicles": {
        "query": "SELECT * FROM vehicles",
        "partition_col": None,
        "date_col": None,
    },
}


def get_pg_engine():
    url = f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DB}"
    return create_engine(url)


def get_minio_client():
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )


def ensure_bucket(client: Minio, bucket: str):
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
        log.info(f"Bucket '{bucket}' created")


def df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    """Конвертирует DataFrame в байты Parquet."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    return buf.getvalue()


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Конвертирует DataFrame в байты CSV."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def upload_to_minio(
    client: Minio,
    bucket: str,
    object_name: str,
    data: bytes,
    content_type: str,
):
    buf = io.BytesIO(data)
    client.put_object(
        bucket_name=bucket,
        object_name=object_name,
        data=buf,
        length=len(data),
        content_type=content_type,
    )
    log.info(f"Uploaded: s3://{bucket}/{object_name} ({len(data):,} bytes)")


def extract_table(
    engine,
    minio_client: Minio,
    table_name: str,
    config: dict,
    fmt: str = "parquet",
    run_ts: str = None,
):
    """Читает таблицу из PostgreSQL и загружает в MinIO."""
    log.info(f"→ Extracting table: {table_name}")

    df = pd.read_sql(config["query"], engine)
    if df.empty:
        log.warning(f"  Table {table_name} is empty, skipping")
        return 0

    log.info(f"  Loaded {len(df):,} rows from {table_name}")

    run_ts = run_ts or datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    base_prefix = f"raw/{table_name}"

    if config["partition_col"] is None:
        # Справочники — без партиционирования
        data = df_to_parquet_bytes(df) if fmt == "parquet" else df_to_csv_bytes(df)
        ext = "parquet" if fmt == "parquet" else "csv"
        content_type = "application/octet-stream" if fmt == "parquet" else "text/csv"
        object_name = f"{base_prefix}/full/{run_ts}.{ext}"
        upload_to_minio(minio_client, MINIO_BUCKET, object_name, data, content_type)
        return len(df)

    # Партиционируем по дате
    date_col = config["date_col"]
    df[date_col] = pd.to_datetime(df[date_col])
    df["_partition_date"] = df[date_col].dt.date

    total = 0
    for part_date, group in df.drop(columns=["_partition_date"]).groupby(
        df["_partition_date"]
    ):
        year  = part_date.year
        month = part_date.month
        day   = part_date.day
        data  = df_to_parquet_bytes(group) if fmt == "parquet" else df_to_csv_bytes(group)
        ext   = "parquet" if fmt == "parquet" else "csv"
        content_type = "application/octet-stream" if fmt == "parquet" else "text/csv"
        object_name = (
            f"{base_prefix}/year={year}/month={month:02d}/day={day:02d}/{run_ts}.{ext}"
        )
        upload_to_minio(minio_client, MINIO_BUCKET, object_name, data, content_type)
        total += len(group)

    log.info(f"  {table_name}: {total:,} rows uploaded in partitioned format")
    return total


def update_watermark(engine, table_name: str):
    """Обновляет отметку последней загрузки."""
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO etl_watermarks (table_name, last_loaded, updated_at)
                VALUES (:t, NOW(), NOW())
                ON CONFLICT (table_name)
                DO UPDATE SET last_loaded = NOW(), updated_at = NOW()
                """
            ),
            {"t": table_name},
        )


def main():
    parser = argparse.ArgumentParser(description="Extract data from PostgreSQL to MinIO")
    parser.add_argument("--table", default="all", help="Table name or 'all'")
    parser.add_argument("--format", default="parquet", choices=["parquet", "csv"])
    args = parser.parse_args()

    engine       = get_pg_engine()
    minio_client = get_minio_client()
    ensure_bucket(minio_client, MINIO_BUCKET)

    run_ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    tables = (
        TABLES_CONFIG
        if args.table == "all"
        else {args.table: TABLES_CONFIG[args.table]}
    )

    total_rows = 0
    for tname, cfg in tables.items():
        try:
            rows = extract_table(engine, minio_client, tname, cfg, args.format, run_ts)
            total_rows += rows
            update_watermark(engine, tname)
        except Exception as e:
            log.error(f"Failed to extract {tname}: {e}")

    log.info(f"✓ Done. Total rows extracted: {total_rows:,}")


if __name__ == "__main__":
    main()
