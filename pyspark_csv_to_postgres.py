#!/usr/bin/env python3
"""
PySpark job: Load CSV files into PostgreSQL in parallel.

Highlights
- Reads many CSV files (glob supported) into a single DataFrame
- Optional schema via DDL (e.g., "id INT, name STRING, created_at TIMESTAMP")
- Parallel write driven by DataFrame partitions (set via --num-partitions)
- Batched inserts to reduce round-trips (--batch-size)
- Safe defaults; minimal assumptions

Example
spark-submit \
  --packages org.postgresql:postgresql:42.7.4 \
  /workspace/pyspark_csv_to_postgres.py \
  --input "/data/csv/*.csv" \
  --url "jdbc:postgresql://db.example.com:5432/mydb?reWriteBatchedInserts=true" \
  --table "public.my_table" \
  --user myuser \
  --password-env PGPASSWORD \
  --mode append \
  --num-partitions 8 \
  --batch-size 10000
"""

import argparse
import os
import sys
from typing import Optional

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType


def build_spark(app_name: str, shuffle_partitions: Optional[int]) -> SparkSession:
    builder = (
        SparkSession.builder.appName(app_name)
        # The driver will also be provided by --packages; keeping here for convenience
        .config("spark.jars.packages", "org.postgresql:postgresql:42.7.4")
    )
    if shuffle_partitions and shuffle_partitions > 0:
        builder = builder.config("spark.sql.shuffle.partitions", str(shuffle_partitions))
    spark = builder.getOrCreate()
    return spark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load CSV files into PostgreSQL with PySpark")
    parser.add_argument("--input", required=True, help="Input path or glob for CSV files (e.g. /data/csv/*.csv)")
    parser.add_argument("--url", required=True, help="JDBC URL, e.g. jdbc:postgresql://host:5432/db?reWriteBatchedInserts=true")
    parser.add_argument("--table", required=True, help="Destination table (optionally qualified), e.g. public.my_table")
    parser.add_argument("--user", required=True, help="Database user")
    group_pw = parser.add_mutually_exclusive_group(required=False)
    group_pw.add_argument("--password", help="Database password (avoid in CLI history; prefer --password-env)")
    group_pw.add_argument(
        "--password-env",
        help="Environment variable name containing the database password (e.g., PGPASSWORD)",
    )
    parser.add_argument(
        "--mode",
        choices=["append", "overwrite", "error", "ignore"],
        default="append",
        help="Write mode for the JDBC sink",
    )
    parser.add_argument("--truncate", action="store_true", help="Use TRUNCATE when mode=overwrite (if supported)")

    # CSV read options
    parser.add_argument("--header", type=str, default="true", help="CSV has header row (true/false)")
    parser.add_argument("--delimiter", default=",", help="CSV delimiter, default ,")
    parser.add_argument("--quote", default='"', help='CSV quote character, default "')
    parser.add_argument("--escape", default='"', help='CSV escape character, default "')
    parser.add_argument("--multiline", type=str, default="false", help="Enable multiline CSV parsing (true/false)")
    parser.add_argument(
        "--infer-schema",
        type=str,
        default="true",
        help="Infer schema when no schema is provided (true/false)",
    )
    parser.add_argument(
        "--schema-ddl",
        default=None,
        help="Optional schema in Spark DDL, e.g. 'id INT, name STRING, created_at TIMESTAMP'",
    )

    # Parallelism and batching
    parser.add_argument(
        "--num-partitions",
        type=int,
        default=0,
        help="Repartition the DataFrame before writing (0 keeps Spark's default)",
    )
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=0,
        help="Override spark.sql.shuffle.partitions (0 keeps Spark's default)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10000,
        help="JDBC batch size (rows per round-trip)",
    )

    return parser.parse_args()


def resolve_password(args: argparse.Namespace) -> Optional[str]:
    if args.password:
        return args.password
    if args.password_env:
        return os.environ.get(args.password_env)
    return None


def read_csv(
    spark: SparkSession,
    input_path: str,
    schema_ddl: Optional[str],
    header: str,
    delimiter: str,
    quote: str,
    escape: str,
    multiline: str,
    infer_schema: str,
) -> DataFrame:
    reader = (
        spark.read
        .option("header", header)
        .option("delimiter", delimiter)
        .option("quote", quote)
        .option("escape", escape)
        .option("multiLine", multiline)
    )
    if schema_ddl:
        schema = StructType.fromDDL(schema_ddl)
        reader = reader.schema(schema)
    else:
        reader = reader.option("inferSchema", infer_schema)
    df = reader.csv(input_path)
    return df


def write_to_postgres(
    df: DataFrame,
    url: str,
    table: str,
    user: str,
    password: Optional[str],
    mode: str,
    batch_size: int,
    truncate: bool,
) -> None:
    writer = (
        df.write
        .format("jdbc")
        .option("url", url)
        .option("dbtable", table)
        .option("user", user)
        .option("driver", "org.postgresql.Driver")
        .option("batchsize", str(batch_size))
    )
    if password is not None:
        writer = writer.option("password", password)
    if mode == "overwrite" and truncate:
        writer = writer.option("truncate", "true")
    writer.mode(mode).save()


def main() -> int:
    args = parse_args()
    password = resolve_password(args)
    if password is None:
        print("ERROR: No database password provided (use --password or --password-env)", file=sys.stderr)
        return 2

    spark = build_spark(app_name="CSV to PostgreSQL Loader", shuffle_partitions=args.shuffle_partitions)
    try:
        df = read_csv(
            spark=spark,
            input_path=args.input,
            schema_ddl=args.schema_ddl,
            header=args.header,
            delimiter=args.delimiter,
            quote=args.quote,
            escape=args.escape,
            multiline=args.multiline,
            infer_schema=args.infer_schema,
        )

        if args.num_partitions and args.num_partitions > 0:
            df = df.repartition(args.num_partitions)

        write_to_postgres(
            df=df,
            url=args.url,
            table=args.table,
            user=args.user,
            password=password,
            mode=args.mode,
            batch_size=args.batch_size,
            truncate=args.truncate,
        )
        print("Completed: CSV files loaded into PostgreSQL table:", args.table)
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())

