#!/usr/bin/env python3
"""
PySpark CSV -> PostgreSQL loader (parallelized)

Features:
- Reads one or many CSV files (wildcards and comma-separated paths supported)
- Optional schema inference and common CSV options
- Column name sanitization (lowercase, spaces -> underscores)
- Repartitioning for parallelism and balanced load
- Parallel JDBC writes with configurable numPartitions and batch size
- Secure password handling via env var or file (or direct flag)
- Supports overwrite/append modes and optional table DDL options

Run with spark-submit (recommended):

  spark-submit \
    --packages org.postgresql:postgresql:42.7.4 \
    /workspace/pyspark_csv_to_postgres.py \
    --input "/data/csvs/*.csv" \
    --jdbc-url "jdbc:postgresql://db.example.com:5432/analytics?reWriteBatchedInserts=true" \
    --dbtable public.my_table \
    --user myuser \
    --password-env PGPASSWORD \
    --mode append \
    --repartition 16 \
    --jdbc-num-partitions 16 \
    --batch-size 5000

Notes:
- Add `reWriteBatchedInserts=true` to the JDBC URL for faster batched inserts.
- For overwrite, optionally add `--truncate` to avoid DROP/CREATE and keep indexes.
- If your cluster lacks the Postgres JDBC driver, keep the --packages flag.
"""

import argparse
import os
import sys
from typing import List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load CSV files into PostgreSQL using PySpark with parallel writes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Input path(s) for CSV files. Support globs and comma-separated list, "
            "e.g. '/path/*.csv,/other/path/file.csv'"
        ),
    )
    parser.add_argument("--delimiter", default=",", help="CSV field delimiter")
    parser.add_argument("--header", action="store_true", help="CSV has header row")
    parser.add_argument(
        "--infer-schema", action="store_true", help="Infer schema from data"
    )
    parser.add_argument(
        "--null-value",
        default=None,
        help="String in CSV that should be interpreted as NULL",
    )
    parser.add_argument("--quote", default="\"", help="CSV quote character")
    parser.add_argument("--escape", default="\\", help="CSV escape character")
    parser.add_argument(
        "--bad-records-path",
        default=None,
        help="Path to write malformed records (enables PERMISSIVE mode)",
    )
    parser.add_argument(
        "--multiline", action="store_true", help="Parse CSV fields that span multiple lines"
    )

    # Transformations
    parser.add_argument(
        "--sanitize-column-names",
        action="store_true",
        help="Lowercase and replace spaces with underscores in column names",
    )

    # Spark partitioning
    parser.add_argument(
        "--repartition",
        type=int,
        default=0,
        help=(
            "Repartition the DataFrame to this many partitions before write. "
            "Use to control parallelism of the JDBC writer."
        ),
    )
    parser.add_argument(
        "--repartition-col",
        default=None,
        help=(
            "Optional column name(s) to partition by (comma-separated). "
            "Improves data distribution for parallel writes."
        ),
    )
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=200,
        help="Value for spark.sql.shuffle.partitions",
    )

    # JDBC / Postgres
    parser.add_argument("--jdbc-url", required=True, help="JDBC URL to PostgreSQL")
    parser.add_argument("--dbtable", required=True, help="Target table (schema.table)")
    parser.add_argument("--user", required=True, help="Database username")
    pw_group = parser.add_mutually_exclusive_group()
    pw_group.add_argument(
        "--password",
        default=None,
        help="Database password (discouraged: prefer env or file)",
    )
    pw_group.add_argument(
        "--password-env",
        default=None,
        help="Name of env var that holds the database password (e.g. PGPASSWORD)",
    )
    pw_group.add_argument(
        "--password-file",
        default=None,
        help="Path to a file containing the database password (first line)",
    )
    parser.add_argument(
        "--jdbc-num-partitions",
        type=int,
        default=0,
        help=(
            "Number of concurrent JDBC writers. If 0, Spark will use the DataFrame's "
            "current number of partitions."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5000,
        help="Number of rows per JDBC batch (larger is usually faster)",
    )
    parser.add_argument(
        "--isolation-level",
        default=None,
        help=(
            "Transaction isolation level for JDBC writes (e.g. NONE, READ_COMMITTED). "
            "If unset, use driver default."
        ),
    )
    parser.add_argument(
        "--mode",
        default="append",
        choices=["append", "overwrite", "error", "errorifexists", "ignore"],
        help="Save mode",
    )
    parser.add_argument(
        "--truncate",
        action="store_true",
        help="When using overwrite mode, TRUNCATE instead of DROP/CREATE",
    )
    parser.add_argument(
        "--create-table-options",
        default=None,
        help=(
            "JDBC createTableOptions string (e.g. 'TABLESPACE ts, WITH (FILLFACTOR=90)')"
        ),
    )
    parser.add_argument(
        "--create-table-column-types",
        default=None,
        help=(
            "JDBC createTableColumnTypes string to control column DDL (e.g. 'id BIGINT, name TEXT')"
        ),
    )

    # Diagnostics
    parser.add_argument(
        "--show-schema", action="store_true", help="Print inferred schema before write"
    )
    parser.add_argument(
        "--sample-show",
        type=int,
        default=0,
        help="Show N sample rows before write (0 to disable)",
    )

    return parser.parse_args()


def _read_password(args: argparse.Namespace) -> Optional[str]:
    if args.password:
        return args.password
    if args.password_env:
        return os.environ.get(args.password_env)
    if args.password_file:
        path = args.password_file
        with open(path, "r", encoding="utf-8") as fh:
            return fh.readline().rstrip("\n")
    return None


def _build_spark(app_name: str):
    # Import inside function to allow --help without pyspark installed
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.appName(app_name)
        # Having the driver here helps on local; in clusters prefer --packages
        .config("spark.jars.packages", "org.postgresql:postgresql:42.7.4")
    )
    spark = builder.getOrCreate()
    return spark


def _sanitize_column_names(columns: List[str]) -> List[str]:
    sanitized = []
    for col in columns:
        new_name = col.strip().lower().replace(" ", "_")
        sanitized.append(new_name)
    return sanitized


def _read_csvs(spark, args: argparse.Namespace):
    # Import inside function to delay pyspark load
    from pyspark.sql import functions as F  # noqa: F401  # might be used in transforms later

    reader = spark.read.format("csv")
    reader = reader.option("header", str(args.header).lower())
    reader = reader.option("inferSchema", str(args.infer_schema).lower())
    reader = reader.option("delimiter", args.delimiter)
    reader = reader.option("quote", args.quote)
    reader = reader.option("escape", args.escape)
    reader = reader.option("mode", "PERMISSIVE")
    reader = reader.option("multiLine", str(args.multiline).lower())
    if args.null_value is not None:
        reader = reader.option("nullValue", args.null_value)
    if args.bad_records_path:
        reader = reader.option("badRecordsPath", args.bad_records_path)

    inputs = [p.strip() for p in args.input.split(",") if p.strip()]
    df = reader.load(inputs)
    if args.sanitize_column_names:
        df = df.toDF(*_sanitize_column_names(df.columns))
    return df


def _maybe_repartition(df, args: argparse.Namespace):
    if args.repartition and args.repartition > 0:
        if args.repartition_col:
            from pyspark.sql import functions as F

            cols = [c.strip() for c in args.repartition_col.split(",") if c.strip()]
            df = df.repartition(int(args.repartition), *[F.col(c) for c in cols])
        else:
            df = df.repartition(int(args.repartition))
    return df


def _write_jdbc(df, args: argparse.Namespace, password: str) -> None:
    writer = (
        df.write.format("jdbc")
        .option("url", args.jdbc_url)
        .option("dbtable", args.dbtable)
        .option("driver", "org.postgresql.Driver")
        .option("user", args.user)
        .option("password", password)
        .option("batchsize", str(args.batch_size))
    )

    if args.jdbc_num_partitions and args.jdbc_num_partitions > 0:
        writer = writer.option("numPartitions", str(args.jdbc_num_partitions))

    if args.isolation_level:
        writer = writer.option("isolationLevel", args.isolation_level)

    if args.create_table_options:
        writer = writer.option("createTableOptions", args.create_table_options)
    if args.create_table_column_types:
        writer = writer.option("createTableColumnTypes", args.create_table_column_types)

    mode = args.mode
    if mode == "error":
        mode = "errorifexists"

    if mode == "overwrite" and args.truncate:
        writer = writer.option("truncate", "true")

    writer.mode(mode).save()


def main() -> int:
    args = parse_args()

    password = _read_password(args)
    if not password:
        print(
            "ERROR: Database password not provided. Use --password, --password-env, or --password-file.",
            file=sys.stderr,
        )
        return 2

    spark = _build_spark("CSV to Postgres (Parallel)")
    try:
        # Tuning knobs
        if args.shuffle_partitions and args.shuffle_partitions > 0:
            spark.conf.set(
                "spark.sql.shuffle.partitions", str(int(args.shuffle_partitions))
            )

        df = _read_csvs(spark, args)

        if args.show_schema:
            df.printSchema()
        if args.sample_show and args.sample_show > 0:
            df.show(args.sample_show, truncate=False)

        df = _maybe_repartition(df, args)

        # If user did not specify jdbc-num-partitions, allow writer to use DF partitions
        if not args.jdbc_num_partitions or args.jdbc_num_partitions <= 0:
            # No-op; writer will parallelize by current DF partitions
            pass

        _write_jdbc(df, args, password)
        return 0

    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())

