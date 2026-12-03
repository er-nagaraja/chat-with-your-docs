import os
import sys
import psycopg


def ensure_mlflow_database(admin_dsn: str, db_name: str) -> None:
    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (db_name,)
        ).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{db_name}"')


def main() -> None:
    pg_host = os.getenv("POSTGRES_HOST", "postgres")
    pg_port = os.getenv("POSTGRES_PORT", "5432")
    pg_user = os.getenv("POSTGRES_USER", "chatdocs")
    pg_pass = os.getenv("POSTGRES_PASSWORD", "chatdocs")
    admin_db = os.getenv("POSTGRES_DB", "chatdocs")
    mlflow_db = os.getenv("MLFLOW_DB", "mlflow")
    artifact_root = os.getenv("MLFLOW_ARTIFACT_ROOT", "/mlflow/artifacts")
    allowed_hosts = os.getenv(
        "MLFLOW_ALLOWED_HOSTS",
        "localhost:*,127.0.0.1:*,mlflow:*,chat-docs-mlflow:*",
    )

    admin_dsn = f"postgresql://{pg_user}:{pg_pass}@{pg_host}:{pg_port}/{admin_db}"
    ensure_mlflow_database(admin_dsn, mlflow_db)

    backend_uri = f"postgresql+psycopg://{pg_user}:{pg_pass}@{pg_host}:{pg_port}/{mlflow_db}"
    os.execvp(
        "mlflow",
        [
            "mlflow",
            "server",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
            "--backend-store-uri",
            backend_uri,
            "--default-artifact-root",
            artifact_root,
            "--allowed-hosts",
            allowed_hosts,
        ],
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"MLflow startup error: {exc}", file=sys.stderr)
        sys.exit(1)
