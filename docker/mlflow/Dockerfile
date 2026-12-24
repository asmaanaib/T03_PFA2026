FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false

RUN pip install --no-cache-dir mlflow==3.18.0

WORKDIR /mlflow
EXPOSE 5000

# Backend SQLite + artefacts servis par le serveur (l'API n'accède pas au disque directement).
# --allowed-hosts : MLflow 3 refuse les en-têtes Host inconnus ; on autorise le nom du conteneur.
CMD ["mlflow", "server", \
     "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/data/mlflow.db", \
     "--artifacts-destination", "/mlflow/data/artifacts", \
     "--serve-artifacts", "--workers", "1", \
     "--allowed-hosts", "mlflow-server,mlflow-server:5000,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000"]
