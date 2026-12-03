FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY serving/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Le contexte de build est la racine du dépôt : on copie le contrat partagé + le service
COPY contracts/ ./contracts/
COPY serving/ ./serving/

# Utilisateur non-root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "serving.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
