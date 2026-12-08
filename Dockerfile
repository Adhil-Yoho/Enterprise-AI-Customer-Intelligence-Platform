FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-docker.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt

# Install the English spaCy model required by skill_extraction.
RUN python -m spacy download en_core_web_sm && \
    python -c "import spacy; spacy.load('en_core_web_sm'); print('spaCy model verified successfully')"

COPY src/ ./src/
COPY frontend/ ./frontend/

RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
