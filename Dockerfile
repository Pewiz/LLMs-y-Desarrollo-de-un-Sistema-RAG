FROM python:3.13-slim

WORKDIR /app
RUN pip install --no-cache-dir numpy fastapi uvicorn
COPY app/ app/

EXPOSE 8000
# Al iniciar se crea el índice y después se levanta la API
CMD ["sh", "-c", "python app/rag.py && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
