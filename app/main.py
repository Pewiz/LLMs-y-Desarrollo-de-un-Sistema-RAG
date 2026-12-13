"""API del sistema RAG. Se levanta con: uvicorn app.main:app --port 8000"""
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import rag

app = FastAPI(title='Asistente RAG sobre SQuAD 2.0')


class Consulta(BaseModel):
    model_config = {'str_strip_whitespace': True}  # quita los espacios antes de validar el largo

    pregunta: str = Field(min_length=1, max_length=500)
    k: int = Field(default=3, ge=1, le=10)


@app.get('/')
def interfaz():
    return FileResponse('app/index.html')


@app.get('/estado')
def estado():
    """Informa si Ollama responde y si el índice existe."""
    try:
        rag.ollama('/api/version')
        ollama_activo = True
    except OSError:
        ollama_activo = False
    return {'modelo': 'llama3.2:3b', 'embeddings': 'nomic-embed-text', 'ollama': ollama_activo,
            'indice': os.path.exists('data/indice/fragmentos.json')}


@app.post('/consulta')
def consulta(datos: Consulta):
    """Responde una pregunta con sus referencias y los fragmentos recuperados."""
    try:
        return rag.responder(datos.pregunta, datos.k)
    except FileNotFoundError:
        raise HTTPException(503, 'El índice no existe. Ejecuta: python app/rag.py')
    except OSError as e:
        raise HTTPException(503, f'Ollama no responde: {e}')
