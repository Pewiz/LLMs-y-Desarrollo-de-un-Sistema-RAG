# Experimentación con LLMs y Desarrollo de un Sistema RAG

Proyecto RA II | Electivo Profesional: Deep Learning | Prof. Joel Torres Carrasco

**Integrantes:** Felipe Castro y David Osorio

Asistente que responde preguntas sobre un conjunto de documentos (subconjunto de SQuAD 2.0, en inglés), cita el fragmento de donde sacó la respuesta y no responde cuando la información no está. Todo corre en local con Ollama.

El desarrollo completo y los resultados están en `Proyecto.ipynb`. El código del sistema está en `app/`.

## Ejecutar con Docker

```
docker compose up --build
```

La primera vez descarga los modelos (unos 2,3 GB). Después se abre http://localhost:8000.

## Ejecutar en local

Se necesita [Ollama](https://ollama.com) y Python 3.11 o superior.

```
ollama pull llama3.2:3b
ollama pull nomic-embed-text
pip install -r requirements.txt
python app/rag.py
uvicorn app.main:app --port 8000
```

`python app/rag.py` crea el índice. Hay que ejecutarlo de nuevo si se cambian los documentos de `data/corpus.json`.

## Uso

En http://localhost:8000 se escribe una pregunta en inglés. La página muestra la respuesta y los fragmentos recuperados; los que la respuesta cita aparecen en verde.

Para ejecutar el notebook también se necesitan los modelos `gemma3:1b` y `phi4-mini`.

## Limitaciones

- Todo está en inglés y el corpus es chico (40 párrafos).
- El modelo a veces no responde aunque la información esté en los documentos.
- La API es para uso local: no tiene autenticación.
