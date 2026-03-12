# Punto de entrada de la API
# Valentin Moreno Vasquez - Ingeniero Biomedico, Especialista en IA

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

from app.pipeline import extraer_entidades, procesar_y_guardar, BERT_DISPONIBLE, SPACY_DISPONIBLE

app = FastAPI(
    title="Clinical NLP Pipeline",
    description="Extrae entidades medicas de notas clinicas en texto libre.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class NotaClinica(BaseModel):
    texto: str
    nota_id: Optional[str] = None


@app.get("/")
def raiz():
    return {"mensaje": "Clinical NLP Pipeline activo", "docs": "/docs"}


@app.get("/health")
def health_check():
    if BERT_DISPONIBLE:
        metodo = "bert"
    elif SPACY_DISPONIBLE:
        metodo = "spacy"
    else:
        metodo = "regex"
    return {"status": "ok", "metodo_activo": metodo}


@app.post("/extraer")
def extraer(nota: NotaClinica, guardar: bool = False):
    """
    Recibe una nota clinica y retorna las entidades medicas encontradas.
    Parametro opcional: guardar=true para persistir en JSON y CSV.
    """
    try:
        resultado = extraer_entidades(nota.texto, nota.nota_id)
        if guardar:
            from app.pipeline import guardar_json, guardar_csv
            guardar_json([resultado])
            guardar_csv([resultado])
        return resultado
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extraer/lote")
def extraer_lote(notas: List[NotaClinica], guardar: bool = True):
    """
    Procesa multiples notas clinicas en una sola peticion.
    Por defecto guarda los resultados en JSON y CSV automaticamente.
    """
    try:
        lista = [{"texto": n.texto, "nota_id": n.nota_id} for n in notas]
        return procesar_y_guardar(lista, guardar=guardar)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))