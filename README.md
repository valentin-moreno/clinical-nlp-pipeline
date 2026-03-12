# Clinical NLP Pipeline 🏥

**Valentín Moreno Vásquez** · Biomedical Engineer · AI Specialist

---

## ¿Qué hace este proyecto? / What does this do?

**ES:** Pipeline de NLP que extrae entidades médicas de notas clínicas en texto libre (español e inglés). Identifica enfermedades, medicamentos, síntomas, procedimientos, anatomía y valores de laboratorio — y los expone a través de una API REST.

**EN:** An NLP pipeline that extracts medical entities from unstructured clinical notes (Spanish & English). It identifies diseases, medications, symptoms, procedures, anatomy references, and lab values — all served through a REST API.

---

## Entidades detectadas / Detected entities

| Tipo / Type     | Ejemplos / Examples                              |
|-----------------|--------------------------------------------------|
| `ENFERMEDAD`    | diabetes mellitus, hipertensión, EPOC, stroke    |
| `MEDICAMENTO`   | metformina, heparina, furosemida, azitromicina   |
| `SINTOMA`       | disnea, taquicardia, edema, fiebre               |
| `PROCEDIMIENTO` | ECG, TAC, hemograma, biopsia                     |
| `ANATOMIA`      | corazón, pulmón, riñón, aorta                    |
| `VALOR_LAB`     | PA: 140/90, SpO2: 95%, glucosa: 210              |

---

## Stack

- **Python 3.10+**
- **FastAPI** — API REST
- **scispaCy** *(opcional)* — modelo NLP biomédico
- **Regex** — fallback robusto sin dependencias pesadas
- **Pytest** — tests

---

## Cómo correrlo / How to run it

```bash
# 1. Clonar el repositorio
git clone https://github.com/valentin-moreno/clinical-nlp-pipeline.git
cd clinical-nlp-pipeline

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Levantar la API
uvicorn app.main:app --reload

# 4. Abrir la documentacion interactiva
# http://localhost:8000/docs
```

---

## Ejemplo de uso / Usage example

```bash
curl -X POST "http://localhost:8000/extraer" \
  -H "Content-Type: application/json" \
  -d '{
    "nota_id": "nota_001",
    "texto": "Paciente con diabetes mellitus tipo 2. PA: 160/95. Se inicia metformina y furosemida."
  }'
```

**Respuesta / Response:**
```json
{
  "nota_id": "nota_001",
  "texto_original": "Paciente con diabetes mellitus tipo 2...",
  "entidades": [
    {"texto": "diabetes mellitus tipo 2", "tipo": "ENFERMEDAD", "inicio": 13, "fin": 36},
    {"texto": "PA: 160/95",              "tipo": "VALOR_LAB",   "inicio": 38, "fin": 48},
    {"texto": "metformina",              "tipo": "MEDICAMENTO", "inicio": 62, "fin": 72},
    {"texto": "furosemida",              "tipo": "MEDICAMENTO", "inicio": 75, "fin": 85}
  ],
  "resumen": {
    "ENFERMEDAD": 1,
    "VALOR_LAB": 1,
    "MEDICAMENTO": 2
  }
}
```

---

## Correr los tests / Run tests

```bash
pytest tests/
```

---

## Roadmap

- [ ] Integrar modelo `Bio_ClinicalBERT` de HuggingFace para mayor precisión
- [ ] Añadir soporte para anonimización de datos (de-identification)
- [ ] Exportar resultados a formato FHIR
- [ ] Deploy en HuggingFace Spaces

---

## Autor / Author

**Valentín Moreno Vásquez**
Biomedical Engineer · AI Specialist
[LinkedIn](#) · [GitHub](#)
