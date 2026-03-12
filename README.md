# 🏥 Clinical NLP Pipeline

Pipeline de **Procesamiento de Lenguaje Natural clínico** que extrae entidades médicas de notas clínicas en texto libre en español e inglés.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Pytest](https://img.shields.io/badge/Tests-12%20passed-brightgreen?logo=pytest)

---

## 🎯 ¿Qué hace?

Extrae automáticamente entidades médicas de notas clínicas:

| Entidad | Ejemplos |
|---------|---------|
| `ENFERMEDAD` | diabetes mellitus, insuficiencia cardiaca, EPOC |
| `MEDICAMENTO` | metformina, heparina, atorvastatina |
| `SINTOMA` | disnea, taquicardia, dolor toracico |
| `PROCEDIMIENTO` | ECG, TAC, hemograma, angioplastia |
| `ANATOMIA` | corazon, pulmon, rinon, cerebro |
| `VALOR_LAB` | PA: 140/90, glucosa: 210, SpO2: 95% |

---

## 🧠 Arquitectura — 3 capas en cascada

```
Texto de nota clinica
        ↓
┌─────────────────────────────┐
│  1. Bio_ClinicalBERT        │  ← HuggingFace (blaze999/Medical-NER)
│     Transformer entrenado   │    Entiende contexto clinico real
│     con notas clinicas      │
└────────────┬────────────────┘
             │ si no disponible
             ↓
┌─────────────────────────────┐
│  2. scispaCy                │  ← Modelo NLP biomedico
└────────────┬────────────────┘
             │ si no disponible
             ↓
┌─────────────────────────────┐
│  3. Patrones Regex          │  ← Siempre disponible, nunca falla
│     Vocabulario expandido   │    Cientos de terminos ES + EN
└─────────────────────────────┘
        ↓
   Entidades extraidas
   Guardado en JSON y CSV
```

---

## 📁 Estructura del proyecto

```
clinical-nlp-pipeline/
├── app/
│   ├── __init__.py
│   ├── main.py              ← API REST con FastAPI
│   └── pipeline.py          ← Logica NLP (BERT + regex + guardado)
├── data/
│   └── samples/
│       └── notas_ejemplo.json   ← 20 notas clinicas reales ES + EN
├── tests/
│   └── test_pipeline.py     ← 12 tests, todos en verde ✅
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Instalacion y uso

### 1. Clonar el repositorio

```bash
git clone https://github.com/valentin-moreno/clinical-nlp-pipeline.git
cd clinical-nlp-pipeline
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> ⚠️ `torch` pesa ~2GB — la primera instalacion tarda varios minutos.

### 3. Correr la API

```bash
python -m uvicorn app.main:app --reload
```

Abre el navegador en: **http://localhost:8000/docs**

### 4. Correr los tests

```bash
pytest tests/ -v
```

---

## 📡 Endpoints de la API

| Metodo | Endpoint | Descripcion |
|--------|----------|-------------|
| `GET` | `/` | Estado de la API |
| `GET` | `/health` | Modelo activo (bert / spacy / regex) |
| `POST` | `/extraer` | Procesa una nota clinica |
| `POST` | `/extraer?guardar=true` | Procesa y guarda en JSON y CSV |
| `POST` | `/extraer/lote` | Procesa multiples notas y guarda automaticamente |

### Ejemplo de uso

```bash
curl.exe -X POST "http://localhost:8000/extraer" -H "Content-Type: application/json" -d "{\"texto\": \"Paciente con diabetes mellitus tipo 2 e hipertension. Inicia metformina 850mg. PA: 140/90, FC: 88.\"}"
```

### Respuesta

```json
{
  "nota_id": null,
  "texto_original": "Paciente con diabetes mellitus...",
  "entidades": [
    {"texto": "diabetes mellitus tipo 2", "tipo": "ENFERMEDAD",  "fuente": "bert", "score": 0.9921},
    {"texto": "hipertension",             "tipo": "ENFERMEDAD",  "fuente": "bert", "score": 0.9874},
    {"texto": "metformina",               "tipo": "MEDICAMENTO", "fuente": "bert", "score": 0.9956},
    {"texto": "PA: 140/90",               "tipo": "VALOR_LAB",   "fuente": "regex"}
  ],
  "resumen": {"ENFERMEDAD": 2, "MEDICAMENTO": 1, "VALOR_LAB": 1},
  "metodo": "bert",
  "timestamp": "2026-03-11T10:00:00"
}
```

---

## 🛠️ Stack tecnologico

| Herramienta | Uso |
|-------------|-----|
| **FastAPI** | API REST |
| **HuggingFace Transformers** | Modelo BERT medico (blaze999/Medical-NER) |
| **PyTorch** | Backend del modelo BERT |
| **Regex** | Fallback con vocabulario medico expandido ES + EN |
| **pytest** | 12 tests unitarios |

---

## 👤 Autor

**Valentín Moreno Vásquez** — Ingeniero Biomédico, Especialista en IA

---

## 📄 Licencia

MIT — libre para uso personal y comercial.

---

# 🏥 Clinical NLP Pipeline (English)

**Clinical Natural Language Processing pipeline** that extracts medical entities from free-text clinical notes in Spanish and English.

## Overview

Three-layer cascade architecture: Bio_ClinicalBERT (HuggingFace transformer trained on clinical notes) → scispaCy → regex fallback. The system never fails — if the AI model is unavailable, it falls back gracefully to rule-based extraction.

Extracts 6 entity types: diseases, medications, symptoms, procedures, anatomy, and lab values.

## Quick Start

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
# Open http://localhost:8000/docs
```
