# Tests del pipeline de NLP clinico
# Usan regex directamente para ser rapidos y deterministas
# BERT se prueba en integracion, no en tests unitarios
# Ejecutar con: pytest tests/ -v
# Valentin Moreno Vasquez - Ingeniero Biomedico, Especialista en IA

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.pipeline import (
    _aplicar_patrones,
    extraer_entidades,
    guardar_json,
    guardar_csv,
    procesar_y_guardar,
)


# ── Tests de extraccion con patrones regex ────────────────────────────────────

def test_extraccion_basica():
    """Verifica que se retorna la estructura correcta."""
    texto = "Paciente con diabetes mellitus tipo 2 e hipertension."
    resultado = extraer_entidades(texto, nota_id="test_001")
    assert resultado["nota_id"] == "test_001"
    assert resultado["texto_original"] == texto
    assert isinstance(resultado["entidades"], list)
    assert isinstance(resultado["resumen"], dict)
    assert "metodo" in resultado
    assert "timestamp" in resultado


def test_detecta_enfermedades():
    """Verifica que se detectan enfermedades conocidas via regex."""
    texto = "Diagnostico: diabetes mellitus tipo 2, hipertension e insuficiencia cardiaca."
    entidades = _aplicar_patrones(texto)
    tipos = [e["tipo"] for e in entidades]
    assert "ENFERMEDAD" in tipos


def test_detecta_medicamentos():
    """Verifica que se detectan medicamentos comunes via regex."""
    texto = "Se inicia tratamiento con metformina 850mg y lisinopril 10mg."
    entidades = _aplicar_patrones(texto)
    tipos = [e["tipo"] for e in entidades]
    assert "MEDICAMENTO" in tipos


def test_detecta_sintomas():
    """Verifica que se detectan sintomas clinicos via regex."""
    texto = "Paciente presenta disnea, taquicardia y edema en extremidades."
    entidades = _aplicar_patrones(texto)
    tipos = [e["tipo"] for e in entidades]
    assert "SINTOMA" in tipos


def test_detecta_valores_lab():
    """Verifica que se detectan valores de laboratorio con cifras."""
    texto = "PA: 140/90 mmHg, FC: 88 lpm, SpO2: 95%, glucosa: 210 mg/dL."
    entidades = _aplicar_patrones(texto)
    tipos = [e["tipo"] for e in entidades]
    assert "VALOR_LAB" in tipos


def test_detecta_procedimientos():
    """Verifica que se detectan procedimientos medicos."""
    texto = "Se realiza ECG y radiografia de torax. Hemograma completo solicitado."
    entidades = _aplicar_patrones(texto)
    tipos = [e["tipo"] for e in entidades]
    assert "PROCEDIMIENTO" in tipos


def test_nota_vacia_lanza_error():
    """Verifica que una nota vacia genera un error controlado."""
    try:
        extraer_entidades("   ")
        assert False, "Deberia haber lanzado ValueError"
    except ValueError:
        pass


def test_nota_bilingue():
    """Verifica que funciona con notas en ingles."""
    texto = "Patient with COPD and atrial fibrillation. Started on heparin. ECG performed."
    entidades = _aplicar_patrones(texto)
    assert len(entidades) > 0


def test_resultado_tiene_metodo_y_timestamp():
    """Verifica que el resultado incluye metodo usado y timestamp."""
    texto = "Paciente con diabetes e hipertension."
    resultado = extraer_entidades(texto, nota_id="test_meta")
    assert "metodo" in resultado
    assert "timestamp" in resultado
    assert resultado["metodo"] in ("bert", "spacy", "regex")


# ── Tests de guardado ─────────────────────────────────────────────────────────

def test_guardar_json(tmp_path):
    """Verifica que guardar_json crea el archivo correctamente."""
    texto = "Paciente con asma y salbutamol."
    entidades = _aplicar_patrones(texto)
    resultado = {
        "nota_id": "test_json",
        "texto_original": texto,
        "entidades": entidades,
        "resumen": {"MEDICAMENTO": 1},
        "metodo": "regex",
        "timestamp": "2026-01-01T00:00:00",
    }
    ruta = str(tmp_path / "test_resultados.json")
    guardar_json([resultado], ruta=ruta)
    import json
    assert os.path.exists(ruta)
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    assert len(datos) == 1
    assert datos[0]["nota_id"] == "test_json"


def test_guardar_csv(tmp_path):
    """Verifica que guardar_csv crea el archivo con las columnas correctas."""
    texto = "PA: 130/85, glucosa: 180 mg/dL"
    entidades = _aplicar_patrones(texto)
    resultado = {
        "nota_id": "test_csv",
        "texto_original": texto,
        "entidades": entidades,
        "resumen": {"VALOR_LAB": 2},
        "metodo": "regex",
        "timestamp": "2026-01-01T00:00:00",
    }
    ruta = str(tmp_path / "test_entidades.csv")
    guardar_csv([resultado], ruta=ruta)
    import csv as csvlib
    assert os.path.exists(ruta)
    with open(ruta, encoding="utf-8") as f:
        filas = list(csvlib.DictReader(f))
    assert len(filas) > 0
    assert "tipo" in filas[0]
    assert "texto" in filas[0]


def test_procesar_y_guardar(tmp_path):
    """Verifica que procesar_y_guardar maneja una lista de notas."""
    from app import pipeline as pl
    ruta_json = str(tmp_path / "res.json")
    ruta_csv  = str(tmp_path / "ent.csv")
    notas = [
        {"texto": "Paciente con EPOC y furosemida.", "nota_id": "n1"},
        {"texto": "Fiebre, tos y neumonia. PA: 38/90", "nota_id": "n2"},
    ]
    original_json = pl.guardar_json
    original_csv  = pl.guardar_csv
    pl.guardar_json = lambda r, ruta=ruta_json: original_json(r, ruta)
    pl.guardar_csv  = lambda r, ruta=ruta_csv:  original_csv(r, ruta)
    resultados = procesar_y_guardar(notas, guardar=True)
    pl.guardar_json = original_json
    pl.guardar_csv  = original_csv
    assert len(resultados) == 2
    assert os.path.exists(ruta_json)
    assert os.path.exists(ruta_csv)


if __name__ == "__main__":
    tests = [
        test_extraccion_basica, test_detecta_enfermedades,
        test_detecta_medicamentos, test_detecta_sintomas,
        test_detecta_valores_lab, test_detecta_procedimientos,
        test_nota_vacia_lanza_error, test_nota_bilingue,
        test_resultado_tiene_metodo_y_timestamp,
    ]
    for test in tests:
        try:
            test()
            print(f"  OK {test.__name__}")
        except Exception as e:
            print(f"  FAIL {test.__name__}: {e}")