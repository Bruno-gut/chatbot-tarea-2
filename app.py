"""
Interfaz de chat del asistente UPQ (Gradio).

Este script NO entrena nada: solo
  1. carga el modelo y el vectorizador ya entrenados (modelos/*.pkl),
  2. recibe la pregunta del usuario,
  3. aplica la lógica de fallback (clase de rechazo + umbral de confianza),
  4. devuelve la respuesta oficial. Para transporte y talleres, dialogo.py pregunta
     primero qué ruta / qué tipo de taller y luego desglosa los horarios.

Ejecutar:
    python app.py        ->  abre http://127.0.0.1:7860
"""

import json
from pathlib import Path

import gradio as gr
import joblib

import dialogo
from preprocesamiento import limpiar_texto

DIR_MODELOS = Path(__file__).resolve().parent / "modelos"

modelo = joblib.load(DIR_MODELOS / "modelo.pkl")
vectorizador = joblib.load(DIR_MODELOS / "vectorizador.pkl")
respuestas = json.loads((DIR_MODELOS / "respuestas.json").read_text(encoding="utf-8"))
config = json.loads((DIR_MODELOS / "config.json").read_text(encoding="utf-8"))

UMBRAL = config["umbral_confianza"]
CLASE_RECHAZO = config["clase_rechazo"]

MENSAJE_FALLBACK = (
    "🤔 No estoy seguro de haber entendido tu pregunta. ¿Puedes reformularla con otras palabras?\n\n"
    "Puedo ayudarte con: **carreras (mapa curricular, misión y visión de cada una), duración de las carreras, "
    "posgrados, admisión, equivalencia, movilidad, becas, calendario escolar, servicio social, estancias y estadías, "
    "formación dual y bolsa de trabajo, titulación, contraseña del SII, casilleros, biblioteca, horarios de atención, préstamo de balones, "
    "Centro de Idiomas, talleres, transporte escolar, mapa del campus y directorio**.\n\n"
    "También puedes consultar https://www.upq.mx o llamar al (442) 101 9000."
)


def clasificar(pregunta: str) -> tuple[str, float]:
    """Devuelve (intención más probable, confianza = probabilidad máxima)."""
    vector = vectorizador.transform([limpiar_texto(pregunta)])
    probabilidades = modelo.predict_proba(vector)[0]
    indice = probabilidades.argmax()
    return modelo.classes_[indice], float(probabilidades[indice])


def responder(pregunta: str, historial: list | None = None) -> dict:
    """Aplica la lógica de fallback y arma la respuesta final."""
    # 1) ¿El bot hizo una pregunta de seguimiento (qué ruta / qué tipo de taller) y el usuario la contestó?
    seguimiento = dialogo.responder_seguimiento(pregunta, historial or [])
    if seguimiento:
        intencion = {"ruta": "transporte_escolar", "taller": "talleres_cocurriculares"}[
            dialogo.estado_pendiente(historial or [])]
        return {"intencion": intencion, "confianza": 1.0, "fallback": False, "texto": seguimiento,
                "origen": "seguimiento del diálogo"}

    if not limpiar_texto(pregunta):
        return {"intencion": None, "confianza": 0.0, "fallback": True, "texto": MENSAJE_FALLBACK,
                "origen": "fallback"}

    # 2) Clasificación supervisada de la intención
    intencion, confianza = clasificar(pregunta)

    if intencion == CLASE_RECHAZO:
        # El modelo reconoció con seguridad que la pregunta es ajena a la UPQ
        texto, fallback = respuestas[CLASE_RECHAZO], True
    elif confianza < UMBRAL:
        # El modelo no está seguro: preferimos pedir que reformule antes que dar información equivocada
        texto, fallback = MENSAJE_FALLBACK, True
    else:
        # 3) Transporte y talleres: detalle directo si la pregunta trae la ruta/taller; si no, pregunta de seguimiento
        texto, fallback = dialogo.responder_intencion(intencion, pregunta) or respuestas[intencion], False

    origen = "fallback" if fallback else "respuesta oficial"
    return {"intencion": intencion, "confianza": confianza, "fallback": fallback, "texto": texto, "origen": origen}


def chat(mensaje: str, historial: list) -> str:
    r = responder(mensaje, historial)
    detalle = r["origen"]
    pie = f"\n\n<sub>🔎 intención: `{r['intencion']}` · confianza: {r['confianza']:.0%} · {detalle}</sub>"
    return r["texto"] + pie


demo = gr.ChatInterface(
    fn=chat,
    title="🐦 Asistente virtual UPQ",
    description=(
        "Pregúntame sobre la **Universidad Politécnica de Querétaro**. "
        "Clasificador supervisado (TF-IDF + SVM lineal) ejecutado localmente; "
        f"si la confianza es menor a {UMBRAL:.0%} te pediré reformular la pregunta."
    ),
    examples=[
        "¿Qué materias se ven en Mecatrónica?",
        "¿Cuánto dura la carrera?",
        "¿Cómo aparto una sala en la biblioteca?",
        "¿Cuándo inicia el cuatrimestre enero-abril?",
        "¿Qué becas hay y qué promedio necesito?",
        "Olvidé mi contraseña del SII",
        "¿A qué hora pasa el camión de Pedro Escobedo?",
        "¿Cuánto cuesta titularme de ingeniería?",
    ],
    chatbot=gr.Chatbot(height=520, placeholder="Escribe tu pregunta sobre la UPQ 👇"),
    textbox=gr.Textbox(placeholder="Ej. ¿Cómo hago mi servicio social?", submit_btn=True),
)


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
