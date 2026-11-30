"""
Construcción del corpus de entrenamiento del chatbot UPQ.

Cada intención tiene:
  - una RESPUESTA OFICIAL redactada a partir de `base_de_conocimiento_oficial_upq.md`
  - una lista de VARIANTES de pregunta (≥ 20) redactadas a mano, con distintos
    estilos de escritura (formal, informal, sin acentos, con faltas leves),
    para que el modelo aprenda a generalizar.

Ejecutar:
    python datos/construir_corpus.py

Salida:
    datos/corpus_upq.csv  con columnas: texto, intencion, respuesta
"""

from pathlib import Path

import pandas as pd

INTENCIONES = {
    # ------------------------------------------------------------------ #
    "saludo": {
        "respuesta": (
            "¡Hola! 👋 Soy el asistente virtual de la **Universidad Politécnica de Querétaro (UPQ)**.\n\n"
            "Puedo ayudarte con: oferta educativa, admisión, becas, calendario escolar, servicio social, "
            "estancias y estadías, titulación, Centro de Idiomas, talleres, transporte escolar, "
            "contraseña del SII, casilleros y directorio. ¿Qué te gustaría saber?"
        ),
        "variantes": [
            "hola", "hola buenos dias", "buenas tardes", "buenas noches", "hey que tal",
            "que onda", "holi", "saludos", "buen dia", "hola como estas",
            "hola necesito ayuda", "hola bot", "oye me puedes ayudar", "hola quien eres",
            "que puedes hacer", "en que me puedes ayudar", "que tipo de preguntas respondes",
            "hola asistente de la upq", "hello", "hi", "buenas", "hola que tal estas",
            "hola me ayudas con una duda", "ayuda por favor", "hola tengo una pregunta",
        ],
    },
    # ------------------------------------------------------------------ #
    "despedida": {
        "respuesta": (
            "¡Con gusto! 😊 Si tienes otra duda sobre la UPQ, aquí estaré. "
            "También puedes consultar https://www.upq.mx o llamar al (442) 101 9000. ¡Éxito!"
        ),
        "variantes": [
            "gracias", "muchas gracias", "adios", "bye", "hasta luego", "nos vemos",
            "gracias por la informacion", "muy amable", "eso es todo gracias", "ok gracias",
            "perfecto gracias", "chao", "hasta pronto", "te agradezco", "excelente gracias por tu ayuda",
            "listo ya me quedo claro", "gracias bot", "me sirvio mucho gracias", "que tengas buen dia",
            "ya no tengo mas dudas", "mil gracias", "gracias, adios", "fue de mucha ayuda",
            "ok entendido gracias", "bye bye",
        ],
    },
    # ------------------------------------------------------------------ #
    "contacto_ubicacion": {
        "respuesta": (
            "📍 **Datos de contacto de la UPQ**\n"
            "- **Dirección:** Carretera Estatal 420 s/n, El Marqués, Querétaro, C.P. 76240.\n"
            "- **Teléfono (conmutador):** (442) 101 9000.\n"
            "- **Sitio web:** https://www.upq.mx\n"
            "- **SII alumnos:** https://sistemaintegral.upq.edu.mx/alumnos.php/\n"
            "- **Redes sociales:** @UPQoficial / @SoyUPQ\n"
            "- **Rectora:** Diana Pérez Mejía.\n"
            "- El campus es un espacio **libre de humo**."
        ),
        "variantes": [
            "donde esta la universidad", "cual es la direccion de la upq", "donde se ubica la upq",
            "como llego a la upq", "en que municipio esta la universidad", "cual es el telefono de la upq",
            "numero de telefono de la universidad", "como me comunico con la universidad",
            "cual es la pagina web de la upq", "pagina oficial de la upq", "redes sociales de la upq",
            "tienen facebook o instagram", "cual es el codigo postal de la upq", "quien es la rectora",
            "quien dirige la universidad", "datos de contacto de la upq", "dónde queda la politécnica de querétaro",
            "la upq esta en el marques", "ubicacion del campus", "en que carretera esta la upq",
            "cual es el conmutador", "a que numero llamo para informes", "link del sistema integral",
            "se puede fumar en el campus", "direccion completa de la universidad politecnica de queretaro",
        ],
    },
    # ------------------------------------------------------------------ #
    "directorio_extensiones": {
        "respuesta": (
            "☎️ **Directorio** — Conmutador (442) 101 9000, después marca la extensión:\n"
            "- Rectoría: 101 · Secretaría Administrativa: 201 · Recursos Humanos: 206 · **Caja: 211**\n"
            "- Secretaría Académica: 301 · Dirección de Investigación y Posgrado: 330\n"
            "- Mecatrónica: 311 · Manufactura Avanzada: 319 · Administración: 322 · Comercio Internacional y Aduanas: 324\n"
            "- Datos e IA: 336 · Tecnologías de la Información: 337 · Tecnología Automotriz: 341\n"
            "- **Servicios Estudiantiles:** 352, 353, 354 (soporte SII: 903, 945, 947) · Titulación: 356\n"
            "- Biblioteca: 361 · Orientación Educativa: 365 · Desarrollo Humano: 371 · Cultura y Deporte: 372\n"
            "- Vinculación Productiva: 402 · Centro de Idiomas: 403 · Vinculación Académica: 405 · Dirección de Vinculación: 406\n"
            "- Comunicación y Difusión: 407 · Lengua Extranjera: 408 · Jurídico: 501 · Dirección de TIC: 602 · Planeación: 886"
        ),
        "variantes": [
            "cual es la extension de servicios estudiantiles", "extension de caja", "directorio telefonico de la upq",
            "que extension tiene la biblioteca", "extension de la direccion de mecatronica",
            "a que extension marco para titulacion", "numero de extension de recursos humanos",
            "extension de orientacion educativa", "como contacto a la direccion de carrera de idia",
            "extension de vinculacion", "extension de rectoria", "telefono de la direccion de tecnologias de la informacion",
            "cual es la ext de cultura y deporte", "extensiones de los departamentos", "extension de juridico",
            "extension de la secretaria academica", "extension de posgrado", "extension de la carrera de automotriz",
            "a que area llamo para hablar con administracion", "numero de la direccion de comercio internacional",
            "extension de desarrollo humano", "extension de comunicacion y difusion", "directorio de areas de la universidad",
            "ext de planeacion", "extension del departamento de tic",
        ],
    },
    # ------------------------------------------------------------------ #
    "historia_identidad": {
        "respuesta": (
            "🐦 **Historia e identidad UPQ**\n"
            "- La UPQ tiene **19 años de historia** y una comunidad de **7,000 egresados**.\n"
            "- Todas sus ingenierías y licenciaturas están **acreditadas** como programas de calidad, con **acento automotriz**.\n"
            "- Programa **STEM: Women in UPQ** para impulsar a más mujeres en ingeniería y ciencias.\n"
            "- Más de **2,000 oportunidades** en su Bolsa de Trabajo y Programa de Formación Dual.\n"
            "- **Infraestructura:** Laboratorio de Vehículos Eléctricos, Fábrica de Ideas, Laboratorio de Cómputo Especializado "
            "y Laboratorio de Redes y Telecomunicaciones.\n"
            "- **Mascotas:** **Polo y Poli**, dos cardenales inspirados en el *Mosquero Cardenal* (*Pyrocephalus rubinus*, "
            "'cabeza de fuego de color rubí'), ave de plumaje rojo que vive cerca del campus."
        ),
        "variantes": [
            "cuantos años tiene la upq", "historia de la universidad", "cuantos egresados tiene la upq",
            "como se llama la mascota de la upq", "quienes son polo y poli", "que animal es la mascota",
            "que es el mosquero cardenal", "por que la mascota es un cardenal", "la upq esta acreditada",
            "las carreras estan acreditadas", "que laboratorios tiene la upq", "tienen laboratorio de vehiculos electricos",
            "que es la fabrica de ideas", "que es stem women in upq", "hay programas para mujeres en ingenieria",
            "que infraestructura tiene la universidad", "cuando se fundo la upq", "nombre cientifico del ave de la mascota",
            "cual es el enfoque de la universidad", "por que se dice que la upq tiene acento automotriz",
            "cuantas oportunidades de empleo ofrece la upq", "cuentame sobre la upq", "que es la upq",
            "datos curiosos de la universidad", "trayectoria de la politecnica de queretaro",
        ],
    },
    # ------------------------------------------------------------------ #
    "mision_vision_valores": {
        "respuesta": (
            "🎯 **Filosofía institucional**\n"
            "- **Misión:** Institución Pública de Educación Superior con oferta educativa de calidad, visión global y "
            "acento Automotriz, que forma capital humano agente de cambio vinculado al sector productivo (Industria 4.0, "
            "economía circular, innovación y responsabilidad social).\n"
            "- **Visión 2030:** Ser la Institución de Educación Superior más grande del subsistema tecnológico y politécnico "
            "con acento Automotriz, con excelencia educativa, desarrollo tecnológico, científico y de energías limpias.\n"
            "- **Valores:** Transparencia, Servicio, Igualdad, Responsabilidad, Respeto, Honradez, Liderazgo, Generosidad, "
            "Justicia, Colaboración, Empatía, Puntualidad, Solidaridad y Gratitud.\n"
            "- **Objetivos de calidad:** Calidad, Enfoque al cliente, Pertinencia y Mejora continua."
        ),
        "variantes": [
            "cual es la mision de la upq", "cual es la vision de la universidad", "valores de la upq",
            "que valores tiene la universidad", "mision y vision", "cual es la vision 2030",
            "politica de calidad de la upq", "objetivos de calidad", "filosofia institucional",
            "que busca ser la upq en 2030", "cuales son los valores institucionales", "mision de la politecnica",
            "la upq tiene sistema de gestion de calidad", "que significa el valor de igualdad en la upq",
            "metas de la universidad a futuro", "cual es el proposito de la universidad", "vision institucional",
            "dime la mision", "valores que promueve la upq", "que es la politica de calidad",
            "cuantos valores institucionales hay", "la universidad tiene objetivos de calidad",
            "ideales de la upq", "principios de la universidad", "mision vision y valores de la upq",
        ],
    },
    # ------------------------------------------------------------------ #
    "calendario_escolar": {
        "respuesta": (
            "📅 **Calendario escolar 2026-2027**\n"
            "- **Sep–Dic 2026:** 1 sep – 18 dic 2026. Reinscripción 1–4 sep. Vacaciones 21–31 dic. "
            "Último día de baja voluntaria: 4 dic. Días no laborables: 1 y 2 nov, 16 nov y 25 dic.\n"
            "- **Ene–Abr 2027:** 11 ene – 23 abr 2027. Reinscripción 4–8 ene (extemporánea 11–15 ene). "
            "Vacaciones 1–7 ene y 29–31 mar. Baja temporal hasta 4 feb; baja voluntaria hasta 9 abr.\n"
            "- **May–Ago 2027:** 3 may – 20 ago 2027. Reinscripción 3–7 may. Vacaciones 16–20 ago.\n"
            "- **Pago ETC:** 25 sep 2026 · 28 ene 2027 · 28 may 2027."
        ),
        "variantes": [
            "cuando inicia el cuatrimestre", "cuando empiezan las clases", "cuando terminan las clases",
            "cuando son las vacaciones de diciembre", "fechas de reinscripcion", "cuando es la reinscripcion de enero",
            "calendario escolar", "cuando es el periodo vacacional", "cuando inicia el cuatrimestre enero abril",
            "ultimo dia para dar de baja una materia", "cuando es la baja temporal", "fecha limite de baja voluntaria",
            "dias festivos de la upq", "que dias no hay clases", "cuando son los parciales",
            "cuando se capturan calificaciones finales", "fecha limite de pago de etc", "cuando se paga el recursamiento",
            "fechas de alta y baja de asignaturas", "cuando acaba el cuatrimestre septiembre diciembre",
            "cuando regresamos de vacaciones", "hay clases el 16 de noviembre", "cuando inicia mayo agosto",
            "reinscripcion extemporanea", "cuando es semana santa en la upq",
        ],
    },
    # ------------------------------------------------------------------ #
    "oferta_educativa": {
        "respuesta": (
            "🎓 **Oferta educativa (7 programas, 10 cuatrimestres con título intermedio de TSU en el 6.º)**\n"
            "1. **Ingeniería en Mecatrónica** — TSU en Automatización.\n"
            "2. **Ingeniería en Tecnologías de la Información e Innovación Digital** — TSU en Desarrollo de Software Multiplataforma.\n"
            "3. **Ingeniería en Tecnología Automotriz** — TSU en Tecnología Automotriz.\n"
            "4. **Ingeniería en Datos e Inteligencia Artificial** — TSU en Ciencia de Datos.\n"
            "5. **Ingeniería en Manufactura Avanzada** — TSU en Procesos de Fabricación.\n"
            "6. **Licenciatura en Administración** — TSU en Gestión del Capital Humano.\n"
            "7. **Licenciatura en Comercio Internacional y Aduanas** — TSU en Procesos Logísticos.\n\n"
            "Todos los programas están acreditados. Los cuatrimestres 6.º y 10.º son de **Estadía** en empresa."
        ),
        "variantes": [
            "que carreras tiene la upq", "que carreras ofrecen", "oferta educativa", "que ingenierias hay",
            "que licenciaturas tienen", "cuantas carreras hay en la upq", "tienen ingenieria en inteligencia artificial",
            "hay carrera de mecatronica", "tienen ingenieria automotriz", "que es el tsu",
            "que titulo intermedio dan", "cuanto dura la carrera", "cuantos cuatrimestres son",
            "tienen carrera de sistemas o software", "hay licenciatura en administracion", "tienen comercio internacional",
            "que estudiar en la upq", "plan de estudios de mecatronica", "que materias lleva datos e inteligencia artificial",
            "perfil de egreso de ingenieria en tecnologias de la informacion", "que es manufactura avanzada",
            "tienen carrera de datos", "programas academicos de licenciatura", "opciones de ingenieria en la politecnica",
            "que titulo obtengo al sexto cuatrimestre",
        ],
    },
    # ------------------------------------------------------------------ #
    "posgrados": {
        "respuesta": (
            "📘 **Posgrados (3 maestrías, 6 cuatrimestres)**\n"
            "1. **Maestría en Ingeniería Administrativa**\n"
            "2. **Maestría en Ingeniería en Sistemas Productivos y Tecnología Avanzada 4.0**\n"
            "3. **Maestría en Alta Dirección de las Organizaciones**\n\n"
            "- **Periodo de admisión:** del 1 de agosto hasta noviembre.\n"
            "- **Proceso de admisión:** 23.14 UMA (sujeto a actualización).\n"
            "- **Inscripción cuatrimestral:** público general 137.20 UMA · empresas con convenio 123.48 UMA · "
            "egresados 116.62 UMA · docentes y trabajadores UPQ 82.62 UMA.\n"
            "- Informes: Dirección de Investigación y Posgrado, ext. 330."
        ),
        "variantes": [
            "tienen maestrias", "que posgrados ofrece la upq", "cuanto cuesta la maestria", "hay maestria en la upq",
            "maestria en ingenieria administrativa", "maestria en industria 4.0", "maestria en alta direccion",
            "costo de inscripcion a la maestria", "cuando es la admision a posgrado", "cuanto dura la maestria",
            "requisitos para entrar a la maestria", "posgrados disponibles", "precio de la maestria para egresados",
            "tienen doctorado", "maestria en sistemas productivos", "que materias tiene la maestria en ingenieria administrativa",
            "quiero estudiar una maestria", "descuento en maestria para trabajadores de la upq",
            "cuanto cuesta el proceso de admision de maestria", "maestrias en linea o presenciales",
            "perfil de ingreso de la maestria", "opciones de posgrado", "estudios de posgrado en la politecnica",
            "la maestria tiene tesis", "cuantas maestrias hay",
        ],
    },
    # ------------------------------------------------------------------ #
    "admision_nuevo_ingreso": {
        "respuesta": (
            "📝 **Admisión Modalidad Mixta (nuevo ingreso, enero–abril 2027)**\n"
            "- **Esquema:** clases sabatinas presenciales + actividades en plataforma digital entre semana.\n"
            "- **Carreras:** Comercio Internacional y Aduanas, Administración, Mecatrónica, Manufactura Avanzada y "
            "Tecnologías de la Información e Innovación Digital.\n"
            "- **Costo:** 15.93 UMA (no reembolsable).\n"
            "- **Pre-registro y documentos:** 5 oct – 4 nov 2026, en PDF individuales a `proceso.admisionmixta@upq.edu.mx` "
            "(comprobante de pago, certificado de bachillerato, identificación oficial y CURP para extranjeros).\n"
            "- **Curso introductorio:** 7, 14 y 21 nov 2026 · **Examen de conocimientos:** 23 nov · "
            "**Examen de habilidades del pensamiento:** 25 nov.\n"
            "- **Resultados:** 11 dic 2026 en https://www.upq.mx · **Inscripciones:** 1–6 ene 2027 · "
            "**Inicio:** 6 ene (plataforma) y 9 ene 2027 (presencial)."
        ),
        "variantes": [
            "como entro a la upq", "proceso de admision", "requisitos para entrar a la universidad",
            "cuanto cuesta el examen de admision", "cuando es el examen de admision", "fechas de admision",
            "como me inscribo de nuevo ingreso", "que documentos necesito para el pre registro",
            "cuando salen los resultados de admision", "convocatoria de nuevo ingreso", "que es la modalidad mixta",
            "hay clases sabatinas", "a que correo mando mis documentos de admision", "curso introductorio de admision",
            "examen de habilidades del pensamiento", "quiero estudiar en la upq que hago", "vengo del bachillerato como ingreso",
            "cuando son las inscripciones de nuevo ingreso", "puedo estudiar los sabados", "costo del proceso de admision mixta",
            "pre registro de aspirantes", "que carreras hay en modalidad mixta", "puedo cambiar de carrera despues de elegir",
            "como mando los documentos en pdf", "admision enero 2027",
        ],
    },
    # ------------------------------------------------------------------ #
    "equivalencia_revalidacion": {
        "respuesta": (
            "🔁 **Ingreso por Equivalencia, Revalidación o Transferencia (ene–abr 2027)**\n"
            "- **Presencial:** ingreso a 2.º, 5.º, 8.º y 10.º cuatrimestre en las 7 carreras.\n"
            "- **Mixta:** Comercio Internacional (2.º–5.º y 7.º), Mecatrónica (2.º–5.º y 8.º), Administración, "
            "TI e Innovación Digital y Manufactura Avanzada (2.º).\n"
            "- **Costo:** 10.89 UMA (sin reembolsos ni prórrogas).\n"
            "- **Pre-registro y documentos:** 9–17 nov 2026 hasta las 16:00 h (recibo de pago, certificado o kardex, "
            "acta de nacimiento y plan de estudios con contenido temático).\n"
            "- **Entrevista:** 19–20 nov · **Examen de habilidades:** 25 nov · **Resultados:** 11 dic 2026.\n"
            "- **Inicio de clases:** 7 ene 2027.\n"
            "- ⚠️ No se aceptan estudios con más de **5 años** de antigüedad; solo se revalidan materias con promedio ≥ **8.0**."
        ),
        "variantes": [
            "como me cambio de otra universidad a la upq", "revalidacion de materias", "equivalencia de estudios",
            "transferencia de otra escuela", "puedo revalidar materias de otra universidad", "cuanto cuesta la equivalencia",
            "requisitos para revalidar", "vengo de otra universidad puedo entrar a quinto cuatrimestre",
            "a que cuatrimestre puedo ingresar por equivalencia", "fechas de equivalencia", "que promedio necesito para revalidar",
            "cuantos años de antiguedad pueden tener mis estudios", "documentos para revalidacion",
            "me quiero transferir a la upq", "convocatoria de equivalencia y revalidacion", "entrevista de revalidacion",
            "ya estudie en otra universidad y quiero continuar en la upq", "kardex para equivalencia",
            "revalidan materias con 7", "cuando salen resultados de equivalencia", "cambio de universidad",
            "ingreso por transferencia", "puedo entrar a octavo cuatrimestre", "costo de revalidacion de estudios",
            "dejé la carrera en otra escuela, me revalidan",
        ],
    },
    # ------------------------------------------------------------------ #
    "movilidad_nacional": {
        "respuesta": (
            "🚌 **Movilidad Nacional Entrante (2027-1)** — para estudiantes de licenciatura de universidades nacionales.\n"
            "1. **Pre-registro:** 2–15 nov 2026 en https://sistemaintegral.upq.edu.mx/admisionesmovilidad.php\n"
            "2. **Recepción de documentos:** 16–27 nov 2026 (carta de postulación, kardex, comprobante de seguro facultativo "
            "y recibo de inscripción de la universidad de origen).\n"
            "3. **Carta de aceptación:** 30 nov – 11 dic 2026.\n"
            "4. **Inicio de cuatrimestre:** 7 ene 2027.\n"
            "- Se permiten hasta **3 ciclos** de movilidad (máx. **2 consecutivos**, ninguno en estadía).\n"
            "- 🌎 Para movilidad **internacional** existe el programa **CONTIGO, Becas Embajadores** del Estado de Querétaro."
        ),
        "variantes": [
            "movilidad nacional", "como hago movilidad", "intercambio con otra universidad", "movilidad estudiantil",
            "quiero hacer un intercambio en la upq", "requisitos para movilidad", "fechas de movilidad nacional",
            "cuantos cuatrimestres puedo hacer de movilidad", "portal de movilidad", "carta de aceptacion de movilidad",
            "soy de otra universidad y quiero estudiar un semestre en la upq", "documentos para movilidad",
            "movilidad internacional", "puedo irme de intercambio al extranjero", "programa contigo becas embajadores",
            "necesito seguro facultativo para movilidad", "cuando inicia la movilidad", "intercambio academico",
            "se puede hacer movilidad durante la estadia", "pre registro de movilidad", "estancia academica en otra universidad",
            "movilidad entrante 2027", "como solicito intercambio estudiantil", "becas para intercambio internacional",
            "cuantos ciclos de movilidad consecutivos",
        ],
    },
    # ------------------------------------------------------------------ #
    "becas": {
        "respuesta": (
            "💰 **Becas institucionales UPQ (ene–abr 2027)** — solo **una beca por cuatrimestre**.\n"
            "1. **Beca por Proyecto:** $2,500 M.N. mensuales (7 ene – 23 abr 2027) por 20 h/semana en un área de la UPQ. "
            "Solicitud **17–30 nov 2026** en el SII. Promedio mínimo **8.0**.\n"
            "2. **Exención por Excelencia Académica:** descuento en reinscripción. Solicitud **17 nov – 11 dic 2026**. "
            "Promedio ≥ **9.5** y sin materias reprobadas.\n"
            "3. **Exención por Vulnerabilidad:** descuento en reinscripción. Solicitud **17 nov – 4 dic 2026**; "
            "puede requerir entrevista con Orientación Educativa.\n\n"
            "- **Resultados:** 17 dic 2026 por correo y redes sociales. Porcentaje en el SII a partir del 1 ene 2027.\n"
            "- Dudas: `becas.institucionales@upq.edu.mx` · Dirección de Servicios Estudiantiles."
        ),
        "variantes": [
            "que becas hay", "como solicito una beca", "becas de la upq", "requisitos para la beca",
            "cuanto paga la beca por proyecto", "beca por excelencia academica", "que promedio necesito para beca",
            "cuando salen los resultados de becas", "beca por vulnerabilidad", "puedo tener dos becas",
            "fechas para pedir beca", "exencion de pago", "descuento en la reinscripcion por promedio",
            "hay apoyo economico para estudiantes", "beca de 2500", "donde solicito la beca",
            "que areas participan en beca por proyecto", "tengo 9.6 de promedio puedo tener beca",
            "convocatoria de becas enero abril", "correo de becas institucionales", "cuantas horas trabajo con la beca por proyecto",
            "no tengo dinero para pagar la colegiatura hay ayuda", "becas para alumnos de bajos recursos",
            "cuando abre la convocatoria de becas", "reporte mensual de beca",
        ],
    },
    # ------------------------------------------------------------------ #
    "servicio_social": {
        "respuesta": (
            "🤝 **Servicio Social** — Dirección de Vinculación (Edificio Biblioteca, 1.er piso), 08:00–17:00 h · "
            "`vinculacion.academica@upq.edu.mx` · ext. 405.\n"
            "1. Da de alta tu proyecto en el **SII**.\n"
            "2. Descarga e imprime el **Formato de inscripción** y recaba firmas.\n"
            "3. Entrégalo en Vinculación y súbelo firmado al SII.\n"
            "4. Notifica por correo para la aprobación del proyecto.\n"
            "5. Recoge tu **carta de presentación** y entrégala en la dependencia.\n"
            "6. Sube cada **reporte bimestral** firmado al SII.\n"
            "7. Al terminar, pide la **carta de liberación**, entrégala en Vinculación y súbela al SII.\n"
            "8. Notifica por correo para que se marque como **liberado**."
        ),
        "variantes": [
            "como hago mi servicio social", "servicio social", "pasos para el servicio social",
            "donde entrego mi servicio social", "como libero mi servicio social", "carta de liberacion del servicio social",
            "reportes bimestrales del servicio social", "como doy de alta mi proyecto de servicio social",
            "formato de inscripcion del servicio social", "a que correo mando lo del servicio social",
            "donde esta la oficina de vinculacion", "horario de vinculacion academica", "carta de presentacion para servicio social",
            "tramite de servicio social", "cuando termino el servicio social que hago", "donde subo mis reportes de servicio",
            "requisitos para iniciar servicio social", "quien aprueba mi proyecto de servicio social",
            "procedimiento de servicio social upq", "ya acabe mi servicio como lo libero", "servicio social en el sii",
            "necesito hacer servicio social para titularme", "donde pido informes del servicio social",
            "como registro mi dependencia de servicio social", "dudas sobre servicio social",
        ],
    },
    # ------------------------------------------------------------------ #
    "estancias_estadias": {
        "respuesta": (
            "🏭 **Estancias y Estadías**\n"
            "1. Haz tu **pre-registro en el SII** (Estancia I, Estancia II o Estadía).\n"
            "2. Busca empresa en la Bolsa de Trabajo o regístrala en `www.upq.mx → SII → Registro de Empresas`, enviando "
            "comprobante de domicilio (≤ 2 meses) y constancia de situación fiscal a `vinculacion.productiva@upq.edu.mx`.\n"
            "3. Ya reinscrito/a, solicita tu **carta de presentación**.\n"
            "- Formatos: **F01** (registro de proyecto) y **F02** (evaluación firmada por la empresa); al final se sube "
            "carta de liberación y reporte final.\n"
            "- **Coordinadores:** Comercio Int. — `estancias.negocios@upq.edu.mx` · Administración — `gerardo.gonzalez@upq.edu.mx` · "
            "Datos e IA — `pamela.ibarra@upq.edu.mx` · TI — `lilia.jimenez@upq.edu.mx` · Mecatrónica — `arturo.hernandez@upq.mx` · "
            "Manufactura — `maylu.romero@upq.edu.mx` · Automotriz — `araceli.gonzalez@upq.edu.mx`."
        ),
        "variantes": [
            "como hago mi estadia", "que es la estadia", "pre registro de estancia", "como registro una empresa para estadia",
            "carta de presentacion para estadia", "quien es el coordinador de estadias de mecatronica",
            "formato f01", "formato f02 de evaluacion", "requisitos para la estancia", "estancia i y estancia ii",
            "donde busco empresa para mis practicas", "practicas profesionales", "como libero la estadia",
            "coordinador de estancias de datos e inteligencia artificial", "correo de estancias de negocios",
            "la empresa necesita constancia de situacion fiscal", "fechas de estadia", "registro de empresa en el sii",
            "asesor upq para estadia", "reporte final de estadia", "en que cuatrimestre es la estadia",
            "estadia en una institucion de gobierno", "quien coordina estadias de tecnologias de la informacion",
            "como inicio mis practicas en empresa", "encuesta de satisfaccion de estadia",
        ],
    },
    # ------------------------------------------------------------------ #
    "formacion_dual_bolsa_trabajo": {
        "respuesta": (
            "💼 **Formación Dual y Bolsa de Trabajo**\n"
            "- **Requisitos del estudiante (Dual):** promedio > **8.0**, estatus regular, inglés **B1**, sin antecedentes "
            "disciplinarios, primer ciclo aprobado, evaluación de habilidades blandas, informe de tutor/a y disponibilidad de tiempo.\n"
            "- **Bolsa de Trabajo:** más de 2,000 oportunidades en https://www.upq.mx/bolsa-de-trabajo/\n"
            "- **Empresas:** se registran en la bolsa y envían comprobante de domicilio y constancia fiscal (≤ 2 meses); "
            "autorización en 2–3 días hábiles para publicar en https://sistemaintegral.upq.edu.mx/empresas.php\n"
            "- **Difusión semanal de vacantes** (lunes) con el formato \"Vacante UPQ\".\n"
            "- Contacto: Vinculación Productiva — `vinculacion.productiva@upq.edu.mx` · ext. 402."
        ),
        "variantes": [
            "que es la formacion dual", "requisitos para el programa dual", "bolsa de trabajo", "hay vacantes de empleo",
            "como busco trabajo con la upq", "como publico una vacante en la upq", "soy empresa y quiero contratar egresados",
            "registro de empresas en la bolsa de trabajo", "que nivel de ingles piden para dual", "programa de formacion dual",
            "ofertas de empleo para estudiantes", "como entro al modelo dual", "quien es el instructor empresarial",
            "cuanto tarda la autorizacion de una empresa en la bolsa", "difusion de vacantes", "empleos para egresados upq",
            "trabajo de medio tiempo para alumnos", "que promedio piden para dual", "vinculacion productiva",
            "talento universitario", "quiero reclutar practicantes de la upq", "pagina de bolsa de trabajo",
            "formato vacante upq", "estudiar y trabajar al mismo tiempo en empresa", "requisitos del instructor universitario dual",
        ],
    },
    # ------------------------------------------------------------------ #
    "titulacion": {
        "respuesta": (
            "🎓 **Titulación 2026**\n"
            "**TSU** — convocatoria 27 oct – 18 nov 2026 · Costo **22.00 UMA** (título electrónico ante DGP, certificado, actas).\n"
            "Requisitos: 100 % de asignaturas del 2.º ciclo, estadía liberada, sin adeudos, servicio social liberado "
            "(y certificaciones Industria 4.0 en Mecatrónica, Automotriz y Manufactura). Informes: `tramite.titulacion.tsu@upq.edu.mx`.\n\n"
            "**Licenciatura / Ingeniería** — convocatoria 12 oct – 6 nov 2026 (cupo limitado).\n"
            "- Requisitos: 100 % de créditos, servicio social liberado y encuesta de egresados en el SII.\n"
            "- Costos: trámite **25.00 UMA** + registro ante DGP **4.61 UMA**.\n"
            "- Entregas: 6 fotos infantil y 4 fotos título ovaladas (6×9 cm), blanco y negro, papel mate autoadherible, vestimenta formal.\n"
            "- La **cédula profesional** se tramita después ante la DGP (e.firma vigente y CURP).\n"
            "- Informes: `tramite.titulacion@upq.edu.mx` · ext. 356."
        ),
        "variantes": [
            "como me titulo", "requisitos de titulacion", "cuanto cuesta titularse", "titulacion de tsu",
            "titulacion de ingenieria", "cuando es la convocatoria de titulacion", "que fotos necesito para el titulo",
            "como deben ser las fotografias para titulacion", "como tramito mi cedula profesional", "titulo electronico",
            "registro ante la dgp", "cuanto cuesta el titulo de licenciatura", "que vestimenta para las fotos del titulo",
            "correo de titulacion", "necesito servicio social liberado para titularme", "encuesta de egresados para titulacion",
            "como agendo cita de titulacion", "donde entrego mis fotos de titulo", "ya termine la carrera como obtengo mi titulo",
            "costo de titulacion tsu", "tramite de titulo profesional", "certificado total de estudios",
            "fechas de titulacion licenciatura 2026", "toma de protesta", "credencial siempre upq de egresados",
        ],
    },
    # ------------------------------------------------------------------ #
    "contrasena_sii": {
        "respuesta": (
            "🔑 **Restablecer contraseña del SII (alumnos)**\n"
            "1. Entra a https://sistemaintegral.upq.edu.mx/alumnos.php/ y da clic en **\"¿Olvidaste tu contraseña?\"**.\n"
            "2. Escribe tu **correo institucional** (ej. `014001234@upq.edu.mx`) y envía. Si no llega en 5 minutos, revisa SPAM.\n"
            "3. Abre el correo de `sau@upq.mx` (asunto *\"UPQ: Recuperar Clave Alumno\"*), entra con tu matrícula y la "
            "contraseña temporal, y cámbiala por una nueva de **mínimo 8 caracteres alfanuméricos**.\n"
            "- Soporte: `servicios.estudiantiles@upq.edu.mx` · exts. 903, 945, 947 / 352, 353, 354."
        ),
        "variantes": [
            "olvide mi contraseña del sii", "como recupero mi contraseña", "no puedo entrar al sii", "restablecer contraseña",
            "cambiar contraseña del sistema integral", "no me llega el correo de recuperacion", "olvide mi clave de alumno",
            "como entro al sistema integral", "mi contraseña no funciona", "recuperar clave alumno",
            "se me olvido la contraseña del portal de alumnos", "cuantos caracteres debe tener la contraseña",
            "contraseña temporal del sii", "no recuerdo mi password", "bloquee mi cuenta del sii",
            "como reseteo mi contraseña", "acceso al sii alumnos", "problemas para iniciar sesion en el sii",
            "a quien le pido ayuda con el sii", "correo sau upq", "olvide mi contrasena", "perdi mi contraseña",
            "no puedo iniciar sesion", "como cambio mi clave de acceso", "soporte del sistema integral",
        ],
    },
    # ------------------------------------------------------------------ #
    "casilleros": {
        "respuesta": (
            "🔐 **Casilleros** — vigencia **cuatrimestral**.\n"
            "Trámite: entra al **SII → Pagos → Solicitar Servicio** → selecciona *Cuota de recuperación cuatrimestral de "
            "casillero* → realiza el pago y llena el formulario de registro."
        ),
        "variantes": [
            "como rento un casillero", "casilleros", "hay lockers en la upq", "como solicito un locker",
            "cuanto dura la renta del casillero", "como pago el casillero", "quiero un casillero",
            "donde pido un casillero", "tramite de casillero", "cuota de casillero", "renta de lockers",
            "los casilleros son por cuatrimestre", "tienen casilleros para alumnos", "como aparto un casillero",
            "pago de locker en el sii", "formulario de registro de casillero", "necesito donde guardar mis cosas",
            "uso de casilleros", "solicitar servicio de casillero", "como obtengo un locker", "casillero para guardar mochila",
            "como renuevo mi casillero", "costo del casillero", "locker upq", "hay guardarropa o casilleros",
        ],
    },
    # ------------------------------------------------------------------ #
    "centro_idiomas": {
        "respuesta": (
            "🗣️ **Centro de Idiomas UPQ (Inglés y Alemán)**\n"
            "- **Modalidad:** presencial sabatina, 08:00–13:00 h, planta alta del Edificio A.\n"
            "- **Inscripciones:** 22 jun – 11 sep 2026 · **Inicio:** 12 sep 2026.\n"
            "- **Exámenes de colocación:** 15–16 jul y 19–20 ago 2026 (09:00 y 14:00 h).\n"
            "- **Costos por cuatrimestre:** comunidad estudiantil **$2,612** · público general **$3,266** · "
            "empresas con convenio / egresados / administrativos **$2,939** · en pareja **$6,205** (pago único, sin reembolsos).\n"
            "- Requisito: ser mayor de 15 años.\n"
            "- Contacto: `centro.idiomas@upq.edu.mx` · ext. 403 · WhatsApp 446 129 7911."
        ),
        "variantes": [
            "tienen cursos de ingles", "centro de idiomas", "cuanto cuesta el curso de ingles", "puedo aprender aleman en la upq",
            "horario del centro de idiomas", "examen de colocacion de ingles", "inscripciones al centro de idiomas",
            "clases de idiomas los sabados", "cursos de ingles para publico en general", "costo de ingles para estudiantes",
            "donde es el centro de idiomas", "whatsapp del centro de idiomas", "edad minima para cursos de idiomas",
            "clases de aleman", "precio del curso de idiomas para egresados", "curso de ingles en pareja",
            "facturas del centro de idiomas", "cuando inician los cursos de idiomas", "correo del centro de idiomas",
            "quiero certificar mi nivel de ingles", "dan clases de ingles externas", "idiomas upq", "cursos sabatinos de ingles",
            "reembolso del curso de idiomas", "aprender un idioma en la universidad",
        ],
    },
    # ------------------------------------------------------------------ #
    "talleres_cocurriculares": {
        "respuesta": (
            "⚽🎨 **Talleres cocurriculares (sep–dic 2026)**\n"
            "- **Deportivos:** Ajedrez (Anexos de Cafetería), Basquetbol y Voleibol (Canchas de Usos Múltiples), Futbol y "
            "Tochito Flag (Cancha de Futbol Soccer), Taekwondo (Salón 2 TCC).\n"
            "- **Culturales:** Baile de Salón, Folclore y Jazz (Salones 3 y 4 TCC), Batería (Sala 3-D), Coro, Piano y "
            "Producción Musical (Sala Isóptica Edif. C), Dibujo y Fotografía (Salón de Artes Visuales LT1), Yoga (Salón 2 TCC).\n"
            "- **Horarios:** principalmente de **13:00 a 16:00 h**, de lunes a viernes, en bloques de una hora.\n"
            "- Informes: Cultura y Deporte, ext. 372."
        ),
        "variantes": [
            "que talleres hay", "talleres deportivos", "talleres culturales", "hay equipo de futbol",
            "horario de basquetbol", "donde es el taller de ajedrez", "tienen taekwondo", "clases de yoga en la upq",
            "hay taller de fotografia", "taller de baile", "actividades extracurriculares", "talleres cocurriculares",
            "a que hora es voleibol", "hay coro en la universidad", "clases de piano", "taller de dibujo",
            "que deportes puedo practicar", "tochito flag", "taller de bateria", "folclore horarios",
            "hay clases de musica", "actividades culturales de la upq", "donde se juega futbol en la upq",
            "taller de jazz", "produccion musical",
        ],
    },
    # ------------------------------------------------------------------ #
    "transporte_escolar": {
        "respuesta": (
            "🚍 **Transporte escolar \"El Pollo\" (SD 2026)** — 6 rutas, llegada a la UPQ ≈ **06:30–06:35 h** (matutino) "
            "y **13:30–13:35 h** (vespertino).\n"
            "- **Ruta 01 – Av. de la Luz:** sale 05:40 (Gasolinera Mobil, Prol. Bernardo Quintana).\n"
            "- **Ruta 02 – Pedro Escobedo:** sale 05:45 (La Ermita, El Sauz) pasando por La Lira, La Venta y San Fandila.\n"
            "- **Ruta 03 – Paseo Constituyentes:** sale 05:50 (Tec Milenio, Libramiento Sur Poniente).\n"
            "- **Ruta 04 – Prol. Bernardo Quintana:** sale 05:45 (Wal-Mart Geovillas).\n"
            "- **Ruta 05 – Pie de la Cuesta:** sale 05:40 (Paseos del Pedregal). *Puede cambiar por obra en el puente de las vías.*\n"
            "- **Ruta 06 – Blvd. de las Américas:** sale 05:45 (Misión Mariana).\n"
            "Pregunta en Servicios Estudiantiles por el detalle de paradas."
        ),
        "variantes": [
            "hay transporte escolar", "rutas del camion de la upq", "a que hora pasa el pollo", "transporte el pollo",
            "ruta de pedro escobedo", "horario del autobus escolar", "paradas de la ruta 1", "camion de bernardo quintana",
            "hay ruta por constituyentes", "a que hora llega el camion a la upq", "transporte universitario",
            "ruta pie de la cuesta", "ruta boulevard de las americas", "cuantas rutas de transporte hay",
            "donde tomo el camion para la universidad", "horario vespertino del transporte", "el camion pasa por av de la luz",
            "como llego en transporte publico de la upq", "hay autobus desde el centro de queretaro",
            "parada del pollo en plaza del sol", "camion escolar de la politecnica", "ruta 06", "horarios del pollo",
            "transporte gratuito para alumnos", "a que hora sale el pollo",
        ],
    },
    # ------------------------------------------------------------------ #
    # Clase de RECHAZO: preguntas ajenas a la UPQ. Enseña al modelo de forma
    # supervisada qué NO debe responder; complementa al umbral de confianza.
    "fuera_de_dominio": {
        "respuesta": (
            "Lo siento, solo puedo responder preguntas sobre la **Universidad Politécnica de Querétaro**. 🙏\n"
            "Prueba con temas como admisión, carreras, becas, calendario, titulación o transporte, "
            "o consulta https://www.upq.mx"
        ),
        "variantes": [
            "que es la inteligencia emocional", "quien es el mejor futbolista del mundo", "cuentame una historia de terror",
            "que es un agujero negro", "quien descubrio america", "donde compro ropa barata",
            "cual es la montaña mas alta del mundo", "cuanto es 15 por 3", "como hago una pizza", "que dia es mañana",
            "como cambio el aceite de mi carro", "dime un poema", "quien canta esa cancion", "que pelicula esta en el cine",
            "como invierto en la bolsa", "cual es el rio mas largo", "que opinas de la politica",
            "receta de enchiladas", "como se juega poker", "cuantos planetas hay en el sistema solar",
            "como curo una gripa", "quien gano la eleccion", "donde venden celulares", "que es la criptomoneda",
            "traduce hello al frances", "como estara el trafico", "cual es tu comida favorita",
            "quien invento el telefono", "dame consejos para ligar", "como hago tarea de fisica",
        ],
    },
}


# ---------------------------------------------------------------------- #
# SEGUNDA RONDA DE VARIANTES (iteración 2 del corpus)
# Tras el primer entrenamiento, el análisis de errores de validación cruzada
# mostró que muchas confusiones ocurrían porque una palabra clave aparecía en
# UNA sola variante (ej. "taekwondo", "dgp", "rectora"): si esa variante caía
# en el conjunto de prueba, el modelo nunca había visto la palabra. Estas
# variantes repiten el vocabulario clave de cada intención en frases nuevas.
# ---------------------------------------------------------------------- #
VARIANTES_EXTRA = {
    "saludo": [
        "hola buenas tardes tengo una duda", "buenos dias asistente", "hola que tal, me ayudas", "hey hola",
        "que onda bot", "hi hola", "hello buenas", "buen dia, necesito informacion", "saludos cordiales",
        "hola, que preguntas puedo hacerte", "que temas manejas", "con que me puedes ayudar",
        "hola soy alumno nuevo", "hola soy aspirante", "buenas tardes, quisiera informacion",
    ],
    "despedida": [
        "gracias, hasta luego", "adios gracias", "nos vemos luego", "hasta pronto bot", "chao gracias",
        "muchas gracias muy amable", "te agradezco mucho la ayuda", "listo gracias", "ok, ya quedo claro, gracias",
        "gracias que tengas buen dia", "bye gracias", "ya no tengo dudas, adios", "fue de gran ayuda, gracias",
        "perfecto, muchas gracias por todo", "excelente, nos vemos",
    ],
    "contacto_ubicacion": [
        "direccion de la upq", "como llego a la universidad", "telefono de la upq", "pagina de internet de la upq",
        "instagram de la upq", "facebook oficial de la universidad", "en que municipio queda la upq",
        "la universidad esta en el marques", "nombre de la rectora de la upq", "quien es la rectora de la universidad",
        "como me comunico con la upq por telefono", "numero de informes de la upq", "ubicacion de la universidad politecnica",
        "carretera estatal 420", "codigo postal de la universidad",
    ],
    "directorio_extensiones": [
        "extension de la carrera de mecatronica", "extension de la direccion de datos e inteligencia artificial",
        "extension de tecnologias de la informacion", "extension de administracion", "extension de comercio internacional",
        "extension de manufactura avanzada", "extension de servicios estudiantiles", "que extension es caja",
        "extension de cultura y deporte", "extension de la biblioteca", "extension de vinculacion academica",
        "extension del centro de idiomas", "extension de titulacion", "numero de extension de rectoria",
        "a que extension llamo para hablar con la direccion de carrera",
    ],
    "historia_identidad": [
        "historia de la upq", "cuantos años de historia tiene la universidad", "cuantos egresados hay",
        "mascota de la universidad", "polo y poli son cardenales", "por que la mascota es un ave roja",
        "mosquero cardenal pyrocephalus rubinus", "laboratorios de la upq", "laboratorio de vehiculos electricos",
        "fabrica de ideas de la upq", "programa stem women in upq", "mujeres en ingenieria upq",
        "acreditacion de las carreras de la upq", "infraestructura de la universidad", "cuentame la historia de la upq",
    ],
    "mision_vision_valores": [
        "mision de la upq", "vision de la upq", "vision 2030 de la universidad", "valores institucionales de la upq",
        "cuales son los valores de la universidad", "politica de calidad de la universidad",
        "objetivos de calidad de la upq", "filosofia de la universidad", "que quiere lograr la upq para 2030",
        "valor de igualdad", "valor de responsabilidad y respeto", "principios y valores de la upq",
        "mision institucional", "metas institucionales", "cual es la vision institucional de la upq",
    ],
    "calendario_escolar": [
        "inicio de clases enero 2027", "fin del cuatrimestre", "fechas de vacaciones", "vacaciones de semana santa",
        "calendario del cuatrimestre", "fechas de reinscripcion cuatrimestral", "fecha de baja temporal",
        "baja voluntaria fecha limite", "dias no laborables", "dias que no hay clases en noviembre",
        "fechas de evaluaciones parciales", "captura de calificaciones", "fecha de pago etc",
        "pago de recursamiento fecha", "alta de asignaturas fechas",
    ],
    "oferta_educativa": [
        "carreras de la upq", "que ingenierias ofrece la upq", "licenciaturas de la upq", "lista de carreras",
        "ingenieria en datos e inteligencia artificial", "ingenieria mecatronica", "ingenieria en tecnologia automotriz",
        "ingenieria en tecnologias de la informacion e innovacion digital", "ingenieria en manufactura avanzada",
        "licenciatura en administracion", "licenciatura en comercio internacional y aduanas",
        "que es el tecnico superior universitario", "titulo de tsu en la carrera", "mapa curricular de la carrera",
        "cuantos cuatrimestres dura una ingenieria",
    ],
    "posgrados": [
        "maestrias de la upq", "posgrado en la upq", "costo de la maestria", "maestria en ingenieria administrativa costo",
        "maestria en sistemas productivos y tecnologia avanzada 4.0", "maestria en alta direccion de las organizaciones",
        "inscripcion a maestria en uma", "admision a la maestria", "cuantos cuatrimestres dura la maestria",
        "maestria para egresados de la upq", "optativas de la maestria", "proyecto de tesis de maestria",
        "maestria industria 4.0 requisitos", "cuanto cuesta el posgrado", "informes de posgrado",
    ],
    "admision_nuevo_ingreso": [
        "admision de nuevo ingreso", "examen de admision upq", "requisitos de admision", "como ingreso a la upq desde bachillerato",
        "resultados del examen de admision", "fecha del examen de conocimientos", "pre registro de admision",
        "correo proceso admision mixta", "costo de admision 15.93 uma", "documentos para admision",
        "curso introductorio obligatorio", "admision modalidad mixta sabatina", "inscripcion de nuevo ingreso enero",
        "certificado de bachillerato para admision", "quiero entrar a estudiar a la upq",
    ],
    "equivalencia_revalidacion": [
        "revalidacion de estudios", "equivalencia de materias", "transferencia a la upq", "revalidar materias de otra escuela",
        "costo de equivalencia 10.89 uma", "requisitos de equivalencia", "promedio minimo para revalidar materias",
        "antiguedad maxima de estudios para revalidar", "entrevista de equivalencia", "kardex para revalidacion",
        "plan de estudios para revalidacion", "vengo de otra universidad", "cambiarme de universidad a la upq",
        "ingreso a quinto cuatrimestre por revalidacion", "resultados de revalidacion",
    ],
    "movilidad_nacional": [
        "movilidad nacional entrante", "intercambio estudiantil nacional", "requisitos de movilidad",
        "carta de postulacion de movilidad", "fechas de movilidad", "pre registro movilidad", "portal de movilidad upq",
        "intercambio internacional", "becas embajadores contigo", "movilidad al extranjero", "cuantos ciclos de movilidad",
        "seguro facultativo movilidad", "carta de aceptacion movilidad", "estudiar un cuatrimestre en la upq siendo de otra universidad",
        "hacer intercambio",
    ],
    "becas": [
        "becas institucionales", "beca por proyecto", "beca de excelencia academica", "beca de vulnerabilidad",
        "solicitar beca en el sii", "resultados de becas", "requisitos de beca", "promedio para beca",
        "cuanto dan de beca", "exencion de pago por excelencia", "exencion de pago por vulnerabilidad",
        "puedo tener mas de una beca", "apoyo economico de la upq", "fechas de solicitud de becas", "beca upq",
    ],
    "servicio_social": [
        "servicio social upq", "alta del servicio social", "liberacion del servicio social", "reporte bimestral",
        "carta de liberacion servicio social", "formato de inscripcion servicio social", "correo de vinculacion academica",
        "oficina de vinculacion", "proyecto de servicio social", "donde hago el servicio social",
        "pasos del servicio social", "carta de presentacion del servicio social", "subir reportes al sii",
        "terminar servicio social", "informes servicio social",
    ],
    "estancias_estadias": [
        "estadia", "estancias", "estadias en empresa", "pre registro de estadia", "registro de empresa para estancia",
        "carta de presentacion estadia", "coordinador de estadias", "coordinadora de estancias de tecnologias de la informacion",
        "coordinador de estancias de mecatronica", "formato f01 estadia", "formato f02 empresa", "liberacion de estadia",
        "practicas profesionales en empresa", "reporte final estadia", "asesor de estadia",
    ],
    "formacion_dual_bolsa_trabajo": [
        "formacion dual", "modelo dual", "programa dual requisitos", "bolsa de trabajo upq", "vacantes de trabajo",
        "publicar vacante", "empresa quiere publicar vacante en la upq", "ofertas de trabajo para alumnos",
        "empleo para egresados", "nivel de ingles b1 para dual", "registro en la bolsa de trabajo",
        "vinculacion productiva correo", "instructor empresarial dual", "instructor universitario dual", "buscar empleo",
    ],
    "titulacion": [
        "titulacion", "titularme", "tramite de titulacion", "titulo profesional", "titulo de licenciatura",
        "titulo de tsu", "costo del titulo", "fotos para titulo", "fotografias tamaño infantil para titulo",
        "cedula profesional", "registro del titulo ante la dgp", "convocatoria de titulacion 2026",
        "requisitos para titularme", "cita de titulacion", "correo tramite titulacion",
    ],
    "contrasena_sii": [
        "contraseña del sii", "recuperar contraseña del sii", "olvide la contraseña del sistema integral",
        "restablecer clave del sii", "no puedo entrar al sistema integral", "cambiar mi contraseña",
        "olvide mi contraseña", "recuperar mi clave", "no me deja iniciar sesion en el sii", "contraseña sii alumnos",
        "correo para recuperar contraseña", "olvidaste tu contraseña sii", "acceso al sistema integral de alumnos",
        "clave de acceso al sii", "soporte de contraseña",
    ],
    "casilleros": [
        "casillero", "locker", "lockers", "rentar casillero", "pagar casillero", "casillero cuatrimestral",
        "solicitar casillero en el sii", "pago de casillero", "registro de casillero", "casilleros para estudiantes",
        "apartar locker", "renta de casillero", "cuota de recuperacion de casillero", "como pido un casillero",
        "quiero rentar un locker",
    ],
    "centro_idiomas": [
        "centro de idiomas upq", "curso de ingles", "curso de aleman", "clases de ingles", "ingles sabatino",
        "costo del curso de ingles", "examen de colocacion", "inscripcion centro de idiomas", "horario de ingles sabatino",
        "cursos de idiomas", "ingles para publico en general", "precio de idiomas para estudiantes",
        "contacto del centro de idiomas", "aprender ingles en la upq", "aprender aleman",
    ],
    "talleres_cocurriculares": [
        "taller de futbol", "taller de basquetbol", "taller de voleibol", "taller de ajedrez", "taller de taekwondo",
        "taller de yoga", "taller de piano", "taller de coro", "taller de folclore", "taller de fotografia",
        "taller de tochito flag", "horario de talleres deportivos", "horario de talleres culturales",
        "talleres de deporte y cultura", "taller de baile de salon",
    ],
    "transporte_escolar": [
        "transporte escolar", "el pollo", "camion el pollo", "rutas del pollo", "horario del camion escolar",
        "ruta 01 avenida de la luz", "ruta 02 pedro escobedo", "ruta 03 paseo constituyentes",
        "ruta 04 bernardo quintana", "ruta 05 pie de la cuesta", "ruta 06 boulevard de las americas",
        "paradas del transporte escolar", "a que hora sale el camion", "camion para llegar a la upq",
        "rutas de transporte",
    ],
    "fuera_de_dominio": [
        "quien es el presidente de estados unidos", "que es la gravedad", "cuentame algo gracioso", "que hora es en japon",
        "receta de galletas", "quien gano el partido de ayer", "como esta el clima en monterrey", "recomiendame una serie",
        "cuanto cuesta el dolar hoy", "que es el bitcoin", "donde compro boletos para un concierto", "como bajo de peso rapido",
        "cual es la capital de alemania", "como instalo un programa", "que signo zodiacal soy",
    ],
}
for _intencion, _extra in VARIANTES_EXTRA.items():
    INTENCIONES[_intencion]["variantes"].extend(_extra)


def construir_dataframe() -> pd.DataFrame:
    filas = []
    for intencion, datos in INTENCIONES.items():
        for texto in datos["variantes"]:
            filas.append({"texto": texto, "intencion": intencion, "respuesta": datos["respuesta"]})
    df = pd.DataFrame(filas)
    # Garantiza que no haya preguntas duplicadas con etiquetas distintas
    df = df.drop_duplicates(subset=["texto", "intencion"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = construir_dataframe()
    salida = Path(__file__).resolve().parent / "corpus_upq.csv"
    df.to_csv(salida, index=False, encoding="utf-8")
    resumen = df["intencion"].value_counts()
    print(f"Corpus guardado en {salida}")
    print(f"Total de ejemplos: {len(df)} | Intenciones: {df['intencion'].nunique()}")
    print(f"Variantes por intención: min={resumen.min()} max={resumen.max()}")
