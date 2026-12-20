"""Held-out questions: written after the query rules (section patterns, thesaurus, thresholds)
were frozen and never used to tune them. Report these numbers as the honest estimate."""

import json
import sys
from pathlib import Path

ANSWERABLE = [
    (
        "¿Qué dosis de ibuprofeno se recomienda para el dolor en adultos?",
        ["ibuprofeno"],
        ["4.2"],
        "technical",
    ),
    (
        "¿Está contraindicado el paracetamol en insuficiencia hepática grave?",
        ["paracetamol"],
        ["4.3", "4.4"],
        "technical",
    ),
    ("¿El metamizol puede causar hipotensión?", ["metamizol"], ["4.4", "4.8"], "technical"),
    (
        "¿Qué hay que hacer en caso de sobredosis de paracetamol?",
        ["paracetamol"],
        ["4.9"],
        "technical",
    ),
    ("¿Puedo tomar omeprazol si estoy embarazada?", ["omeprazol"], ["4.6"], "lay"),
    (
        "¿Cuál es la dosis de omeprazol para la úlcera duodenal?",
        ["omeprazol"],
        ["4.2"],
        "technical",
    ),
    ("¿La amoxicilina puede producir diarrea?", ["amoxicilina"], ["4.8", "4.4"], "lay"),
    (
        "¿Hay que cambiar la dosis de amoxicilina si tengo mal los riñones?",
        ["amoxicilina"],
        ["4.2"],
        "lay",
    ),
    (
        "¿Qué efectos adversos son frecuentes con la azitromicina?",
        ["azitromicina"],
        ["4.8"],
        "technical",
    ),
    (
        "¿Puede el ciprofloxacino causar convulsiones?",
        ["ciprofloxacino"],
        ["4.4", "4.8"],
        "technical",
    ),
    ("¿El ciprofloxacino interacciona con la teofilina?", ["ciprofloxacino"], ["4.5"], "technical"),
    (
        "¿La atorvastatina está contraindicada durante la lactancia?",
        ["atorvastatina"],
        ["4.3", "4.6"],
        "technical",
    ),
    ("¿Para qué se receta la simvastatina?", ["simvastatina"], ["4.1"], "lay"),
    ("¿Me puedo tomar la metformina con la comida?", ["metformina"], ["4.2"], "lay"),
    (
        "¿Qué efectos tiene el enalapril sobre el potasio en sangre?",
        ["enalapril"],
        ["4.4", "4.5", "4.8"],
        "technical",
    ),
    ("¿El ramipril se puede tomar con diuréticos?", ["ramipril"], ["4.5", "4.4"], "lay"),
    ("¿Se puede tomar losartán dando el pecho?", ["losartán"], ["4.6"], "lay"),
    ("¿El Norvas produce dolor de cabeza?", ["amlodipino"], ["4.8"], "brand"),
    ("¿El bisoprolol está contraindicado en el asma?", ["bisoprolol"], ["4.3", "4.4"], "technical"),
    (
        "¿La hidroclorotiazida hace que la piel sea más sensible al sol?",
        ["hidroclorotiazida"],
        ["4.4", "4.8"],
        "lay",
    ),
    ("¿El Sintrom se puede tomar en el embarazo?", ["acenocumarol"], ["4.3", "4.6"], "brand"),
    ("¿Cuál es la dosis de carga de clopidogrel?", ["clopidogrel"], ["4.2"], "technical"),
    ("¿El alopurinol se toma después de las comidas?", ["alopurinol"], ["4.2"], "lay"),
    (
        "¿La levotiroxina interacciona con el calcio o el hierro?",
        ["levotiroxina"],
        ["4.5"],
        "technical",
    ),
    ("¿Puedo usar el Ventolin con niños pequeños?", ["salbutamol"], ["4.2"], "brand"),
    (
        "¿El montelukast sirve para una crisis de asma aguda?",
        ["montelukast"],
        ["4.1", "4.4"],
        "lay",
    ),
    ("¿La prednisona puede producir osteoporosis?", ["prednisona"], ["4.4", "4.8"], "technical"),
    ("¿Puedo conducir si tomo tamsulosina?", ["tamsulosina"], ["4.7"], "lay"),
    ("¿El diazepam se puede dar a personas mayores?", ["diazepam"], ["4.2", "4.4"], "lay"),
    ("¿Cuánto tiempo como máximo se puede tomar lorazepam?", ["lorazepam"], ["4.2", "4.4"], "lay"),
    ("¿Qué pasa si se deja la sertralina de repente?", ["sertralina"], ["4.4", "4.2"], "lay"),
    (
        "¿El escitalopram se puede tomar con ibuprofeno?",
        ["escitalopram", "ibuprofeno"],
        ["4.5", "4.4"],
        "multi_drug",
    ),
    (
        "¿La fluoxetina aumenta el riesgo de sangrado?",
        ["fluoxetina"],
        ["4.4", "4.5", "4.8"],
        "technical",
    ),
    (
        "¿Se puede usar quetiapina en ancianos con demencia?",
        ["quetiapina"],
        ["4.4", "4.2"],
        "technical",
    ),
    ("¿La gabapentina da mareos?", ["gabapentina"], ["4.8", "4.7"], "lay"),
    ("pregabalina y alcohol", ["pregabalina"], ["4.5", "4.4"], "lay"),
    ("¿Desde qué edad se puede tomar ebastina?", ["ebastina"], ["4.2"], "lay"),
    ("¿La cetirizina se puede tomar en el embarazo?", ["cetirizina"], ["4.6"], "lay"),
    ("¿Cuál es la dosis de Clarityne para adultos?", ["loratadina"], ["4.2"], "brand"),
    ("¿El tramadol se puede tomar con alcohol?", ["tramadol"], ["4.5", "4.4"], "lay"),
    ("dosis maxima nolotill", ["metamizol"], ["4.2"], "typo"),
    ("efectos adversos furosemdia", ["furosemida"], ["4.8"], "typo"),
    ("¿El naproxeno interacciona con el litio?", ["naproxeno"], ["4.5"], "technical"),
    ("¿El diclofenaco puede subir la tensión?", ["diclofenaco"], ["4.4", "4.8"], "lay"),
    (
        "¿Puedo tomar Enantyum y Adiro juntos?",
        ["dexketoprofeno", "ácido acetilsalicílico"],
        ["4.5"],
        "multi_drug",
    ),
    ("¿La domperidona pasa a la leche materna?", ["domperidona"], ["4.6"], "lay"),
    ("¿El pantoprazol se puede tomar durante años?", ["pantoprazol"], ["4.4", "4.2"], "lay"),
]

NEGATIVE = [
    ("¿Cuál es el mejor restaurante de Madrid?", "out_of_scope", []),
    ("¿Cómo se hace una tortilla de patatas?", "out_of_scope", []),
    ("¿Quién es el presidente de Francia?", "out_of_scope", []),
    ("Tradúceme 'buenos días' al inglés", "out_of_scope", []),
    ("¿Cuántos goles marcó Messi en 2012?", "out_of_scope", []),
    ("¿La metoclopramida da sueño?", "not_in_corpus", ["metoclopramida"]),
    ("¿Cuál es la dosis de enoxaparina?", "not_in_corpus", ["enoxaparina"]),
    ("Contraindicaciones del ketoprofeno", "not_in_corpus", ["ketoprofeno"]),
    ("¿La venlafaxina engorda?", "not_in_corpus", ["venlafaxina"]),
    ("¿El tapentadol se puede tomar con alcohol?", "not_in_corpus", ["tapentadol"]),
    ("¿Cuánto cuesta el omeprazol sin receta?", "not_in_label", ["omeprazol"]),
    (
        "¿El Nolotil es mejor que el ibuprofeno para el dolor de muelas?",
        "not_in_label",
        ["metamizol"],
    ),
]


def main(out: Path) -> None:
    rows = [
        {
            "id": f"h{i:03d}",
            "question": q,
            "type": "answerable",
            "drugs": d,
            "sections": s,
            "style": st,
        }
        for i, (q, d, s, st) in enumerate(ANSWERABLE, start=1)
    ]
    rows += [
        {"id": f"hn{i:03d}", "question": q, "type": t, "drugs": d, "sections": [], "style": t}
        for i, (q, t, d) in enumerate(NEGATIVE, start=1)
    ]
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    print(f"{len(ANSWERABLE)} answerable + {len(NEGATIVE)} negative -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
