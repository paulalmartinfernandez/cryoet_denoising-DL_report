"""
Ejecuta todos los notebooks uno detrás de otro (para dejarlo corriendo por la noche).

Para cada ejecución hace una copia del notebook con la configuración cambiada (p. ej. RNN = 'gru'),
la ejecuta entera y guarda el resultado, con todas sus salidas y figuras, en ejecutados/.
Si una ejecución falla, lo apunta en el log y sigue con la siguiente.

Uso (desde la carpeta del proyecto, con el entorno activado):
    python ejecutar_todo.py

Requiere: pip install nbclient nbformat
"""

import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

BASE = Path(__file__).resolve().parent
SALIDA = BASE / "ejecutados"
LOG = BASE / "ejecutar_todo.log"

# (notebook, nombre de la copia ejecutada, {variable: valor nuevo}). Cada notebook ya ejecuta todos sus experimentos.
COLA = [
    ("02_rnn_z.ipynb", "02_rnn", {}),
    ("03_atencion_transformer.ipynb", "03_atencion", {}),
    ("04_cpc_autosupervisado.ipynb", "04_cpc", {}),
]

PRUEBA = False   # True = 1 época y 5 pasos en todo, para comprobar en pocos minutos que la cadena funciona


def log(msg):
    linea = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(linea, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def cambiar_config(nb, cambios):
    """Sustituye 'VARIABLE = ...' al principio de una línea de código por el valor nuevo."""
    pendientes = set(cambios)                      # estas tienen que existir
    if PRUEBA:
        cambios = {**cambios, "EPOCAS": "1", "PASOS_POR_EPOCA": "5"}
    for celda in nb.cells:
        if celda.cell_type != "code":
            continue
        for var, valor in cambios.items():
            patron = rf"^({var}\s*=\s*)[^#\n]*?(\s*(#.*)?)$"
            nuevo, n = re.subn(patron, rf"\g<1>{valor}\g<2>", celda.source, count=1, flags=re.M)
            if n:
                celda.source = nuevo
                pendientes.discard(var)
    if pendientes:
        raise ValueError(f"no encontré en el notebook: {sorted(pendientes)}")


def ejecutar(nombre_nb, etiqueta, cambios):
    nb = nbformat.read(BASE / nombre_nb, as_version=4)
    cambiar_config(nb, cambios)
    cliente = NotebookClient(nb, timeout=None, kernel_name="python3",
                             resources={"metadata": {"path": str(BASE)}})   # rutas relativas desde la carpeta del proyecto
    try:
        cliente.execute()
    finally:
        nbformat.write(nb, SALIDA / f"{etiqueta}.ipynb")   # se guarda también si falla, para ver el error


if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    log(f"===== inicio ({len(COLA)} ejecuciones){' [PRUEBA]' if PRUEBA else ''} =====")
    t0 = time.time()
    for i, (nombre_nb, etiqueta, cambios) in enumerate(COLA, 1):
        log(f"[{i}/{len(COLA)}] {etiqueta}  ({nombre_nb} {cambios or ''})")
        ti = time.time()
        try:
            ejecutar(nombre_nb, etiqueta, cambios)
            log(f"    ok en {(time.time() - ti) / 60:.1f} min -> ejecutados/{etiqueta}.ipynb")
        except Exception as e:
            log(f"    ERROR en {etiqueta}: {type(e).__name__}: {str(e)[:300]}")
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(traceback.format_exc() + "\n")
    log(f"===== fin: {(time.time() - t0) / 60:.1f} min en total =====")
