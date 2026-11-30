"""
Genera las vistas (cortes XY, uno por z) de todos los .mrc de data/tomogramas.

Estructura: replica la de data/tomogramas en data/vistas, con una carpeta por .mrc:
    data/tomogramas/sample_1/noisy.mrc      -> data/vistas/sample_1/noisy/vista_000.tif ...
    data/tomogramas/sample_1/membrane.mrc   -> data/vistas/sample_1/membrane/vista_000.tif ...
    data/tomogramas/sample_2.mrc            -> data/vistas/sample_2/vista_000.tif ...

- Los volúmenes de densidad (float) se guardan en float32, sin normalizar.
- Las máscaras / etiquetas (enteros) conservan su tipo (p. ej. uint16 con ids de
  instancia): NO se convierten a float para no estropear los ids.
- En cada carpeta se escribe meta.json (shape, vóxel en Å, dtype, origen).
- Si una carpeta ya tiene sus vistas se salta (OVERWRITE = True para rehacerla).

Uso: ejecutar el script (botón de VS Code o `python create_views.py`).
Las rutas se configuran en el bloque `if __name__ == "__main__"` del final.

Requiere: pip install mrcfile tifffile numpy
"""

import json
from pathlib import Path

import mrcfile
import numpy as np
import tifffile

BASE = Path(__file__).resolve().parent


def carpeta_destino(mrc: Path, entrada: Path, salida: Path) -> Path:
    """data/tomogramas/a/b.mrc -> data/vistas/a/b"""
    rel = mrc.relative_to(entrada).with_suffix("")
    return salida / rel


def ya_hecho(destino: Path, n_cortes: int) -> bool:
    return (destino / "meta.json").exists() and len(list(destino.glob("vista_*.tif"))) == n_cortes


def procesar(mrc_path: Path, destino: Path, overwrite: bool) -> None:
    # mmap: no carga el volumen entero en memoria; permissive: tolera cabeceras raras
    with mrcfile.mmap(mrc_path, mode="r", permissive=True) as mrc:
        vol = mrc.data
        if vol is None or vol.ndim != 3:
            print(f"  [saltado] {mrc_path.name}: no es un volumen 3D (shape={getattr(vol, 'shape', None)})")
            return

        nz, ny, nx = vol.shape
        # Carpeta completa -> se salta
        if not overwrite and ya_hecho(destino, nz):
            print(f"  [ya completa, se salta] {destino}")
            return

        es_entero = np.issubdtype(vol.dtype, np.integer)
        dtype_salida = vol.dtype if es_entero else np.float32
        voxel = mrc.voxel_size
        voxel_A = [float(voxel.x), float(voxel.y), float(voxel.z)]

        # No existe -> se crea; vacía -> se rellena; a medias (p. ej. ejecución
        # interrumpida) u overwrite -> se borran las vistas viejas y se rehace
        if not destino.exists():
            print(f"  [nueva] {destino}")
        destino.mkdir(parents=True, exist_ok=True)
        viejas = list(destino.glob("vista_*.tif"))
        if viejas:
            print(f"  [incompleta ({len(viejas)}/{nz}) o overwrite, se rehace]")
            for f in viejas:
                f.unlink()

        n_dig = max(3, len(str(nz - 1)))
        for z in range(nz):
            corte = np.asarray(vol[z], dtype=dtype_salida)
            tifffile.imwrite(destino / f"vista_{z:0{n_dig}d}.tif", corte)

        meta = {
            "origen": str(mrc_path.resolve()),
            "shape_zyx": [int(nz), int(ny), int(nx)],
            "voxel_A_xyz": voxel_A,
            "dtype_original": str(vol.dtype),
            "dtype_vistas": str(np.dtype(dtype_salida)),
            "tipo": "etiquetas" if es_entero else "densidad",
            "n_vistas": int(nz),
            "patron_nombre": f"vista_{{z:0{n_dig}d}}.tif",
        }
        if not es_entero:
            sub = np.asarray(vol[:: max(1, nz // 16)], dtype=np.float32)  # muestra para estadísticas
            meta["stats_aprox"] = {
                "media": float(sub.mean()),
                "std": float(sub.std()),
                "p1": float(np.percentile(sub, 1)),
                "p99": float(np.percentile(sub, 99)),
            }
        else:
            meta["ocupacion_aprox"] = float((np.asarray(vol[:: max(1, nz // 16)]) > 0).mean())

        (destino / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [ok] {nz} vistas {ny}x{nx} ({meta['tipo']}, {meta['dtype_vistas']}) -> {destino}")


def crear_vistas(entrada: Path, salida: Path, overwrite: bool = False) -> None:
    entrada, salida = Path(entrada).resolve(), Path(salida).resolve()
    if not entrada.exists():
        print(f"No existe la carpeta de entrada: {entrada}")
        return
    salida.mkdir(parents=True, exist_ok=True)

    mrcs = sorted(entrada.rglob("*.mrc"))  # todos los .mrc, también en subcarpetas
    if not mrcs:
        print(f"No hay .mrc en {entrada}")
        return

    print(f"{len(mrcs)} volúmenes en {entrada}")
    for i, m in enumerate(mrcs, 1):
        print(f"[{i}/{len(mrcs)}] {m.relative_to(entrada)}")
        try:
            procesar(m, carpeta_destino(m, entrada, salida), overwrite)
        except Exception as e:  # que un fichero roto no pare el resto
            print(f"  [error] {e}")


if __name__ == "__main__":
    ENTRADA = BASE / "data" / "tomogramas"
    SALIDA = BASE / "data" / "vistas"
    OVERWRITE = False  # True = rehace también las carpetas que ya están completas
    crear_vistas(ENTRADA, SALIDA, OVERWRITE)