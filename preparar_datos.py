"""
Preparación de datos para el DL Report (solo denoising, todavía sin anotaciones).

Paso 1 - COMPROBAR: lee data/vistas, revisa que cada muestra está completa y
         genera figuras para ver las vistas con el contraste bien puesto.
Paso 2 - SPLITS:    reparte las muestras en train / val / test POR TOMOGRAMA
         (nunca por vistas: las vistas vecinas se parecen y habría fuga).
Paso 3 - DATASET:   normaliza cada tomograma y lo guarda como un único .npy
         (z, y, x), más una tabla con las posiciones de los parches.

Estructura esperada (la que crea create_views.py):
    data/vistas/sample_1/vista_000.tif ...      <- tomograma ruidoso
    data/vistas/sample_1_GT/vista_000.tif ...   <- su GT limpio (opcional)

Salidas:
    data/comprobacion/*.png         figuras del paso 1
    data/splits.json                reparto del paso 2 (no se sobrescribe)
    data/procesado/<muestra>/noisy.npy, gt.npy, norm.json
    data/procesado/parches.csv      una fila por parche: muestra, split, z, y, x

Uso: ejecutar el script. La configuración está en el bloque del final.
Requiere: numpy, tifffile, matplotlib, pandas
"""

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # solo guardamos figuras, no abrimos ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

BASE = Path(__file__).resolve().parent
SUFIJO_GT = "_GT"


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def listar_muestras(vistas: Path) -> dict:
    """Devuelve {muestra: {"noisy": carpeta, "gt": carpeta o None}}."""
    carpetas = sorted(c for c in vistas.iterdir() if c.is_dir() and any(c.glob("vista_*.tif")))
    muestras = {}
    for c in carpetas:
        if not c.name.endswith(SUFIJO_GT):
            muestras[c.name] = {"noisy": c, "gt": None}
    for c in carpetas:
        if c.name.endswith(SUFIJO_GT):
            base = c.name[: -len(SUFIJO_GT)]
            if base in muestras:
                muestras[base]["gt"] = c
            else:
                print(f"  [aviso] {c.name} no tiene muestra ruidosa '{base}'")
    return muestras


def cargar_volumen(carpeta: Path) -> np.ndarray:
    """Apila vista_000.tif, vista_001.tif... en un array (z, y, x) float32."""
    ficheros = sorted(carpeta.glob("vista_*.tif"))
    return np.stack([tifffile.imread(f) for f in ficheros]).astype(np.float32)


def contraste(img: np.ndarray) -> tuple:
    """Límites p1-p99 para mostrar una imagen (si no, el ruido extremo lo aplasta todo)."""
    return np.percentile(img, 1), np.percentile(img, 99)


# --------------------------------------------------------------------------
# Paso 1: comprobar
# --------------------------------------------------------------------------
def paso1_comprobar(vistas: Path, dir_figs: Path) -> dict:
    print("\n=== PASO 1: comprobar vistas ===")
    muestras = listar_muestras(vistas)
    if not muestras:
        raise SystemExit(f"No hay muestras en {vistas}")
    dir_figs.mkdir(parents=True, exist_ok=True)

    filas, perfiles, centrales = [], {}, {}
    for nombre, rutas in muestras.items():
        vol = cargar_volumen(rutas["noisy"])
        meta = json.loads((rutas["noisy"] / "meta.json").read_text(encoding="utf-8"))
        nz, ny, nx = vol.shape

        fila = {
            "muestra": nombre,
            "n_vistas": nz,
            "tamaño": f"{ny}x{nx}",
            "voxel_A": round(meta.get("voxel_A_xyz", [np.nan])[0], 2),
            "media": round(float(vol.mean()), 3),
            "std": round(float(vol.std()), 3),
            "tiene_GT": rutas["gt"] is not None,
            "completa": nz == meta.get("n_vistas", nz),
        }

        gt = None
        if rutas["gt"] is not None:
            gt = cargar_volumen(rutas["gt"])
            fila["GT_misma_forma"] = gt.shape == vol.shape
            if gt.shape != vol.shape:
                print(f"  [ERROR] {nombre}: ruidoso {vol.shape} vs GT {gt.shape}")
                gt = None
        filas.append(fila)

        # Desviación típica de cada vista: los extremos en z suelen estar vacíos
        perfiles[nombre] = vol.std(axis=(1, 2))
        centrales[nombre] = vol[nz // 2]

        # Figura por muestra: 3 vistas (25 %, 50 %, 75 % de z); fila 2 = GT si existe
        zs = [nz // 4, nz // 2, 3 * nz // 4]
        n_filas = 2 if gt is not None else 1
        fig, ejes = plt.subplots(n_filas, 3, figsize=(12, 4 * n_filas), squeeze=False)
        for j, z in enumerate(zs):
            lo, hi = contraste(vol[z])
            ejes[0, j].imshow(vol[z], cmap="gray", vmin=lo, vmax=hi)
            ejes[0, j].set_title(f"{nombre} ruidosa, z={z}")
            if gt is not None:
                lo, hi = contraste(gt[z])
                ejes[1, j].imshow(gt[z], cmap="gray", vmin=lo, vmax=hi)
                ejes[1, j].set_title(f"{nombre} GT, z={z}")
        for e in ejes.ravel():
            e.axis("off")
        fig.tight_layout()
        fig.savefig(dir_figs / f"{nombre}.png", dpi=100)
        plt.close(fig)
        print(f"  [ok] {nombre}: {nz} vistas {ny}x{nx}, GT={'sí' if gt is not None else 'NO'}")

    # Tabla resumen
    tabla = pd.DataFrame(filas)
    print("\n" + tabla.to_string(index=False))
    tabla.to_csv(dir_figs / "resumen.csv", index=False)

    # Todas las muestras juntas (vista central): útil para la memoria
    fig, ejes = plt.subplots(1, len(centrales), figsize=(4 * len(centrales), 4), squeeze=False)
    for e, (nombre, img) in zip(ejes[0], centrales.items()):
        lo, hi = contraste(img)
        e.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        e.set_title(nombre)
        e.axis("off")
    fig.tight_layout()
    fig.savefig(dir_figs / "todas_las_muestras.png", dpi=100)
    plt.close(fig)

    # Perfil en z
    fig, e = plt.subplots(figsize=(8, 4))
    for nombre, p in perfiles.items():
        e.plot(p, label=nombre)
    e.set_xlabel("z (vista)")
    e.set_ylabel("desviación típica de la vista")
    e.set_title("Contenido por vista: los extremos planos suelen estar vacíos")
    e.legend()
    e.grid(True)
    fig.tight_layout()
    fig.savefig(dir_figs / "perfil_z.png", dpi=100)
    plt.close(fig)

    # Avisos
    if tabla["n_vistas"].nunique() > 1 or tabla["tamaño"].nunique() > 1:
        print("\n  [aviso] Las muestras no tienen todas el mismo tamaño (no es grave si usamos parches).")
    sin_gt = tabla.loc[~tabla["tiene_GT"], "muestra"].tolist()
    if sin_gt:
        print(f"\n  [aviso] Sin GT: {sin_gt}. Para medir PSNR/SSIM hace falta al menos en val y test.")
    print(f"\n  Figuras en {dir_figs}")
    return muestras


# --------------------------------------------------------------------------
# Paso 2: splits por tomograma
# --------------------------------------------------------------------------
def paso2_splits(muestras: dict, fichero: Path, n_val: int, n_test: int, semilla: int) -> dict:
    print("\n=== PASO 2: reparto train / val / test ===")
    if fichero.exists():
        splits = json.loads(fichero.read_text(encoding="utf-8"))
        print(f"  Ya existe {fichero.name}, se reutiliza (el test no debe cambiar nunca).")
    else:
        # val y test se eligen entre las muestras con GT (para poder medir PSNR/SSIM)
        con_gt = sorted(m for m, r in muestras.items() if r["gt"] is not None)
        sin_gt = sorted(m for m, r in muestras.items() if r["gt"] is None)
        if len(con_gt) < n_val + n_test:
            print(f"  [aviso] Solo {len(con_gt)} muestras con GT: val/test se eligen entre todas.")
            con_gt, sin_gt = sorted(muestras), []
        rng = random.Random(semilla)
        rng.shuffle(con_gt)
        splits = {
            "test": sorted(con_gt[:n_test]),
            "val": sorted(con_gt[n_test:n_test + n_val]),
            "train": sorted(con_gt[n_test + n_val:] + sin_gt),
            "semilla": semilla,
        }
        fichero.write_text(json.dumps(splits, indent=2), encoding="utf-8")
        print(f"  Guardado {fichero}")

    nuevas = set(muestras) - set(splits["train"] + splits["val"] + splits["test"])
    if nuevas:
        print(f"  [aviso] Muestras nuevas sin split: {sorted(nuevas)}. Añádelas a mano a 'train'.")
    for k in ("train", "val", "test"):
        print(f"  {k:5s}: {splits[k]}")
    return splits


# --------------------------------------------------------------------------
# Paso 3: normalizar, guardar .npy y tabla de parches
# --------------------------------------------------------------------------
def normalizar(vol: np.ndarray) -> tuple:
    """Recorta a p1-p99 y estandariza (media 0, std 1). Cada tomograma por separado,
    porque la escala de intensidades puede cambiar de uno a otro."""
    p1, p99 = np.percentile(vol[::4], [1, 99])  # 1 de cada 4 vistas basta para estimarlos
    vol = np.clip(vol, p1, p99)
    media, std = float(vol.mean()), float(vol.std())
    return ((vol - media) / std).astype(np.float32), {"p1": float(p1), "p99": float(p99),
                                                      "media": media, "std": std}


def paso3_dataset(muestras: dict, splits: dict, salida: Path, parche: int, paso: int) -> None:
    print("\n=== PASO 3: dataset ===")
    salida.mkdir(parents=True, exist_ok=True)
    split_de = {m: k for k in ("train", "val", "test") for m in splits[k]}

    filas = []
    for nombre, rutas in muestras.items():
        if nombre not in split_de:
            print(f"  [saltada] {nombre}: no está en splits.json")
            continue
        dest = salida / nombre
        dest.mkdir(exist_ok=True)

        # Volumen ruidoso (si ya está guardado, no se rehace)
        f_noisy = dest / "noisy.npy"
        norm = json.loads((dest / "norm.json").read_text()) if (dest / "norm.json").exists() else {}
        if f_noisy.exists():
            forma = np.load(f_noisy, mmap_mode="r").shape
            print(f"  [ya existe] {nombre}/noisy.npy {forma}")
        else:
            vol, norm["noisy"] = normalizar(cargar_volumen(rutas["noisy"]))
            np.save(f_noisy, vol)
            forma = vol.shape
            print(f"  [ok] {nombre}/noisy.npy {forma}")

        # GT (normalizado por separado: no tiene CTF y su escala es distinta)
        f_gt = dest / "gt.npy"
        if rutas["gt"] is not None and not f_gt.exists():
            gt, norm["gt"] = normalizar(cargar_volumen(rutas["gt"]))
            np.save(f_gt, gt)
            print(f"  [ok] {nombre}/gt.npy")
        (dest / "norm.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")

        # Posiciones de los parches (esquina superior izquierda) en una rejilla
        nz, ny, nx = forma
        for z in range(nz):
            for y in range(0, ny - parche + 1, paso):
                for x in range(0, nx - parche + 1, paso):
                    filas.append((nombre, split_de[nombre], f_gt.exists(), z, y, x))

    tabla = pd.DataFrame(filas, columns=["muestra", "split", "tiene_gt", "z", "y", "x"])
    tabla.to_csv(salida / "parches.csv", index=False)
    (salida / "config_parches.json").write_text(
        json.dumps({"parche": parche, "paso": paso}, indent=2), encoding="utf-8")

    print(f"\n  Parches de {parche}x{parche} con paso {paso}:")
    print(tabla.groupby("split").agg(muestras=("muestra", "nunique"), parches=("z", "size"),
                                     con_gt=("tiene_gt", "sum")).to_string())
    print(f"\n  Tabla en {salida / 'parches.csv'}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    # ---- Configuración ----
    VISTAS = BASE / "data" / "vistas"
    FIGURAS = BASE / "data" / "comprobacion"
    SPLITS = BASE / "data" / "splits.json"
    PROCESADO = BASE / "data" / "procesado"
    N_VAL, N_TEST, SEMILLA = 1, 1, 0
    PARCHE, PASO = 64, 32
    PASOS = [1, 2, 3]  # quita pasos de la lista si solo quieres ejecutar algunos
    # -----------------------

    muestras = paso1_comprobar(VISTAS, FIGURAS) if 1 in PASOS else listar_muestras(VISTAS)
    if 2 in PASOS or 3 in PASOS:
        splits = paso2_splits(muestras, SPLITS, N_VAL, N_TEST, SEMILLA)
    if 3 in PASOS:
        paso3_dataset(muestras, splits, PROCESADO, PARCHE, PASO)