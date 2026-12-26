# Release v1.0 — texto listo para GitHub Releases / Zenodo

**Tag:** `v1.0` · **Title:** `v1.0 — CPU simulator + defensive publication (E0-E13)`

## Body (pegar tal cual)

```
Defensive-publication release (CC0 1.0) of the architecture:

  "Arquitectura Biomimética de Gestión Jerárquica de Memoria y Carga
   Dinámica de Pesos Atomizados para Inferencia de Redes Neuronales en
   Hardware Restringido"

Biomimetic (Drosophila melanogaster) inference architecture for MoE models
on VRAM-constrained hardware: afferent stratum + VNC hot core resident in
VRAM, atomized cold experts in host RAM, Mushroom Body router (Kenyon cells,
MBON winner-take-all, online hierarchical counts), GABAergic prefetch veto
and weighted-LRU/LFRU replacement.

Contents
- sim/            discrete-event CPU simulator (Python + NumPy, no GPU)
- results/        experiments.csv (89 paired runs, matrix E0-E13) + resumen.md
- documento_defensivo.md/.pdf   full defensive disclosure (CC0)
- zenodo_metadata.json          deposit metadata

Headline results (30,000 paired tokens, PCIe 3.0 x16, 16 GB VRAM)
- hit rate 87.9% -> 96.3%, stall 1.180 -> 0.068 ms/token (17.4x)
- 1/4 of the VRAM for the same performance (proposed @1 GB = baseline @4 GB)
- realizable Mushroom Body router: 96.0% (~70% of the observable Bayes ceiling)

Reproduce:
  python sim/run_experiments.py     # matrix E0-E12
  python sim/run_e12b.py            # appends E12b/E13
  python sim/probe_rank.py bayes    # observable ceiling

License: CC0 1.0 Universal (LICENSE-CC0).
```

## Pasos Zenodo (cuenta del Socio)

1. Entra en https://zenodo.org → tu cuenta → **Settings → GitHub** → autoriza
   la integración (botón "Link GitHub account").
2. En la página de integración aparecen tus repos: activa el interruptor de
   **`Eremosisima/biomimetic-moe-memory`** (si no aparece aún, dilo y esperamos
   a que Zenodo lo sincronice — puede tardar unos minutos tras el primer push).
3. Avisa a Morgana: entonces creo el release `v1.0` con `gh release create`
   (el release dispara el depósito en Zenodo automáticamente).
4. Zenodo te enviará el DOI concept (`10.5281/zenodo.XXXXXXX`) — devuélvemelo
   para incrustarlo en el documento (§9) y en TD Commons.

Alternativa sin enlazar cuentas: subir `biomimetic-moe-memory-v1.zip` (73 KB)
manualmente en https://zenodo.org/upload usando `zenodo_metadata.json` como
guion de campos; el release de GitHub se publica después igual.
