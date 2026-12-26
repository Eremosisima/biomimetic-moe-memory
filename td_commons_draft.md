# Borrador TD Commons — Defensive Publications Series

Formulario: https://www.tdcommons.org/cgi/ir_submit.cgi?context=dpubs_series
(pegar los campos de abajo; subir `documento_defensivo.pdf` como documento)

---

## Title

```
Biomimetic Hierarchical Memory Management and Atomized Dynamic Weight Loading for Neural Network Inference on Constrained Hardware (Afferent Stratum/VNC/Mushroom Body/Central Complex, PCIe Demand-Capped Prefetch, GABAergic Veto, Weighted LFRU)
```

## Inventor(s)

```
Francisco J. Contreras Ruiz Velasco
```

## Abstract

```
This document is an enabling defensive publication and prior art disclosure of a biomimetic architecture for running large neural networks—especially Mixture-of-Experts (MoE) and other sparse models—on hardware with limited video memory (VRAM) and a bandwidth-constrained interconnect such as PCIe 3.0/4.0. The design maps the functional organization of the Drosophila melanogaster nervous system onto the memory hierarchy of an inference engine: an afferent stratum (embeddings and initial projection) permanently resident in VRAM; a peripheral nervous system / ventral nerve cord hot core of the most frequently activated experts also resident in VRAM; a Mushroom Body (Cuerpo Fungiforme) router with sparse Kenyon-cell projection (<5-10% simultaneous activation), MBON winner-take-all domain estimation, a familiarity memory bank computing novelty, and strictly causal online hierarchical conditional counts p(chunk|domain) = p(expert|domain) * p(chunk|expert); and a Central Complex holding statistically atomized low-frequency experts in host RAM, transferred on demand through a circular VRAM buffer. Post-training profiling over a calibration set classifies units by activation frequency and co-activation into monolithic hot blocks, thematic intermediate chunks, and atomic micro-chunks (1-64 units) with asymmetric quantization (4-8 bits resident, 1.58-3 bits cold). A DMA prefetch engine with a demand-capped budget (learned causal cold-chunk rate times lookahead times a tunable margin) and a GABAergic lateral-inhibition veto that aborts queued transfers when the resident path is confident; replacement uses a weighted LFRU utility U = alpha*frequency + beta*recency - delta*transfer-cost, where recency counts from last use so unused prefetches are evicted first. A discrete-event CPU simulator (Python/NumPy, paired 30,000-token workload, PCIe 3.0 x16 at 12.5 GB/s, 16 GB VRAM) validates the architecture: hit rate rises from 87.9% (monolithic experts + LRU baseline) to 96.3%, transfer stall drops from 1.180 to 0.068 ms/token (17.4x), and the proposed policy at 1 GB cache matches the baseline at 4 GB (quarter of the VRAM for the same performance). The realizable Mushroom Body router reaches 96.0% (about 70% of the observable Bayes ceiling; the noisy latent-topic oracle upper bound reaches 96.3%), and the veto aborts up to 700 GB of unnecessary prefetch under an aggressive budget without any accuracy cost. Full matrix E0-E13 (89 paired runs) is included as CSV.

All material is original project work to the extent documented and is intended for universal, free use and public-domain dedication (CC0 1.0 intent) of original works, subject to rights-holder consent and exclusion of any third-party materials; repository licensing state applies to each specific snapshot until dedication is executed. The work is simulation-based, not experimentally validated on silicon, and not certification-ready. No warranty, no freedom-to-operate guarantee, and no guarantee against third-party registration or pricing attempts are provided.

References: https://github.com/Eremosisima/biomimetic-moe-memory (commits b1c0af2, 148acaf, release v1.0); Zenodo Concept DOI [PENDIENTE — se rellena tras el release]; documento_defensivo.pdf (this submission).
```

## Recommended Citation (lo genera bepress; texto previsto)

```
Contreras Ruiz Velasco, Francisco J., "Biomimetic Hierarchical Memory Management and Atomized Dynamic Weight Loading for Neural Network Inference on Constrained Hardware (Afferent Stratum/VNC/Mushroom Body/Central Complex, PCIe Demand-Capped Prefetch, GABAergic Veto, Weighted LFRU)", Technical Disclosure Commons, (December 26, 2026)
https://www.tdcommons.org/dpubs_series/[PENDIENTE]
```

## Licencia

CC BY 4.0 (la que asigna la serie `dpubs_series`, igual que OPGPU 13254).

## Pasos de envío

1. Cuenta bepress con tu correo (si aún no la tienes: "My Account" → register).
2. Abrir https://www.tdcommons.org/cgi/ir_submit.cgi?context=dpubs_series
3. Pegar Title / Inventor / Abstract del borrador.
4. Subir `F:\ia\projects\neuromem-atomized\documento_defensivo.pdf` (9 páginas).
5. Submit → indexación automática (Google Patents incluido).
6. Devuélveme el número de artículo (`dpubs_series/XXXXX`) para incrustarlo
   en el documento (§9) y en el README, junto con el DOI de Zenodo.
