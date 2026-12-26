"""Regenerate results/resumen.md from results/experiments.csv (no re-run)."""
import csv
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
csv_path = os.path.join(OUT, "experiments.csv")
md_path = os.path.join(OUT, "resumen.md")

with open(csv_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))


def cell(r, key, fmt="{:.3f}"):
    v = r.get(key, "")
    if v in (None, "", "None"):
        return "-"
    try:
        return fmt.format(float(v))
    except ValueError:
        return str(v)


with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Resultados del simulador CPU (30 000 tokens, trabajo pareado)\n\n")
    f.write("Políticas: `baseline` = expertos monolíticos + LRU; `proposed` = "
            "chunks atomizados + LFRU ponderado + prefetch + veto GABAérgico. "
            "Router de prefetch: `oracle` = cota superior (tema latente ruidoso, "
            "no implementable), `fly` = Cuerpo Fungiforme realizable (Kenyon "
            "cells + MBON + conteos en línea, sin acceso al futuro).\n\n")
    f.write("| exp | política | router | chunk | cache GB | hit resid. | stall ms/tok "
            "| tok/s est | MB demanda/tok | prefetch útil % | novedad | veto MB | thrash |\n")
    f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n".format(
            r["experiment"], r["policy"], r.get("router") or "-",
            r["chunk_units"], r["cache_gb"],
            cell(r, "hit_rate_resident_only"),
            cell(r, "stall_ms_per_token"),
            cell(r, "tokens_per_s_est", "{:.1f}"),
            cell(r, "demand_mb_per_token", "{:.2f}"),
            cell(r, "prefetch_usefulness"),
            cell(r, "mean_novelty"),
            cell(r, "saved_veto_mb", "{:.0f}"),
            cell(r, "thrash", "{:.0f}")))
print(f"Wrote {md_path} ({len(rows)} rows)")
