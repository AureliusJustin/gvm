#!/usr/bin/env python3
"""Reconstruct the authors' (unpublished) BurstGPT_adjust.csv from public BurstGPT_1.csv (v1.1).

Evidence (analysis/PHASE0_FINDINGS.md): the authors' October 2025 vLLM result JSONs replay
BurstGPT_1.csv rows with Response tokens > 0 from *all* models (ChatGPT + GPT-4) in file
order; input lengths match 99.7-99.8% request-for-request, implied time scale ~199.
The artifact's benchmark (apps/benchmark/benchmark_serving.py) keeps only Model == "GPT-4"
rows with Response tokens > 0, so the adjusted file must relabel every row as GPT-4.

Usage: make_burstgpt_adjust.py BurstGPT_1.csv BurstGPT_adjust.csv
"""
import csv
import sys

src, dst = sys.argv[1], sys.argv[2]
kept = dropped = 0
with open(src, newline="") as fin, open(dst, "w", newline="") as fout:
    reader = csv.DictReader(fin)
    writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
    writer.writeheader()
    for row in reader:
        if int(row["Response tokens"]) <= 0:
            dropped += 1
            continue
        row["Model"] = "GPT-4"
        writer.writerow(row)
        kept += 1
print(f"kept {kept} rows, dropped {dropped} failed rows -> {dst}")
