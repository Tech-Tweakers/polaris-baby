#!/usr/bin/env python3
"""
Passo 2 da triagem — estatísticas do corpus limpo (dataset/clean/*.jsonl).

Reporta, para dimensionar o modelo:
- turnos por role e por projeto
- caracteres e "tokens" aproximados (~chars/4) totais e por role
- vocabulário de caracteres (tamanho + amostra) — relevante p/ o modelo char-level
- distribuição de tamanho de turno (mediana / p90 / max)
- período coberto (timestamps min/max)

Só leitura. Rode: python3 dataset/stats.py
"""
import json
import os
import glob
import statistics
from collections import Counter, defaultdict

CLEAN = os.path.join(os.path.dirname(__file__), "clean")


def approx_tokens(chars):
    return round(chars / 4)


def main():
    files = sorted(glob.glob(os.path.join(CLEAN, "*.jsonl")))
    if not files:
        print("Nada em clean/. Rode extract.py primeiro.")
        return

    per_project = defaultdict(lambda: Counter())      # proj -> {user, assistant}
    chars_by_role = Counter()
    turn_lengths = []
    charset = Counter()
    ts_min = ts_max = None
    total = 0

    for f in files:
        for line in open(f, encoding="utf-8"):
            o = json.loads(line)
            role = o["role"]
            text = o["text"]
            proj = o["project"]
            total += 1
            per_project[proj][role] += 1
            chars_by_role[role] += len(text)
            turn_lengths.append(len(text))
            charset.update(text)
            ts = o.get("ts")
            if ts:
                ts_min = ts if ts_min is None or ts < ts_min else ts_min
                ts_max = ts if ts_max is None or ts > ts_max else ts_max

    total_chars = sum(chars_by_role.values())

    print("=" * 60)
    print("CORPUS — Polaris dataset (turnos de texto limpos)")
    print("=" * 60)
    print(f"Turnos totais : {total:,}")
    print(f"  user        : {sum(p['user'] for p in per_project.values()):,}")
    print(f"  assistant   : {sum(p['assistant'] for p in per_project.values()):,}")
    print(f"Caracteres    : {total_chars:,}")
    print(f"  user        : {chars_by_role['user']:,}")
    print(f"  assistant   : {chars_by_role['assistant']:,}")
    print(f"~Tokens (c/4) : {approx_tokens(total_chars):,}")
    if ts_min:
        print(f"Período       : {ts_min}  →  {ts_max}")

    print("\n--- por projeto (user / assistant / total) ---")
    rows = sorted(per_project.items(), key=lambda kv: -sum(kv[1].values()))
    for proj, c in rows:
        tot = c["user"] + c["assistant"]
        print(f"  {tot:>6}  ({c['user']:>5}u / {c['assistant']:>5}a)  {proj}")

    print("\n--- tamanho de turno (caracteres) ---")
    tl = sorted(turn_lengths)
    q = statistics.quantiles(tl, n=10)
    print(f"  min {tl[0]}  |  mediana {int(statistics.median(tl))}  "
          f"|  p90 {int(q[8])}  |  max {tl[-1]:,}")

    print("\n--- vocabulário de caracteres (p/ modelo char-level) ---")
    print(f"  chars únicos : {len(charset):,}")
    top = "".join(ch for ch, _ in charset.most_common(30) if ch not in "\n\r\t")
    print(f"  mais comuns  : {top!r}")
    rare = [ch for ch, n in charset.items() if n <= 3]
    print(f"  raros (<=3x) : {len(rare)}  (emojis/unicode exótico — candidatos a normalizar)")


if __name__ == "__main__":
    main()
