#!/usr/bin/env python3
"""
Dataset GALINHA — operador único do domínio hen (trader + holder + rpc).

Filosofia (lição do XCT-4B original + round 1 do skills):
- Distribuição ESTREITA e PROFUNDA: um domínio, todo o material dele.
- O modelo interioriza CONCEITO, não recita string. O treino grava o gesto
  e o modelo de mundo; o literal (paths, comandos da vez) vem do prompt.
- Variações de pergunta por fato: o mesmo conceito visto de N ângulos é o
  que assenta o gesto (o XCT original repetia o protocolo 501x).

Fontes (tudo local, nada destrutivo):
- ~/skills/hen-*.md                     (playbooks operacionais)
- ~/dev/golang/hen-trader-v1/**/*.md    (docs do motor: docs/, k8s/, READMEs)
- ~/dev/golang/hen-holder-v1/**/*.md
- ~/dev/golang/hen-rpc-v1/**/*.md
- dataset/domains/hen-trader/*.jsonl na Blacksun (pares já curados: 358+120)
  -> trazer antes com scp, colocar em hen-seed/ ao lado deste script.

Famílias de pares:
  qa        — pergunta natural de operador -> seção do doc (reformulada em
              vários ângulos: "como", "o que", "por que", "quando")
  command   — intenção -> bloco de comando literal
  glossary  — termo -> definição (do 08-glossario e afins)
  seed      — pares curados existentes (memories + train), passado adiante

Uso:
    python3 build_galinha_dataset.py --out train.jsonl --stats
"""
import argparse
import glob
import json
import os
import re

HOME = os.path.expanduser("~")
SOURCES = [
    os.path.join(HOME, "skills", "hen-trader.md"),
    os.path.join(HOME, "skills", "hen-holder.md"),
    os.path.join(HOME, "skills", "hen-rpc.md"),
    os.path.join(HOME, "skills", "hen-box-hardened.md"),
]
SOURCE_GLOBS = [
    os.path.join(HOME, "dev/golang/hen-trader-v1/**/*.md"),
    os.path.join(HOME, "dev/golang/hen-holder-v1/**/*.md"),
    os.path.join(HOME, "dev/golang/hen-rpc-v1/**/*.md"),
]
EXCLUDE = ("txai-cache", "node_modules", "/archive/", "/research/")
SEED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hen-seed")

DOC_CAP = 2200   # chars por resposta (janela 1024 do trainer comporta ~800 toks)


def read_sources():
    files = list(SOURCES)
    for g in SOURCE_GLOBS:
        files += glob.glob(g, recursive=True)
    seen, out = set(), []
    for f in sorted(set(files)):
        if any(x in f for x in EXCLUDE) or f in seen:
            continue
        seen.add(f)
        try:
            src = open(f, encoding="utf-8").read()
        except OSError:
            continue
        if len(src.strip()) < 80:
            continue
        out.append((f, src))
    return out


def strip_frontmatter(src):
    return re.sub(r"^---\n.*?\n---\n", "", src, flags=re.S)


def split_sections(body):
    """Divide em seções por ## e ### — granularidade de FATO, não de doc."""
    parts = re.split(r"^(#{2,3}) (.+)$", body, flags=re.M)
    sections = []
    pre = parts[0].strip()
    if len(pre) > 120:
        sections.append(("visão geral", pre))
    i = 1
    while i + 2 < len(parts) + 1 and i + 2 <= len(parts):
        title = parts[i + 1].strip()
        text = parts[i + 2].strip() if i + 2 < len(parts) else ""
        if len(text) > 60:
            sections.append((title, text))
        i += 3
    return sections


def clean(t):
    return re.sub(r"^[^\w(]+", "", t).strip()


def doc_label(path):
    if "/skills/" in path:
        return "skill " + os.path.splitext(os.path.basename(path))[0]
    rel = path.split("/dev/golang/")[-1]
    return rel


def questions_for(title, text):
    """Variações de pergunta pro MESMO fato — o gesto visto de N ângulos."""
    t = clean(title)
    tl = t.lower()
    qs = [f"[galinha] {t} — como funciona?"]
    if re.search(r"\b(stop|resume|start|deploy|reset|tune|see|logs?|state)\b", tl):
        qs.append(f"[galinha] Preciso executar: {t}. Qual o procedimento?")
    if re.search(r"\b(por que|why|filosofia|princípio|regra)\b", tl) or "nunca" in text.lower()[:200]:
        qs.append(f"[galinha] Por que {tl}?")
    if re.search(r"\b(gate|freeze|regime|sweep|deep|veio|struck|dud|recovered|baseline|recompos|rebalanc)\b", tl + " " + text.lower()[:150]):
        qs.append(f"[galinha] O que é {t} e quando atua?")
    qs.append(f"[galinha] Me explica: {t}.")
    return qs


def gen_qa(label, sections):
    ex = []
    for title, text in sections:
        if len(text) > DOC_CAP:
            text = text[:DOC_CAP].rsplit("\n", 1)[0] + "\n[...]"
        out = f"(fonte: {label})\n\n{text}"
        for q in questions_for(title, text):
            ex.append({"input": q, "output": out,
                       "_topic": "galinha_qa", "_skill": "hen"})
    return ex


def gen_commands(label, sections):
    ex = []
    for title, text in sections:
        for lang, code in re.findall(r"```(\w*)\n(.*?)```", text, re.S):
            code = code.strip()
            if not code or len(code) > 1200:
                continue
            comments = re.findall(r"^#\s*(.+)$", code, re.M)
            intent = comments[0] if comments else clean(title)
            ex.append({
                "input": f"[galinha] Preciso executar: {intent}. Qual o comando?",
                "output": f"```{lang or 'bash'}\n{code}\n```",
                "_topic": "galinha_command", "_skill": "hen",
            })
    return ex


def gen_glossary(text):
    """08-glossario: TABELA markdown | termo | o que é | nome no código |."""
    ex = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|") or "---" in s or "Termo" in s:
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 3 and len(cells[0]) > 1 and len(cells[1]) > 8:
            term = re.sub(r"\*\*", "", cells[0])
            definition, code_name = cells[1], cells[2]
            ex.append({"input": f"[galinha] O que significa \"{term}\"?",
                       "output": f"{term}: {definition}. No código e nos dados: {code_name}.",
                       "_topic": "galinha_glossary", "_skill": "hen"})
            # ângulo reverso: do nome no código pro conceito (o operador vê os dois)
            if "`" in code_name:
                code_term = re.findall(r"`([^`]+)`", code_name)[0]
                ex.append({"input": f"[galinha] Nos logs apareceu \"{code_term}\". O que é isso?",
                           "output": f"{code_term} é o nome no código de {term}: {definition}.",
                           "_topic": "galinha_glossary", "_skill": "hen"})
    return ex


def load_seeds():
    ex = []
    for f in sorted(glob.glob(os.path.join(SEED_DIR, "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "input" in o and "output" in o:
                ex.append({"input": o["input"], "output": o["output"],
                           "_topic": "galinha_seed", "_skill": "hen"})
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train.jsonl")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    examples = []
    per_doc = {}
    for path, src in read_sources():
        body = strip_frontmatter(src)
        label = doc_label(path)
        sections = split_sections(body)
        ex = gen_qa(label, sections) + gen_commands(label, sections)
        if "glossario" in path.lower():
            ex += gen_glossary(body)
        per_doc[label] = len(ex)
        examples += ex
    seeds = load_seeds()
    examples += seeds

    # dedup exato de input (docs se repetem entre skill e repo)
    seen, uniq = set(), []
    for e in examples:
        k = e["input"]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(e)

    with open(args.out, "w", encoding="utf-8") as out:
        for e in uniq:
            out.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"{len(uniq)} exemplos ({len(examples) - len(uniq)} duplicados removidos) -> {args.out}")
    if args.stats:
        from collections import Counter
        print("por tipo:", dict(Counter(e["_topic"] for e in uniq)))
        print(f"seeds curados: {len(seeds)}")
        for k, v in sorted(per_doc.items(), key=lambda kv: -kv[1])[:15]:
            print(f"  {v:>4}  {k}")
        sizes = sorted(len(e["input"]) + len(e["output"]) for e in uniq)
        print(f"chars: mediana {sizes[len(sizes)//2]}, p90 {sizes[int(len(sizes)*0.9)]}, max {sizes[-1]}")


if __name__ == "__main__":
    main()