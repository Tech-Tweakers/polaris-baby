#!/usr/bin/env python3
"""
Dataset de skills — operador por domínio, destilado de ~/skills/*.md.

Cada skill É um domínio operacional destilado (playbook + comandos + traps).
Este gerador minera deterministicamente (sem teacher ainda) pares input/output
no formato do trainer LoRA do polaris-v3-llm (lora/train.py):

    {"input": ..., "output": ..., "_topic": ..., "_skill": ...}

Famílias de exemplos:
  routing   — pedido natural -> qual skill carregar e por quê (da description)
  command   — intenção ("ver o estado do trader") -> bloco de comando real
  section   — pergunta sobre uma seção -> conteúdo da seção (conhecimento)
  trap      — regras/traps ("o que NUNCA fazer") -> as regras da skill

O input carrega o contexto mínimo do operador; o output é o que o modelo
deve emitir. Nada de alucinação: todo output vem LITERAL da skill.

Uso:
    python3 build_skills_dataset.py --skills ~/skills --out train.jsonl
    python3 build_skills_dataset.py --skills ~/skills --out train.jsonl --stats
"""
import argparse
import glob
import json
import os
import re
import sys


def parse_frontmatter(src):
    m = re.match(r"^---\n(.*?)\n---\n", src, re.S)
    if not m:
        return {}, src
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, src[m.end():]


def split_sections(body):
    """[(titulo_h2, texto_da_secao)] — inclui o preâmbulo como seção 'geral'."""
    parts = re.split(r"^## (.+)$", body, flags=re.M)
    sections = []
    preamble = parts[0].strip()
    if preamble:
        sections.append(("geral", preamble))
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if text:
            sections.append((title, text))
    return sections


def code_blocks(text):
    return [(lang or "bash", code.strip())
            for lang, code in re.findall(r"```(\w*)\n(.*?)```", text, re.S)
            if code.strip()]


def first_sentence(text, cap=400):
    text = text.strip()
    m = re.search(r"^(.+?[.!?])(\s|$)", text, re.S)
    s = m.group(1) if m else text
    return s[:cap].strip()


def clean_title(title):
    # remove emojis/prefixos decorativos: "👀 SEE (read-only — always safe)" -> "SEE ..."
    return re.sub(r"^[^\w(]+", "", title).strip()


def intent_from_title(skill_name, title):
    """Pergunta natural de operador a partir do título da seção."""
    t = clean_title(title)
    return f"[skill: {skill_name}] Como faço: {t}?"


def gen_routing(name, meta, all_skills):
    desc = meta.get("description", "")
    if not desc:
        return []
    ex = []
    # pedido -> roteamento
    ex.append({
        "input": f"Tenho uma tarefa: {first_sentence(desc)} Qual skill carrego e o que ela cobre?",
        "output": f"Carrego a skill `{name}`. {desc}",
        "_topic": "skill_routing", "_skill": name,
    })
    # reconhecimento pelo nome
    ex.append({
        "input": f"O que a skill `{name}` faz? Quando devo usá-la?",
        "output": desc,
        "_topic": "skill_routing", "_skill": name,
    })
    return ex


def gen_commands(name, sections):
    ex = []
    for title, text in sections:
        blocks = code_blocks(text)
        if not blocks:
            continue
        t = clean_title(title) if title != "geral" else "os comandos principais"
        for lang, code in blocks:
            # bloco gigante vira exemplo só se razoável pro contexto de 1024
            if len(code) > 1500:
                continue
            # comentários do bloco dão a intenção; senão usa o título
            comments = re.findall(r"^#\s*(.+)$", code, re.M)
            intent = comments[0] if comments else t
            ex.append({
                "input": f"[skill: {name}] Preciso executar: {intent} ({t}). Qual o comando?",
                "output": f"```{lang}\n{code}\n```",
                "_topic": "skill_command", "_skill": name,
            })
    return ex


def gen_sections(name, sections):
    ex = []
    for title, text in sections:
        if title == "geral":
            continue
        # seção muito longa: fica pros pares de comando/regra; conhecimento até ~1800c
        if len(text) > 1800:
            text = text[:1800].rsplit("\n", 1)[0] + "\n[...]"
        ex.append({
            "input": intent_from_title(name, title),
            "output": text,
            "_topic": "skill_knowledge", "_skill": name,
        })
    return ex


def gen_traps(name, body):
    """Linhas de regra: NEVER/NAO/não/tofu — o que não fazer."""
    ex = []
    rules = []
    for line in body.splitlines():
        s = line.strip()
        if re.match(r"^[-*] ", s) and re.search(
                r"\b(NEVER|Never|never|NUNCA|never|Do not|Don't|do NOT|NOT)\b", s):
            rules.append(s)
    if len(rules) >= 2:
        out = "\n".join(rules[:12])
        ex.append({
            "input": f"[skill: {name}] Quais as regras do que NUNCA fazer nesse domínio?",
            "output": out,
            "_topic": "skill_traps", "_skill": name,
        })
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", default=os.path.expanduser("~/skills"))
    ap.add_argument("--out", default="train.jsonl")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.skills, "*.md")))
    all_examples = []
    per_skill = {}
    for f in files:
        src = open(f, encoding="utf-8").read()
        meta, body = parse_frontmatter(src)
        name = meta.get("name") or os.path.splitext(os.path.basename(f))[0]
        sections = split_sections(body)
        ex = []
        ex += gen_routing(name, meta, files)
        ex += gen_commands(name, sections)
        ex += gen_sections(name, sections)
        ex += gen_traps(name, body)
        # subpáginas (audit/door-N.md etc): conhecimento puro
        subdir = os.path.join(args.skills, name)
        if os.path.isdir(subdir):
            for sub in sorted(glob.glob(os.path.join(subdir, "*.md"))):
                ssrc = open(sub, encoding="utf-8").read()
                smeta, sbody = parse_frontmatter(ssrc)
                subname = os.path.splitext(os.path.basename(sub))[0]
                for title, text in split_sections(sbody):
                    if len(text) > 1800:
                        text = text[:1800].rsplit("\n", 1)[0] + "\n[...]"
                    ex.append({
                        "input": f"[skill: {name}/{subname}] {clean_title(title) if title != 'geral' else 'conteúdo da página'}",
                        "output": text,
                        "_topic": "skill_page", "_skill": name,
                    })
        per_skill[name] = len(ex)
        all_examples += ex

    with open(args.out, "w", encoding="utf-8") as out:
        for e in all_examples:
            out.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"{len(all_examples)} exemplos -> {args.out}")
    if args.stats:
        from collections import Counter
        topics = Counter(e["_topic"] for e in all_examples)
        print("por tipo:", dict(topics))
        for k, v in sorted(per_skill.items(), key=lambda kv: -kv[1]):
            print(f"  {v:>4}  {k}")
        sizes = sorted(len(e["input"]) + len(e["output"]) for e in all_examples)
        print(f"chars input+output: mediana {sizes[len(sizes)//2]}, p90 {sizes[int(len(sizes)*0.9)]}, max {sizes[-1]}")


if __name__ == "__main__":
    main()