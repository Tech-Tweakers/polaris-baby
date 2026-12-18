#!/usr/bin/env python3
"""
Passo 1 da triagem — extrai turnos de conversa dos .jsonl crus.

Varre dataset/raw/<projeto>/**.jsonl e produz, por projeto, um .jsonl limpo em
dataset/clean/<projeto>.jsonl com um objeto por turno:

    {"role": "user"|"assistant", "text": "...", "kind": "...",
     "project": "...", "session": "...", "ts": "...",
     "cwd": "...", "branch": "...", "sidechain": bool}

Distinções importantes:
- Só blocos de `text` viram `text`. tool_use/tool_result NÃO são fala humana/modelo;
  são resumidos em `kind` mas não poluem o texto.
- Um turno user que só carrega tool_result é marcado kind="tool_result" e text vazio
  (não é o Andreh falando — é retorno de ferramenta).
- Turnos sem nenhum texto real são descartados do output (contados em stats).

Nada é destrutivo: lê raw/, escreve clean/. Rode: python3 dataset/extract.py
"""
import json
import os
import glob
import re
import sys

RAW = os.path.join(os.path.dirname(__file__), "raw")
CLEAN = os.path.join(os.path.dirname(__file__), "clean")

# Blocos injetados pelo harness (não são fala humana nem do modelo).
# Removidos do texto; se o turno ficar vazio depois, ele é descartado.
HARNESS_PATTERNS = [
    re.compile(r"<ide_opened_file>.*?</ide_opened_file>", re.S),
    re.compile(r"<ide_selection>.*?</ide_selection>", re.S),
    re.compile(r"<ide_diagnostics>.*?</ide_diagnostics>", re.S),
    re.compile(r"<system-reminder>.*?</system-reminder>", re.S),
    re.compile(r"<command-name>.*?</command-name>", re.S),
    re.compile(r"<command-message>.*?</command-message>", re.S),
    re.compile(r"<command-args>.*?</command-args>", re.S),
    re.compile(r"<local-command-stdout>.*?</local-command-stdout>", re.S),
    re.compile(r"<local-command-caveat>.*?</local-command-caveat>", re.S),
    re.compile(r"<task-notification>.*?</task-notification>", re.S),
    # tags de abertura órfãs (sem fechamento capturado)
    re.compile(r"</?(?:ide_[a-z_]+|system-reminder|command-[a-z]+|"
               r"local-command-[a-z]+|task-notification)>", re.S),
    re.compile(r"^\s*Caveat:.*$", re.M),
]


def strip_harness(text):
    for pat in HARNESS_PATTERNS:
        text = pat.sub("", text)
    return text.strip()

# tipos de linha que nunca são conversa
SKIP_TYPES = {
    "queue-operation", "file-history-snapshot", "ai-title",
    "attachment", "mode", "last-prompt", "system",
}


def blocks(content):
    """Normaliza content (str ou lista) numa lista de blocos-dict."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    return []


def extract_turn(obj):
    """Retorna dict do turno, ou None se não for conversa aproveitável."""
    t = obj.get("type")
    if t not in ("user", "assistant"):
        return None
    msg = obj.get("message")
    if not isinstance(msg, dict):
        return None

    bs = blocks(msg.get("content"))
    texts, kinds = [], set()
    for b in bs:
        bt = b.get("type")
        kinds.add(bt)
        if bt == "text":
            txt = b.get("text", "")
            if isinstance(txt, str) and txt.strip():
                texts.append(txt.strip())

    text = strip_harness("\n".join(texts).strip())

    # classifica o turno
    if text:
        kind = "text"
    elif "tool_use" in kinds:
        kind = "tool_use"
    elif "tool_result" in kinds:
        kind = "tool_result"
    else:
        kind = "empty"

    return {
        "role": msg.get("role") or t,
        "text": text,
        "kind": kind,
        "session": obj.get("sessionId"),
        "ts": obj.get("timestamp"),
        "cwd": obj.get("cwd"),
        "branch": obj.get("gitBranch"),
        "sidechain": bool(obj.get("isSidechain")),
    }


def process_project(proj_dir):
    name = os.path.basename(proj_dir)
    files = sorted(glob.glob(os.path.join(proj_dir, "**", "*.jsonl"), recursive=True))
    if not files:
        return None

    kept = 0
    dropped = 0
    out_path = os.path.join(CLEAN, name + ".jsonl")
    with open(out_path, "w", encoding="utf-8") as out:
        for f in files:
            for line in open(f, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") in SKIP_TYPES:
                    continue
                turn = extract_turn(obj)
                if turn is None:
                    continue
                turn["project"] = name
                # só guardamos turnos com texto real de conversa
                if turn["kind"] == "text":
                    out.write(json.dumps(turn, ensure_ascii=False) + "\n")
                    kept += 1
                else:
                    dropped += 1
    if kept == 0:
        os.remove(out_path)
        return None
    return {"project": name, "kept": kept, "non_text_turns": dropped, "files": len(files)}


def main():
    os.makedirs(CLEAN, exist_ok=True)
    projects = sorted(
        d for d in glob.glob(os.path.join(RAW, "*")) if os.path.isdir(d)
    )
    results = []
    for pd in projects:
        r = process_project(pd)
        if r:
            results.append(r)
            print(f"  {r['kept']:>6} turnos  ({r['non_text_turns']:>6} não-texto)  {r['project']}")
    total = sum(r["kept"] for r in results)
    print(f"\nProjetos com conversa: {len(results)}  |  Total de turnos de texto: {total}")
    print(f"Saída: {CLEAN}/")


if __name__ == "__main__":
    main()
