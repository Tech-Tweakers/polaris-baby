#!/usr/bin/env python3
"""
Passo 2 — reassemble: trajetórias de operador a partir dos .jsonl crus.

O extract.py produz turnos de CONVERSA (texto humano/modelo). Aqui o alvo
é outro: o fine-tune do XCT precisa de trajetórias de OPERADOR — pedido →
(prosa/plano) → tool_calls → resultados → próximo passo. Os tool_use e
tool_result que o extract resume em `kind` são o ouro: é o rótulo de ação
que o modelo tem que aprender a emitir.

Lê raw/<projeto>/**.jsonl e escreve trajectories/<projeto>.jsonl, uma
trajetória por linha:

    {"project": ..., "session": ..., "cwd": ..., "branch": ...,
     "steps": [
        {"role": "user", "text": ...},
        {"role": "assistant", "text": ...,
         "tool_calls": [{"id": ..., "name": ..., "input": {...}}]},
        {"role": "tool", "results": [{"id": ..., "content": ..., "is_error": ...}]},
        ...
     ],
     "stats": {"tool_calls": N, "errors": N, "user_turns": N}}

Decisões:
- Agrupa por sessão na ordem do arquivo (append-only, a ordem É a cronologia).
- Sidechains (subagentes) ficam de fora: outra distribuição, outro treino.
- tool_result é truncado em RESULT_CAP chars (o rótulo importa, o stdout
  gigante não). is_error preservado — erro também ensina.
- Blocos de harness são limpos com os mesmos padrões do extract.
- Nada destrutivo: lê raw/, escreve trajectories/.

Rode: python3 dataset/reassemble.py
"""
import json
import os
import glob
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import strip_harness, blocks, SKIP_TYPES  # mesmos filtros do passo 1

RAW = os.path.join(os.path.dirname(__file__), "raw")
OUT = os.path.join(os.path.dirname(__file__), "trajectories")

RESULT_CAP = 2000   # chars de tool_result guardados por resultado
TEXT_CAP = 8000     # chars de texto por turno (prosa de assistant muito longa)


def result_text(content):
    """tool_result.content: str ou lista de blocos {type:text,text}."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    return ""


def cap(s, n):
    if len(s) <= n:
        return s
    return s[:n] + f"\n[...truncado: {len(s) - n} chars]"


def session_steps(path):
    """Uma sessão → lista de steps, na ordem do arquivo."""
    steps = []
    meta = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = obj.get("type")
        if t in SKIP_TYPES or t not in ("user", "assistant"):
            continue
        if obj.get("isSidechain"):
            continue
        msg = obj.get("message")
        if not isinstance(msg, dict):
            continue
        if not meta:
            meta = {"cwd": obj.get("cwd"), "branch": obj.get("gitBranch"),
                    "session": obj.get("sessionId")}

        texts, calls, results = [], [], []
        for b in blocks(msg.get("content")):
            bt = b.get("type")
            if bt == "text":
                txt = b.get("text", "")
                if isinstance(txt, str) and txt.strip():
                    texts.append(txt.strip())
            elif bt == "tool_use":
                calls.append({"id": b.get("id"), "name": b.get("name"),
                              "input": b.get("input", {})})
            elif bt == "tool_result":
                results.append({"id": b.get("tool_use_id"),
                                "content": cap(result_text(b.get("content")), RESULT_CAP),
                                "is_error": bool(b.get("is_error"))})

        text = cap(strip_harness("\n".join(texts).strip()), TEXT_CAP)
        role = msg.get("role") or t

        if role == "user":
            if results:
                steps.append({"role": "tool", "results": results})
            if text:
                steps.append({"role": "user", "text": text})
        else:
            if text or calls:
                step = {"role": "assistant", "text": text}
                if calls:
                    step["tool_calls"] = calls
                steps.append(step)
    return steps, meta


def trajectory_stats(steps):
    calls = sum(len(s.get("tool_calls", [])) for s in steps)
    errors = sum(sum(1 for r in s.get("results", []) if r["is_error"])
                 for s in steps if s["role"] == "tool")
    users = sum(1 for s in steps if s["role"] == "user")
    return {"tool_calls": calls, "errors": errors, "user_turns": users}


def process_project(proj_dir):
    name = os.path.basename(proj_dir)
    files = sorted(glob.glob(os.path.join(proj_dir, "**", "*.jsonl"), recursive=True))
    kept, skipped = 0, 0
    total_calls = 0
    out_path = os.path.join(OUT, name + ".jsonl")
    with open(out_path, "w", encoding="utf-8") as out:
        for f in files:
            steps, meta = session_steps(f)
            stats = trajectory_stats(steps)
            # trajetória sem nenhuma ação não ensina o protocolo — fora
            if stats["tool_calls"] == 0:
                skipped += 1
                continue
            traj = {"project": name, **meta, "steps": steps, "stats": stats}
            out.write(json.dumps(traj, ensure_ascii=False) + "\n")
            kept += 1
            total_calls += stats["tool_calls"]
    if kept == 0:
        os.remove(out_path)
        return None
    return {"project": name, "trajectories": kept, "no_tools": skipped,
            "tool_calls": total_calls}


def main():
    os.makedirs(OUT, exist_ok=True)
    projects = sorted(d for d in glob.glob(os.path.join(RAW, "*")) if os.path.isdir(d))
    results = []
    for pd in projects:
        r = process_project(pd)
        if r:
            results.append(r)
            print(f"  {r['trajectories']:>4} trajetórias  {r['tool_calls']:>6} tool_calls  "
                  f"({r['no_tools']:>3} sem ação)  {r['project']}")
    total_t = sum(r["trajectories"] for r in results)
    total_c = sum(r["tool_calls"] for r in results)
    print(f"\nProjetos: {len(results)}  |  Trajetórias: {total_t}  |  Tool calls: {total_c}")
    print(f"Saída: {OUT}/")


if __name__ == "__main__":
    main()