import ast
import json
import re
from pathlib import Path

from rag.answer import UNKNOWN, first_sentence
from rag.corpus import load_corpus
from rag.retriever import Retriever

REPO_ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.12


def search_notes(question, retriever=None, top_k=5):
    if retriever is None:
        retriever = Retriever(load_corpus())
    results = retriever.search(question, top_k=top_k)
    best = results[0]["score"] if results else 0.0
    passages = []
    for item in results[:5]:
        passages.append(
            {
                "text": item["text"],
                "source": item["source"],
                "section": item["section"],
                "score": round(item["score"], 3),
            }
        )
    return {
        "tool": "search_notes",
        "known": bool(results) and best >= THRESHOLD,
        "best_score": round(best, 3),
        "results": results,
        "passages": passages,
    }


def _table_row(text, pattern):
    for line in text.splitlines():
        if re.search(pattern, line) and line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            return cells
    return None


def get_model_facts():
    missing = []
    run_path = REPO_ROOT / "web" / "run_data.json"
    results_path = REPO_ROOT / "RESULTS.md"
    facts = {"tool": "get_model_facts", "available": True, "missing": []}
    if run_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        config = run.get("config", {})
        facts["params"] = run.get("params")
        facts["params_formatted"] = f"{run.get('params'):,}"
        facts["layers"] = config.get("n_layer")
        facts["heads"] = config.get("n_head")
        facts["dim"] = config.get("dim")
        facts["context"] = config.get("block_size")
        facts["steps"] = config.get("steps")
        facts["learning_rate"] = config.get("lr")
        facts["seed"] = config.get("seed")
        facts["val_loss_fixed_batches_seed42"] = round(run.get("val_loss", 0), 4)
    else:
        missing.append(str(run_path))
    if results_path.exists():
        text = results_path.read_text(encoding="utf-8")
        row = _table_row(text, r"^\|\s*42\s*\|")
        if row and len(row) >= 6:
            facts["val_ce_shared_seed42"] = float(row[4])
            facts["val_bpc_seed42"] = float(row[5])
            facts["top1_seed42"] = float(row[6])
            facts["top5_seed42"] = float(row[7])
        test = _table_row(text, r"transformer \(seed 42\)")
        if test and len(test) >= 4:
            facts["test_ce_seed42"] = float(test[1])
            facts["test_bpc_seed42"] = float(test[2])
            facts["test_top1_seed42"] = float(test[3])
            facts["test_top5_seed42"] = float(test[4])
        baseline_text = text.split("## Baselines", 1)[1] if "## Baselines" in text else text
        trigram = _table_row(baseline_text, r"^\|\s*trigram\s*\|")
        if trigram and len(trigram) >= 4:
            facts["trigram_val_ce"] = float(trigram[1])
            facts["trigram_val_bpc"] = float(trigram[2])
            facts["trigram_top1"] = float(trigram[3])
            facts["trigram_top5"] = float(trigram[4])
        mean = re.search(r"Mean val CE \(shared protocol\): ([0-9]+\.[0-9]+)", text)
        if mean:
            facts["val_ce_shared_mean"] = float(mean.group(1))
        ablation = re.search(r"Base val loss: ([0-9]+\.[0-9]+)", text)
        if ablation:
            facts["ablation_base_val_loss"] = float(ablation.group(1))
        head = _table_row(text, r"^\|\s*0\s*\|\s*1\s*\|")
        if head and len(head) >= 3:
            facts["ablation_layer0_head1_increase"] = float(head[2])
    else:
        missing.append(str(results_path))
    facts["missing"] = missing
    if missing:
        facts["available"] = False
    return facts


def facts_text(facts):
    lines = ["Model: TinyMind, a character-level Transformer built from scratch in PyTorch"]
    if facts.get("params_formatted"):
        lines.append(f"Parameters: {facts['params_formatted']}")
    if facts.get("layers"):
        lines.append(
            f"Architecture: {facts['layers']} layers, dim {facts.get('dim')}, "
            f"{facts.get('heads')} heads, context {facts.get('context')}, "
            f"{facts.get('steps')} steps, seed {facts.get('seed')}"
        )
    if facts.get("val_ce_shared_seed42"):
        lines.append(
            f"Val CE (shared, seed 42): {facts['val_ce_shared_seed42']} nats, "
            f"val loss (fixed batches): {facts.get('val_loss_fixed_batches_seed42')}, "
            f"val top-1 {facts.get('top1_seed42')}, val top-5 {facts.get('top5_seed42')}"
        )
    if facts.get("val_ce_shared_mean"):
        lines.append(
            f"Mean val CE (seeds 42/43/44): {facts['val_ce_shared_mean']} nats"
        )
    if facts.get("test_ce_seed42"):
        lines.append(
            f"Test CE (seed 42): {facts['test_ce_seed42']} nats, "
            f"top-1 {facts.get('test_top1_seed42')}, "
            f"top-5 {facts.get('test_top5_seed42')}"
        )
    if facts.get("trigram_val_ce"):
        lines.append(
            f"Trigram baseline val CE: {facts['trigram_val_ce']} nats, "
            f"top-1 {facts.get('trigram_top1')}, top-5 {facts.get('trigram_top5')}"
        )
    if facts.get("ablation_layer0_head1_increase"):
        lines.append(
            "Head ablation: zeroing Layer 0 Head 1 raises val loss by "
            f"{facts['ablation_layer0_head1_increase']}"
        )
    return "\n".join(lines)


def calculate(expression):
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return {"tool": "calculate", "ok": False, "error": "bad expression"}
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            return {"tool": "calculate", "ok": False, "error": "not allowed"}
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return {"tool": "calculate", "ok": False, "error": "not allowed"}
    try:
        value = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})
    except ZeroDivisionError:
        return {"tool": "calculate", "ok": False, "error": "division by zero"}
    except Exception:
        return {"tool": "calculate", "ok": False, "error": "could not calculate"}
    return {
        "tool": "calculate",
        "ok": True,
        "expression": expression,
        "value": round(float(value), 4),
    }


def summary_sentence(passages):
    for item in passages:
        sentence = first_sentence(item["text"])
        if sentence and sentence[0].isupper() and len(sentence) > 20:
            return sentence
    if passages:
        return first_sentence(passages[0]["text"])
    return UNKNOWN
