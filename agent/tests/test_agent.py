from agent import guardrails
from agent.planner import run
from agent.tools import calculate, get_model_facts, search_notes


def _result(question):
    return run(question)


def test_search_notes_returns_cited_passages():
    result = search_notes("validation loss final model seed 42")
    assert result["known"] is True
    assert result["best_score"] > 0.1
    assert result["passages"]
    for passage in result["passages"]:
        assert passage["source"]
        assert passage["section"]
        assert passage["score"] > 0


def test_get_model_facts_reads_real_files():
    facts = get_model_facts()
    assert facts["available"] is True
    assert facts["params"] == 1607233
    assert facts["params_formatted"] == "1,607,233"
    assert facts["val_ce_shared_seed42"] == 1.4865
    assert facts["test_ce_seed42"] == 1.7479
    assert facts["trigram_val_ce"] == 2.0512
    assert facts["layers"] == 8
    assert facts["heads"] == 4


def test_calculate_safe_arithmetic_only():
    good = calculate("2.0512 - 1.4865")
    assert good["ok"] is True
    assert good["value"] == 0.5647
    bad = calculate("__import__('os').system('ls')")
    assert bad["ok"] is False
    zero = calculate("1 / 0")
    assert zero["ok"] is False


def test_planner_multi_step_uses_two_tools():
    result = _result("What is the val loss and how does attention explain it?")
    assert result["known"] is True
    assert "search_notes" in result["tools_used"]
    assert "get_model_facts" in result["tools_used"]
    assert result["steps_used"] >= 2
    assert "1.4865" in result["answer"]


def test_planner_compare_uses_calculate():
    result = _result("Compare the final model to the trigram baseline. How much better is it?")
    assert "calculate" in result["tools_used"]
    assert "0.5647" in result["answer"]
    assert "2.0512" in result["answer"]


def test_planner_refuses_out_of_scope():
    result = _result("What is the stock price of Tesla tomorrow?")
    assert result["known"] is False
    assert result["refused"] is True
    assert result["answer"] == guardrails.UNKNOWN
    assert result["steps_used"] == 0
    assert result["tools_used"] == []


def test_planner_stops_at_max_steps():
    result = _result("Compare the final model to the trigram baseline. How much better is it?")
    assert result["steps_used"] <= guardrails.MAX_STEPS
    assert len(result["trace"]) <= guardrails.MAX_STEPS
    assert result["trace"][-1]["tool"] in ("search_notes", "get_model_facts", "calculate")


def test_guardrails_scope_and_limit():
    assert guardrails.is_in_scope("How does attention work?") is True
    assert guardrails.is_in_scope("What is the weather tomorrow?") is False
    assert guardrails.check_step_limit(5) is True
    assert guardrails.check_step_limit(6) is False
