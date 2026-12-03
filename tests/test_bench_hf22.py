from decimal import Decimal
from types import SimpleNamespace

import pytest

from evaluation.bench_hf22 import Budget, Trace, price


def test_hf_budget_reserves_before_dispatch_and_reconciles_usage(tmp_path):
    budget = Budget(Decimal(".114"),Trace(tmp_path/"ledger.jsonl"))
    ticket = budget.before(280,"episode")
    assert budget.reserved == Decimal(".009")+price(128000,280)
    use = {"prompt_tokens":2000,"completion_tokens":280,"cost":.0016}
    assert budget.after(ticket,use) == Decimal(".0016")
    assert budget.reserved == Decimal(".009")+price(2000,280)
    budget.before(280,"episode")
    with pytest.raises(RuntimeError,match="budget"):
        budget.before(280,"episode")
    assert budget.stopped=="budget"


def test_hf_budget_stops_when_a_request_has_no_metered_result(tmp_path):
    budget = Budget(Decimal("4.50"),Trace(tmp_path/"ledger.jsonl"))
    ticket = budget.before(56,"episode")
    reserved = budget.reserved
    assert budget.after(ticket) is None
    assert budget.reserved==reserved and budget.stopped=="billing_unconfirmed"
    with pytest.raises(RuntimeError):
        budget.before(56,"episode")


def test_hf_budget_releases_a_rejected_request_without_retry(tmp_path):
    budget = Budget(Decimal(".114"),Trace(tmp_path/"ledger.jsonl"))
    ticket = budget.before(56,"episode")
    assert budget.after(ticket,rejected=True)==0
    assert budget.reserved==Decimal(".009")
    assert budget.stopped==""


def test_hf_analysis_counts_two_line_actions_and_exact_test_replay():
    pytest.importorskip("gga.protocol")
    from evaluation.analyser22 import mesure_appel
    call = {"role":"actor","calm":True,"reply":"THINK: move past the gate\nCMD: hold ArrowUp 250; tap Space",
            "finish_reason":"stop","messages":[{"role":"user","content":[
                {"type":"text","text":"TEST: hold ArrowUp 200; tap Space => reaches gate\n"
                                       "PROVEN: hold ArrowUp 100; tap Space"}]}]}
    m = mesure_appel(call)
    assert m["strict"] and m["ops"] and m["test_suivi"] and m["proven_rejoue"]
    assert not mesure_appel({**call,"reply":"tap ArrowUp"})["strict"]
