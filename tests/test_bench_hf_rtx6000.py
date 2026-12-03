import json
import tarfile

from evaluation.analyser22 import analyser
from evaluation.banc_elargi22 import JEUX_CORE22
from evaluation.bench_hf_rtx6000 import ARMS, pack
from evaluation.hf_rtx6000_runtime import patch_drafter_config


def test_patch_drafter_config_scopes_targets_and_ignores_non_routed(tmp_path):
    model_dir = tmp_path / "model"
    drafter = model_dir / "runtime" / "mtp-int4-g32"
    drafter.mkdir(parents=True)
    (model_dir / "chat_template.jinja").write_text("tpl", encoding="utf-8")
    cfg = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "ignore": [],
            "config_groups": {
                "mtp_routed_experts": {
                    "targets": ["RoutedExperts"],
                    "weights": {"num_bits": 4, "group_size": 32, "symmetric": True},
                }
            },
        }
    }
    (drafter / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    patch_drafter_config(drafter, model_dir)
    patched = json.loads((drafter / "config.json").read_text(encoding="utf-8"))
    assert patched["quantization_config"]["config_groups"]["mtp_routed_experts"]["targets"] == [
        r"re:^mtp\.layers\.0\.mlp\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj)$"
    ]
    assert patched["quantization_config"]["ignore"] == [r"re:^(?!mtp\.layers\.0\.mlp\.experts(?:\.|$)).*"]
    assert (drafter / "chat_template.jinja").exists()


def test_pack_rtx6000_bundle_has_all_arms_games_and_unix_paths(tmp_path):
    bundle = tmp_path / "bundle.tar.gz"
    meta = pack(bundle, "testrev123")
    assert tuple(meta["arms"]) == ARMS
    assert set(meta["games"]) == set(JEUX_CORE22)
    assert all("\\" not in arg for arg in meta["arguments"])
    with tarfile.open(bundle, "r:gz") as tar:
        names = set(tar.getnames())
        assert {"21-base.py", "22-top.py", "22-plus.py", "hf_rtx6000.sh", "manifest.json"} <= names
        sh = tar.extractfile("hf_rtx6000.sh").read()
        assert b"\r\n" not in sh
        manifest = json.loads(tar.extractfile("manifest.json").read())
        assert manifest["revision"] == "testrev123"


def test_analyser22_supports_three_arms_and_phase22_metrics(tmp_path):
    duel = {
        "model": "test-125b",
        "provider": "HF Jobs RTX PRO 6000",
        "arms": ["21-base", "22-top", "22-plus"],
        "plan": [[j, 40507, 120] for j in JEUX_CORE22],
        "episodes": [
            {
                "id": f"{bras}/donjon20/40507",
                "bras": bras,
                "jeu": "donjon20",
                "graine": 40507,
                "budget_s": 120,
                "dernier_t_s": 119.8,
                "refus_sdk": 0,
                "exceptions": 0,
                "rendu": {"game_s": 120},
                "score_local": {"raw": val, "normalized": val / 100, "raw_bounds": [val, val],
                                "normalized_bounds": [val / 100, val / 100]},
                "stats": {"reprises": {}, "experiences": {}, "reponse_vide": 0, "died_rejetes22": 1, "degel_boucle22": 2},
            }
            for bras, val in (("21-base", 10.0), ("22-top", 20.0), ("22-plus", 30.0))
        ],
    }
    (tmp_path / "duel.json").write_text(json.dumps(duel), encoding="utf-8")
    (tmp_path / "calls.jsonl").write_text(
        json.dumps({"id": "22-plus/donjon20/40507/1", "episode": "22-plus/donjon20/40507", "t": 1.0,
                    "role": "actor", "calm": False, "http_status": 200, "latency_ms": 220.0,
                    "reply": "tap Enter", "messages": [{"role": "user", "content": [{"type": "text", "text": "STATE: playing"}]}],
                    "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 500}}}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "ticks.jsonl").write_text("", encoding="utf-8")
    rapport = analyser(tmp_path)
    assert set(rapport["mesures"]) == {"21-base", "22-top", "22-plus"}
    assert rapport["mesures"]["22-plus"]["reponse_vide"] == 0
    assert rapport["mesures"]["22-plus"]["died_rejetes22"] == 1
    assert rapport["mesures"]["22-plus"]["degel_boucle22"] == 2
    assert rapport["mesures"]["22-plus"]["prefix_cache"]["fraction"] == 0.5
