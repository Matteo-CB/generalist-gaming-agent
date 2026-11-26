"""Evaluate Phase 13C with paired score gates and resolution-independent cache evidence."""
from evaluation.phase13b_gpu import seuils13b


def seuils13c(rapport):
    seuils=seuils13b(rapport,bras="13c",cache_min=None)
    compteurs=[e.get("stats",{}).get("compteurs",{})
               for e in rapport["episodes"] if e["bras"]=="13c"]
    return {**seuils,
            "acteur_tokens_cache":sum(s.get("acteur_tokens_cache",0) for s in compteurs),
            "acteur_tronques":sum(s.get("acteur_tronques",0) for s in compteurs)}
