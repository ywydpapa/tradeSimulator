from __future__ import annotations

from typing import Dict, Iterable


SUPPORTED_ENGINE_VERSIONS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)


def resolve_engine_version(setup: Dict) -> int:
    for key in ("activeVer", "engineVersion", "tradeType"):
        raw = setup.get(key)
        if raw is not None:
            try:
                version = int(str(raw).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"잘못된 mtPond 엔진 버전: {raw!r}") from exc
            if version not in SUPPORTED_ENGINE_VERSIONS:
                raise ValueError(
                    f"시뮬레이터는 mtpond1~11만 지원합니다: activeVer={version}"
                )
            return version
    return 7


def build_mtpond_setup(user_no: int, setups: Iterable[Dict]) -> Dict:
    setup_rows = list(setups)
    setup = dict(setup_rows[0]) if setup_rows else {}
    engine_version = resolve_engine_version(setup)
    active_value = setup.get("activeYN")
    if active_value is None:
        active_value = setup.get("useYN", "N")
    active = str(active_value).strip().upper() == "Y"
    init_amount = float(setup.get("initAmt", setup.get("stepAmt", 0) or 0) or 0)
    additional_amount = float(setup.get("addAmt", setup.get("maxAmt", 0) or 0) or 0)
    limit_amount = float(setup.get("limitAmt", 0) or 0)
    max_coins = int(setup.get("maxCoincnt", 5) or 5)
    loss_cut = float(setup.get("lcRate", -4.5) or -4.5)
    martin_enabled = str(setup.get("martinYN", "N")).strip().upper() == "Y"
    stop_enabled = str(setup.get("stopYN", "N")).strip().upper() == "Y"

    return {
        "userNo": user_no,
        "activeVer": engine_version,
        "activeYN": "Y" if active else "N",
        "initAmt": init_amount,
        "addAmt": additional_amount,
        "limitAmt": limit_amount,
        "maxCoincnt": max_coins,
        "lcRate": loss_cut,
        "martinYN": "Y" if martin_enabled else "N",
        "stopYN": "Y" if stop_enabled else "N",
        "minMargin": float(setup.get("minMargin", 0) or 0),
        "maxMargin": float(setup.get("maxMargin", 0) or 0),
        "tickRate": float(setup.get("tickRate", 0) or 0),
        "tickYN": str(setup.get("tickYN", "N")).strip().upper(),
        "lcGap": float(setup.get("lcGap", 0) or 0),
        "strategyParams": dict(setup.get("strategyParams") or {}),
        "mode": "PAPER",
        "liveOrderEnabled": False,
    }
