"""합성 데모 데이터 생성기 (seed 고정). 실제 대회 데이터를 읽지도, 참고하지도 않는다.

사용: python generate_synthetic.py   ->  data.js (window.DEMO_DATA = {...})
가상 의회명(A~F도의회), 가상 발언자(김○○ 위원 등), 직접 작성한 문장만 사용한다.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20260101
MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
COUNCILS = ["A도의회", "B도의회", "C도의회", "D도의회", "E도의회", "F도의회"]
SPEAKERS = ["김○○ 위원", "이○○ 의원", "박○○ 위원", "최○○ 의원", "정○○ 위원", "한○○ 의원"]

# (이름, 분야, 요약, 시작월 index, 확산 속도, 기본 강도)
ISSUES = [
    ("가상 이슈 01 · 돌봄 지원 확대", "복지", "돌봄 서비스 확충을 다루는 가상의 이슈입니다.", 1, 2, 5),
    ("가상 이슈 02 · 지역 교통망 개선", "교통", "버스 노선 조정을 다루는 가상의 이슈입니다.", 3, 3, 4),
    ("가상 이슈 03 · 청년 주거 지원", "주거", "청년 임대 주택 공급을 다루는 가상의 이슈입니다.", 0, 4, 6),
    ("가상 이슈 04 · 재난 대응 체계", "안전", "재난 대비 훈련 강화를 다루는 가상의 이슈입니다.", 6, 2, 3),
    ("가상 이슈 05 · 공공 데이터 활용", "행정", "공공 데이터 개방 확대를 다루는 가상의 이슈입니다.", 8, 3, 3),
    ("가상 이슈 06 · 소상공인 지원", "경제", "소상공인 금융 지원을 다루는 가상의 이슈입니다.", 2, 5, 4),
    ("가상 이슈 07 · 학교 시설 개선", "교육", "노후 학교 시설 정비를 다루는 가상의 이슈입니다.", 10, 2, 3),
    ("가상 이슈 08 · 환경 관리 강화", "환경", "생활 폐기물 관리를 다루는 가상의 이슈입니다.", 5, 3, 4),
]

TEMPLATES = [
    "이 문장은 화면 형식을 보여 주기 위해 직접 만든 가상 발언입니다. {topic}에 대한 논의 예시입니다.",
    "(가상 예시) {topic}과 관련해 예산 검토가 필요하다는 취지의 합성 발언입니다.",
    "(합성) {topic} 추진 현황을 점검하자는 내용의 데모용 문장입니다.",
]


def main() -> None:
    rng = random.Random(SEED)
    issues = []
    for idx, (name, domain, summary, start, speed, base) in enumerate(ISSUES, 1):
        series: dict[str, list[int]] = {}
        first_dates: dict[str, int] = {}
        order = list(range(len(COUNCILS)))
        rng.shuffle(order)
        for rank, ci in enumerate(order):
            council = COUNCILS[ci]
            first = min(start + rank * speed, len(MONTHS) - 1)
            first_dates[council] = first
            vals = []
            for mi in range(len(MONTHS)):
                if mi < first:
                    vals.append(0)
                else:
                    age = mi - first
                    wave = max(0.0, base * (1.0 - abs(age - 6) / 12.0))
                    vals.append(max(0, round(wave + rng.uniform(-1.2, 1.5))))
            series[council] = vals
        total = [sum(series[c][m] for c in COUNCILS) for m in range(len(MONTHS))]
        recent = total[-3:]
        mean3 = sum(recent) / 3
        slope = (recent[-1] - recent[0]) / 2
        forecast = max(0, round(mean3 + slope * 0.5, 1))
        persist = min(0.95, max(0.05, round(0.35 + 0.08 * mean3 + 0.03 * slope, 2)))
        direction = "증가" if slope > 0.5 else ("감소" if slope < -0.5 else "유지")
        propagation = []
        t0 = min(first_dates.values())
        for council, fm in sorted(first_dates.items(), key=lambda kv: kv[1]):
            propagation.append({
                "council": council,
                "first_month": MONTHS[fm],
                "lag_months": fm - t0,
                "mention_count": sum(series[council]),
                "evidence": {
                    "meeting_name": "합성 본회의 회의록",
                    "speaker_label": rng.choice(SPEAKERS),
                    "evidence_ref": f"SYNTHETIC_DOC_{idx:03d}_{council[0]}",
                    "excerpt": rng.choice(TEMPLATES).format(topic=name.split("· ")[1]),
                },
            })
        issues.append({
            "issue_id": f"DEMO_ISSUE_{idx:03d}",
            "issue_name": name, "policy_domain": domain, "issue_summary": summary,
            "first_observed_month": MONTHS[t0], "council_count": len(COUNCILS),
            "total_mentions": sum(total), "monthly_total": total,
            "monthly_by_council": series, "propagation": propagation,
            "forecast": {
                "forecast_month": "2026-01", "predicted_direction": direction,
                "predicted_mention_count": forecast, "persistence_probability": persist,
                "method_note": "최근 3개월 평균과 기울기로 만든 합성 데모 값입니다. 실제 예측이 아닙니다.",
            },
        })
    out = {"synthetic": True, "seed": SEED, "months": MONTHS, "councils": COUNCILS, "issues": issues}
    Path(__file__).with_name("data.js").write_text(
        "window.DEMO_DATA = " + json.dumps(out, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"wrote data.js: {len(issues)} issues")


if __name__ == "__main__":
    main()
