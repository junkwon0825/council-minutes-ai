# 의정 이슈 레이더 — 정적 데모

공개 URL: https://council-issue-radar-demo.vercel.app

실제 시스템(Streamlit + PostgreSQL/pgvector + 로컬 LLM)의 **화면 구성만** 보여 주는 정적 데모입니다.

- **모든 데이터는 합성입니다.** 의회명(A~F도의회), 발언자(김○○ 위원 등), 문장, 수치는 `generate_synthetic.py`가 고정 시드(`20260101`)로 만든 가상 값이며, 대회 데이터를 읽거나 참고하지 않습니다.
- 전망 값은 합성 시계열의 최근 3개월 평균·기울기로 계산한 화면 예시입니다. 어떤 모델의 평가 결과도 아닙니다.
- 백엔드, DB, LLM 호출 코드는 포함하지 않습니다. 외부 CDN 의존도 없습니다.
- `<meta name="robots" content="noindex,nofollow">`가 설정되어 있습니다.

## 파일
- `index.html` — 이슈 목록 / 확산 타임라인 / 다음 달 전망 화면
- `data.js` — 합성 데이터(생성물)
- `generate_synthetic.py` — 합성 데이터 생성기

## 재생성 / 실행
```bash
cd demo_static
python generate_synthetic.py      # data.js 재생성 (같은 시드면 항상 같은 결과)
python -m http.server 8765        # http://localhost:8765/
```
