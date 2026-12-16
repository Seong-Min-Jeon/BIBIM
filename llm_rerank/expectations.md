# 사전 기대: LLM 재순위 실험

작성: 2026-12-10. 아래 모델을 하나도 돌리기 전에 썼다. 결과를 본 뒤에는 고치지 않는다. 실행을 추가할 때는 그 실행을 돌리기 전에 이 문서 끝에 날짜와 함께 덧붙인다.

## 알고 싶은 것

일반적으로 알려진 모델의 좋고 나쁨 순서가 이 벤치마크의 순위와 얼마나 일치하는가.

## 시스템 (1차, 8개)

"알려진 순서"의 기준은 Artificial Analysis Intelligence Index(v5.0.2)의 모델·추론 수준별 점수다. 지식 노동, 코딩, 과학 과제를 묶은 지수이고, 밈이나 문화 이해를 재는 지수는 아니다.

| 실행 이름 | 모델 | 추론 수준 | 공개 지수 |
|---|---|---|---:|
| `gpt6lunalow` | GPT-6 Luna | low | 10 |
| `gpt6lunamed` | GPT-6 Luna | medium | 18 |
| `haiku55low` | Claude Haiku 5.5 | low | 19 |
| `gpt6lunahigh` | GPT-6 Luna | high | 21 |
| `haiku55med` | Claude Haiku 5.5 | medium | 25 |
| `haiku55high` | Claude Haiku 5.5 | high | 30 |
| `sonnet55med` | Claude Sonnet 5.5 | medium | 30 |
| `gpt61terramed` | GPT-6.1 Terra | medium | 38 |

참고로 판정자의 같은 지수는 Claude Opus 5.5 medium 48, GPT-6.1 Sol medium 46이다. 위 8개는 모두 그보다 낮다.

지수 출처 (2026-12-10에 확인):
- Haiku 5.5와 GPT-6 Luna: Artificial Analysis의 비교 페이지 <https://artificialanalysis.ai/models/comparisons/claude-haiku-5-5-vs-gpt-6-luna>.
- Sonnet 5.5, GPT-6.1 Terra, 판정자: Artificial Analysis 지수를 옮겨 실은 <https://genaihub.net/benchmarks/aa-intelligence-index> (그 페이지의 수집일 2026-10-31). Haiku 5.5와 GPT-6 Luna의 low·medium·high 값은 두 출처가 같다.

## 측정

- 범위: 앞쪽 질의 56개(의도별 2개) × 6개 문화권 = 336블록, 8,641쌍.
- 각 모델은 판정자와 같은 지침으로 쌍마다 0~3점을 매긴다. 이 점수를 순위 점수로 써서 블록의 후보를 다시 정렬한다.
- 지표: nDCG@5, 주 판정자(Opus) 라벨 기준. 동점은 채점 스크립트의 고정 순서로 푼다. GPT 라벨 기준 값도 함께 낸다.
- 비교: 질의별 평균(56개)에 대한 대응표본 t검정, 기대 묶음 안에서 Holm 보정, 유의수준 0.05.
- 판단: 기대한 방향으로 유의하면 "맞음", 유의하지 않으면 "구별 못 함", 반대 방향으로 유의하면 "반대".

## 기대

- **E1. 추론 수준 (6개 비교).** 같은 모델에서는 추론 수준이 높을수록 점수가 같거나 높다.
  - Haiku 5.5: high ≥ medium, medium ≥ low, high > low
  - GPT-6 Luna: high ≥ medium, medium ≥ low, high > low
- **E2. 모델 급 (2개 비교).** 같은 계열, 같은 추론 수준(medium)에서는 급이 높은 모델이 낫다.
  - Sonnet 5.5 > Haiku 5.5
  - GPT-6.1 Terra > GPT-6 Luna
- **E3. 공개 지수와의 상관.** 8개 구성의 공개 지수와 nDCG@5 사이의 Spearman 상관이 양수다. Kendall τ도 함께 보고한다. 구성이 8개뿐이라 값이 불안정하다는 점을 같이 적는다.
- **E4. 판정자와의 관계.** 8개 구성 모두, 두 번째 판정자(GPT-6.1 Sol)의 라벨을 순위로 쓴 참고값보다 낮다. 이 56개 질의에서 그 참고값은 Opus 라벨 기준 0.641이다(2026-12-10 계산).

## 실행 조건

- 블록 하나마다 CLI를 새로 한 번 실행한다(Claude Code CLI, Codex CLI). 지침은 판정 때와 같은 `subagent_brief.md`다.
- 웹 검색·웹 접근 도구와 외부 연결(MCP, 플러그인)은 끈다.
- 실행 스크립트는 과제를 나눠 주고 기록을 검증할 뿐, 점수를 매기지 않는다.

## 아직 정하지 않은 것

나머지 4개 실행은 정해지면 돌리기 전에 아래에 덧붙인다.

---

## 덧붙임 1 (2026-12-10, 2차 실행 4개를 돌리기 전, 1차 실행의 점수를 계산하기 전에 씀)

### 1차 표에 대한 주석

- Sonnet 5.5 medium의 공개 지수는 위 표에 30으로 적었다. 2026-12-09에 Artificial Analysis 리더보드를 읽은 다른 정리본(<https://www.benchmarkalmanac.com/benchmarks/artificial-analysis-intelligence-index/>)에는 31로 나온다. 위 표는 그대로 두고, E3의 상관은 30을 넣은 값과 31을 넣은 값을 둘 다 보고한다.
- 공개 지수는 버전이 다르면 서로 비교할 수 없다. 이 문서의 수치는 모두 v5 계열(2026-10-27 공개)이다.

### 실행 조건에 대한 주석

- Claude 세션에는 환경 안내 한 문단을 시스템 프롬프트에 덧붙인다: PowerShell 도구는 기록 명령(`python -I pooling_v4_lang/judge/tools/jt.py ...`)만 실행할 수 있고, 파일은 Read와 Write 도구로만 다룬다는 내용이다. 판정 기준에 관한 말은 없다. 이 안내 없이 돌린 시범 블록 하나에서 모델이 다른 명령을 거부당한 뒤 기록 명령까지 포기했기 때문에 넣었다.
- Codex 세션은 네트워크가 막힌 샌드박스(작업 폴더만 쓰기 가능)에서 돌리고, 웹 검색·앱·플러그인·브라우저·하위 에이전트 기능을 끈다.
- 블록마다 세션이 연 이미지 수와 규정 밖 도구 호출을 `_logs/<실행>/tasks.jsonl`에 남긴다.

### 2차 시스템 (4개, 모두 추론 수준 medium)

| 실행 이름 | 모델 | v5 공개 지수 (그 모델의 최고 설정) | 같은 급의 새 모델 (최고 설정) |
|---|---|---:|---:|
| `haiku45med` | Claude Haiku 4.5 | 7 (reasoning) | Haiku 5.5: 37 |
| `sonnet46med` | Claude Sonnet 4.6 | v5 점수 없음 | Sonnet 5.5: 55 |
| `gpt56lunamed` | GPT-5.6 Luna | 24 (max) | GPT-6 Luna: 28 |
| `gpt56terramed` | GPT-5.6 Terra | 32 (max) | GPT-6.1 Terra: 51 |

출처: 위 benchmarkalmanac 정리본(읽은 날 2026-12-09). 이전 세대 모델은 v5에서 최고 설정 하나만 측정되어 medium 값이 없다. Claude Haiku 4.5는 추론 수준 조절이 문서상 없는 모델이라 `medium` 지정이 효과가 없을 수 있다.

### 2차 기대

- **E5. 세대 (4개 비교).** 같은 계열, 같은 급, 같은 추론 수준(medium)에서는 새 세대가 낫다.
  - Haiku 5.5 > Haiku 4.5
  - Sonnet 5.5 > Sonnet 4.6 (4.6은 v5 점수가 없어 세대만 근거로 한다)
  - GPT-6 Luna > GPT-5.6 Luna (지수 차이가 28 대 24로 작다)
  - GPT-6.1 Terra > GPT-5.6 Terra
- **E3b. 모델 단위 상관.** medium으로 돌린 모델 가운데 v5 점수가 있는 7개(Sonnet 4.6 제외)에 대해, 모델의 최고 설정 지수(Haiku 4.5 7, GPT-5.6 Luna 24, GPT-6 Luna 28, GPT-5.6 Terra 32, Haiku 5.5 37, GPT-6.1 Terra 51, Sonnet 5.5 55)와 nDCG@5 사이의 Spearman 상관이 양수다.
- **E4**는 2차 실행 4개에도 그대로 적용한다(모두 GPT 판정자 참고값 0.641보다 낮다).

판단 규칙과 지표는 1차와 같다. E5의 4개 비교는 그 묶음 안에서 Holm 보정한다.

### 덧붙임 1의 실행 조건 추가 (2026-12-10, 2차 본 실행 전)

- 2차 Codex 실행 두 개(`gpt56lunamed`, `gpt56terramed`)에는 실행 폴더의 `AGENTS.md`로 환경 안내 두 줄을 준다: 이미지는 과제 파일에 적힌 경로의 원본을 한 장씩 직접 열고(합치거나 줄이지 않는다), 셸에서는 파일 읽기와 기록·확인 명령만 쓴다는 내용이다. 지침(`subagent_brief.md`)에 이미 있는 규칙을 되풀이한 것이고 판정 기준에 관한 말은 없다. 시범 블록에서 GPT-5.6 Terra가 이미지 30장을 3장의 모아보기로 합쳐서 봤기 때문에 넣었다.
- 1차 Codex 실행 네 개에는 이 안내가 없다. 그 실행들은 안내 없이도 거의 모든 블록에서 원본을 한 장씩 열었다(블록별 열람 수는 로그에 있다).
