> **Note.** This is the original internal overview of the build, in Korean, kept as a record. It describes the build and predates the release files in `data/`. See the top-level `README.md` for the released collection. `system_diag/`, mentioned below, is not included in the release.

# Multimodal-Meme_2026: 문화권 간 밈 검색 관련도 판정 풀

영어 밈 질의 280개와 6개 문화권(KR, IN, EG, ID, RO, RU)의 후보 밈으로 관련도 판정용 pair 풀을 만들 때 쓴 코드와 문서입니다. 원 데이터셋에서 시작해 현재 판정 대상인 `pooling_v4_lang` 43,030쌍(블록 1,680개)이 나오는 과정, 사람 판정용 영어-한국 100쌍을 뽑는 과정, 판정자 간 일치도 검정(LLM vs LLM, LLM vs 사람, 사람 vs 사람)을 다시 돌릴 수 있습니다.

`pooling_v4_lang`에서는 질의와 후보 모두 이미지 안에 그 문화권 언어의 문구가 있습니다(KR 한글, EG 아랍어, RU 키릴 문자, ID 인도네시아어·지역어, RO 루마니아어, IN 영어·인도 언어, 질의는 영어). 한국 밈에는 GIF가 없습니다.

**데이터는 넣지 않았습니다.** 이미지, `pairs.csv`, `candidates.csv`, 임베딩, 판정 결과가 모두 빠져 있습니다. 원 데이터셋은 각 배포처에서 따로 받아야 합니다. 원 데이터에는 혐오·공격적 밈이 들어 있으므로 연구 내부 용도로만 씁니다. AHA-Memes는 CC BY-NC 4.0입니다. 예외로 재현에 꼭 필요한, 눈으로 보고 내린 결정 목록(`pooling/manual/`)과 사람 판정 표본의 선택 기록(`human_eval/`)은 넣었습니다. ID와 사유만 있고 이미지는 없습니다. 다만 `human_eval/new_translations.csv`에는 질의 밈 5개의 영어 문구(정리본)와 한글 번역·설명이 들어 있습니다. `agreement/`의 결과 파일에는 쌍별 점수 없이 집계값만 있습니다.

## 전체 흐름

| 단계 | 결과 | 코드 | 설명 문서 |
|---|---|---|---|
| 1. 후보 목록과 질의 150개 | `corpus_<CC>.jsonl`, `queries.jsonl` | `pooling/scripts/build_corpus.py` | `pooling/docs/풀링_방법_설명.md` 2절 |
| 2. 임베딩 (EmbeddingGemma 2, Qwen3-VL-Embedding-2B) | `emb/<모델>/<CC>.npz` | `embed_corpus.py`, `embed_multi.py`, `run_embed_pool.sh` | 같은 문서 3절 |
| 3. 풀 구성 (S1~S5 상위 5개 합집합 + 중간 2 + 무작위 2) | `pooling_v1` (23,261쌍) | `build_pools.py`, `make_judge_files.py`, `pool_stats_detail.py` | 같은 문서 4·6절 |
| 4. 러시아 OCR 반영 후 RU 풀 교체 | `pooling_v1` (RU 교체본) | `add_ru_ocr.py`, `run_embed_ru.sh`, `check_ru_emb.py`, `ru_swap_and_pool.sh`, `replace_ru_pool.py`, `check_ru_replace.py` | 같은 문서 4.5절 |
| 5. 질의 280개(사용 의도 28개 × 10)로 확장 | `pooling_v2` (43,339쌍) | `extend_queries.py`, `run_embed_v2.sh`, `check_query_emb.py`, `v2_pool.sh`, `extend_pool.py`, `check_v2.py`, `count_intents.py` | `pooling/docs/확장_설명.md` |
| 6. 문구 칸이 빈 후보 933개 제거 | `pooling_v2_ocr_clean` (41,934쌍) | `ocr_clean/filter_empty_text.py` | `ocr_clean/확인_결과.md` |
| 7. 판정자용 눈가림 사본 | `judge/pairs_blind.csv`, `pilot_pair_ids.txt`, `image_map.csv`, `converted/` | `ocr_clean/build_judge_copy.py`, `gif_sheets.py` | 같은 문서 "판정용 사본" |
| 8. LLM 에이전트 판정 | `labels/labels_<판정자>.jsonl` | `judge/tools/jt.py` | `judge/AGENT.md`, `judge/subagent_brief.md` |
| 9. 문구 있는 밈만으로 다시 풀링: 질의 OCR, 빈 문구·글자 없음·KR GIF 제거, 기존 쌍 번호 유지 | `pooling_v3_text` (42,966쌍) | `v3_queries.py`, `ocr_queries.py`, `finalize_queries.py`, `run_embed_v3.sh`, `corpus_keep.py`, `build_pool_v3.py`, `check_v3.py`, `v3_pool.sh` | `pooling/docs/문구풀_v3_설명.md` |
| 10. 그 나라 언어 문구가 있는 밈만으로 다시 풀링: 후보 OCR, 글자 영역 검출, 언어 판정, 눈 확인, 무작위 검수 | `pooling_v4_lang` (43,030쌍) | `setup_ocr_env.sh`, `ocr_corpus.py`, `detect_corpus.py`, `run_detect_corpus.sh`, `lang_check.py`, `presence_check.py`, `v4_queries.py`, `run_embed_v4.sh`, `combine_v4.py`, `build_pool_v4.py`, `check_v4.py`, `v4_pool.sh`, `audit_pool.py`, `v4_report.py`, `pooling/manual/*.csv` | `pooling/docs/언어풀_v4_설명.md` |
| 11. 판정자용 사본과 기존 판정 이어받기 | `judge_opus_v3`, `judge_opus_v4` | `judge/make_judge_copy_v3.py`, `judge/make_judge_copy_v4.py` | `judge/AGENT.md` 0절 |
| 12. 사람 판정용 영어-한국 100쌍 | `human_eval_EN_KR_100_pairs_v4` | `human_eval/make_human_eval_kr100.py` | `human_eval/방법.md` |
| 13. 판정자 간 일치도와 검정 (κ, α, 시스템 순위 τ, 비열등성, Alternative Annotator Test) | `agreement/results.md`, `results.json` | `agreement/agreement.py` | `agreement/방법.md` |
| 14. 검색 시스템 진단: S1(Gemma 이미지+문구)이 가장 낮은 이유(허브 현상)와 입력 형식을 바꾼 재임베딩 | `system_diag/results/` | `system_diag/scripts/*.py`, `run_var2.sh`, `run_eg_sym.sh` | `system_diag/결과.md`, `system_diag/팀원용_설명.md` |
| 15. 벤치마크 타당성 점검: 기존 임베딩 모델 12개(입력·차원·4비트 변형까지 시스템 21개)와 BM25를 Opus·GPT 판정으로 평가해, 결과 전에 정한 기대 순위(H1~H5)가 나오는지 확인 | `bench_check/results/` | `bench_check/scripts/*.py`, `run_local.sh` | `bench_check/기대순위.md`(사전 등록), `bench_check/결과.md` |

## 폴더

```
pooling/
  scripts/   1~5, 9~10단계. 서버에서 실제로 돌린 스크립트 사본
  docs/      풀링_방법_설명.md (1~4단계), 확장_설명.md (5단계), 문구풀_v3_설명.md (9단계), 언어풀_v4_설명.md (10단계)
  manual/    눈으로 보고 내린 결정 (9~10단계 입력)
    manual_no_text.csv     처음 질의 150개 중 문구 없는 질의 (pooling_v1_text 때 확인, v3_queries.py 입력)
    query_manual.csv       질의 280개를 모두 보고 정한 유지·교체 (13건)
    lang_manual.csv        언어 판정이 애매한 후보의 결정 (643건)
    presence_manual.csv    이미지에 글자가 있는지 애매한 후보의 결정 (135건)
    override_manual.csv    자동 기준은 통과했지만 무작위 검수·2차 검수에서 뺀 후보 (63건)
ocr_clean/
  filter_empty_text.py    6단계 재현 (팀원이 만든 풀과 같은 결과인지 --check로 비교)
  check_teammate_pool.py  팀원 풀과 pooling_v2 대조
  scan_images.py          이미지 실제 형식, 글자 없는 문구 확인
  build_judge_copy.py     7단계
  gif_sheets.py           움직이는 GIF의 네 프레임을 2x2로 붙인 사본
  확인_결과.md, 점수_기준표.md
judge/
  AGENT.md, subagent_brief.md, tools/jt.py   8단계 판정 지침과 보조 도구 (pooling_v4_lang판)
  make_judge_copy_v3.py, make_judge_copy_v4.py   11단계
human_eval/
  make_human_eval_kr100.py   12단계
  방법.md                    뽑은 방법과 검증
  selection.csv              자리별 이전 쌍과 새 쌍
  new_translations.csv       새 질의 5개의 번역·설명 (스크립트 입력)
agreement/
  agreement.py               13단계
  방법.md                    지표와 검정, GPT vs Opus 결과 해석
  results.md, results.json   GPT vs Opus 결과 (집계값만)
system_diag/
  결과.md                    14단계: S1이 낮은 이유(허브), Gemma vs Qwen, 입력 형식을 바꾼 실험 (자세한 판)
  팀원용_설명.md             같은 내용의 쉬운 설명과 앞으로 할 일
  nDCG5_권장설정.md          권장 설정으로 다시 잰 nDCG@5 결과만 (전체·문화권별·쌍별 검정·판정자 일치)
  scripts/                   진단·재임베딩·평가 스크립트 (서버 analysis/gemma_diag 에서 실행)
  results/                   집계 결과 (쌍별 점수와 밈 문구 목록은 넣지 않음)
bench_check/
  기대순위.md                15단계: 결과를 보기 전에 정한 모델, 설정, 기대(H1~H5), 판단 규칙
  결과.md                    가설별 판정, 전체·문화권별 표, 판정자 일치, 4비트 영향, 사전 등록과 달라진 점
  scripts/                   임베딩·평가·보고 스크립트 (로컬 PC에서 run_local.sh 로 실행)
  results/                   report.json, report.md, culture_tables.md (집계값만)
```

## 다시 돌리기

### 환경

- 1~5, 9~10단계: Linux 서버, NVIDIA RTX 4090. Python 환경 세 개를 썼습니다.
  - `envs/egemma`: 코퍼스, 풀 구성, 통계 (numpy, Pillow)
  - `envs/gpu_st`: 임베딩. torch 2.14.1+cu126, transformers 5.20.1, sentence-transformers 6.1.0
  - `envs/ocr`: EasyOCR 1.7.2(문구 읽기, CRAFT 글자 영역 검출), 언어 판정용 wordfreq 3.1.1, lingua-language-detector 2.1.1. `pooling/scripts/setup_ocr_env.sh`로 만들고 torch는 `gpu_st` 것을 함께 씁니다. wordfreq와 lingua는 이 스크립트에 없으므로 같은 환경에 따로 설치합니다.
- 6~8, 11~12단계: Python 3.12 (Pillow). Windows에서 돌렸습니다.
- 13단계: Python 3.12, numpy 2.5.3, scipy 1.18.1, statsmodels 0.15.0. Windows에서 돌렸습니다.
- 15단계: Windows 11, RTX 5060 8GB, Git Bash. 환경 두 개를 썼습니다.
  - `envs/bench`: torch 2.14.1+cu130, transformers 5.20.1, sentence-transformers 6.1.0, accelerate 1.16.0, bitsandbytes 0.50.2
  - `envs/gme`: GME 원격 코드용. torch 2.14.1+cu130, transformers 4.51.3, sentence-transformers 3.4.1
  - 실행 방법은 `bench_check/결과.md` 11절에 있습니다.

### 경로 바꾸기

서버 스크립트는 서버 경로 `/data/project/smjeon/multimodal`(아래 `$R`)을 그대로 담고 있습니다. 다른 곳에서 돌리려면 아래 위치를 고칩니다.

| 파일 | 값 |
|---|---|
| `*.sh` | `R=/data/project/smjeon/multimodal` |
| `build_pools.py`, `check_query_emb.py`, `check_ru_emb.py`, `corpus_keep.py`, `ocr_corpus.py`, `detect_corpus.py`, `lang_check.py`, `presence_check.py`, `build_pool_v3.py`, `check_v3.py`, `build_pool_v4.py`, `check_v4.py` | `P = "/data/project/smjeon/multimodal/pooling"` |
| `v3_queries.py`, `ocr_queries.py`, `ocr_corpus.py`, `detect_corpus.py`, `presence_check.py` | EasyOCR `model_storage_directory` |
| `embed_corpus.py` | `sys.path.insert(...)`: `embed_multi.py`가 있는 폴더. 이 저장소의 `pooling/scripts`로 바꾸면 됩니다 |

서버 폴더 구성은 이렇습니다.
- `$R/datasets`: 원 데이터셋
- `$R/pooling/{corpus,emb,export,v2,v3,v4,text_filter,logs,archive,ru_ocr}`
- `$R/pooling/ru_ocr/russian_memes_ocr.csv`: 러시아 밈 OCR 결과. 이 저장소의 `pooling/ru_ocr/`에 같은 파일이 있습니다
- `$R/pooling/scripts`: 이 저장소의 `pooling/scripts`

### 1~4단계: pooling_v1

```bash
R=/data/project/smjeon/multimodal
$R/envs/egemma/bin/python -I $R/pooling/scripts/build_corpus.py $R/datasets $R/pooling/corpus 150
GPU=3 bash $R/pooling/scripts/run_embed_pool.sh
$R/envs/egemma/bin/python -I $R/pooling/scripts/build_pools.py $R/pooling/export/pooling_v1
$R/envs/egemma/bin/python -I $R/pooling/scripts/make_judge_files.py $R/pooling/export/pooling_v1
$R/envs/egemma/bin/python -I $R/pooling/scripts/pool_stats_detail.py $R/pooling/export/pooling_v1
# 러시아 OCR 반영
$R/envs/egemma/bin/python -I $R/pooling/scripts/add_ru_ocr.py $R/pooling/archive/ru_no_text/corpus_RU.jsonl $R/pooling/ru_ocr/russian_memes_ocr.csv $R/pooling/ru_ocr/corpus/corpus_RU.jsonl
GPU=1 bash $R/pooling/scripts/run_embed_ru.sh
bash $R/pooling/scripts/ru_swap_and_pool.sh
```

`pair_id`는 RU 문구가 없던 상태로 풀을 만든 뒤 RU만 교체한 결과입니다. `build_pools.py`를 6개 문화권에 한 번에 다시 돌리면 pair 내용은 같아도 번호가 달라집니다(`풀링_방법_설명.md` 9절).

### 5단계: pooling_v2

```bash
cd $R/pooling && mkdir v2
$R/envs/egemma/bin/python -I scripts/extend_queries.py $R/datasets corpus/queries.jsonl v2
GPU=1 bash scripts/run_embed_v2.sh
bash scripts/v2_pool.sh
```

### 6단계: 문구 칸이 빈 후보 제거

```bash
python -I ocr_clean/filter_empty_text.py <pooling_v2> <출력: pooling_v2_ocr_clean> [--check <팀원 pooling_v2_ocr_clean>]
```

팀원이 따로 만든 풀을 같은 규칙으로 다시 만듭니다. 후보 문구가 공백뿐이면 그 후보의 pair를 모두 빼고, 빈자리는 채우지 않습니다. `--check`로 비교해 보니 pair 41,934개와 밈 17,627개(질의 280, 후보 17,347)의 값이 팀원 파일과 모두 같았습니다.

### 7단계: 판정용 사본

```bash
python -I ocr_clean/build_judge_copy.py <pooling_v2> <pooling_v2_ocr_clean> <출력 폴더>
python -I ocr_clean/gif_sheets.py <출력 폴더>   # 움직이는 GIF 16장의 첫 프레임 사본을 네 프레임 2x2로 바꿈
```

결과 폴더에 판정 지침과 도구를 넣으면 판정자에게 주는 폴더가 됩니다. 이 단계에 쓴 pooling_v2판 지침은 개발 저장소의 이전 판에만 있고 이 공개본에는 없습니다(지금의 `judge/`는 pooling_v4_lang판입니다). 이 두 명령을 다시 돌려 실제 판정에 쓴 사본과 비교했고, `pairs_blind.csv`, `pilot_pair_ids.txt`, `image_map.csv`, 변환 이미지 487장이 바이트 단위로 같았습니다.

### 8단계: 판정

판정자 에이전트에게 `pooling_v4_lang/docs/AGENT.md`(이 저장소의 `judge/AGENT.md`)를 읽고 따르게 합니다. 기록, 검증, 합치기는 모두 `jt.py`가 합니다.

```bash
python -I pooling_v4_lang/judge/tools/jt.py verify <판정자>
python -I pooling_v4_lang/judge/tools/jt.py next <판정자> main <K>
python -I pooling_v4_lang/judge/tools/jt.py merge <판정자>
python -I pooling_v4_lang/judge/tools/jt.py stats <판정자> main
```

### 9단계: pooling_v3_text

후보 중 데이터셋 문구가 비었거나 글자가 없는 밈과 한국 GIF를 빼고, 영어 질의는 이미지 속 글자만 OCR로 다시 읽어 임베딩합니다. 문구가 없는 질의는 같은 사용 의도의 다음 순번으로 바꿉니다. 이전 풀에 있던 (질의, 후보) 쌍은 같은 `pair_id`를 씁니다. 자세한 규칙은 `pooling/docs/문구풀_v3_설명.md`에 있습니다.

```bash
cd $R/pooling && mkdir -p v3 text_filter
cp <이 저장소>/pooling/manual/manual_no_text.csv text_filter/
export EASYOCR_MODULE_PATH=$R/cache/easyocr XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch CUDA_VISIBLE_DEVICES=2
$R/envs/ocr/bin/python -I scripts/v3_queries.py $R/datasets v2/queries_all.jsonl text_filter/manual_no_text.csv v3   # 예비 질의, 움직이는 이미지
$R/envs/ocr/bin/python -I scripts/ocr_queries.py v3          # 질의 OCR
$R/envs/ocr/bin/python -I scripts/finalize_queries.py v3     # 질의 교체
GPU_E=1 GPU_Q=2 bash scripts/run_embed_v3.sh                 # 질의 임베딩
$R/envs/ocr/bin/python -I scripts/corpus_keep.py v3          # 후보 제외 목록
bash scripts/v3_pool.sh                                      # 풀, 판정 파일, 확인 (pooling_v2 체크섬을 앞뒤로 비교)
```

### 10단계: pooling_v4_lang

9단계 결과에 이어서 합니다. 후보마다 그 나라 언어로 OCR을 하고 CRAFT로 글자 영역을 잽니다. 데이터셋 문구와 OCR 결과로 언어를 판정한 뒤, 애매한 후보는 눈으로 본 결정(`pooling/manual/`)을 따릅니다. 자세한 기준, 무작위 검수 결과와 한계는 `pooling/docs/언어풀_v4_설명.md`에 있습니다.

```bash
cd $R/pooling && mkdir -p v4 v3/ocr v3/detect
cp <이 저장소>/pooling/manual/{query,lang,presence,override}_manual.csv v4/
export EASYOCR_MODULE_PATH=$R/cache/easyocr XDG_CACHE_HOME=$R/cache TMPDIR=$R/cache/tmp TORCH_HOME=$R/cache/torch
# 후보 OCR: 문화권마다, 샤드 i = 0..n-1 (이어서 돌릴 수 있음)
CUDA_VISIBLE_DEVICES=1 $R/envs/ocr/bin/python -I scripts/ocr_corpus.py <CC> <i/n> v3/ocr/ocr_<CC>_<i>.csv
# 글자 영역: 샤드 i = 0..3
GPU=1 bash scripts/run_detect_corpus.sh KR,IN,EG,ID,RO,RU <i/4> $R/pooling/v3/detect/boxes_<i>.csv
$R/envs/ocr/bin/python -I scripts/lang_check.py v4                         # 언어 판정, 확인 대상 목록·모음 이미지
CUDA_VISIBLE_DEVICES=1 $R/envs/ocr/bin/python -I scripts/presence_check.py v4  # 글자 유무, 확인 대상 모음 이미지
$R/envs/ocr/bin/python -I scripts/v4_queries.py v3 v4                      # 질의 확정 (query_manual.csv)
GPU_E=1 GPU_Q=2 bash scripts/run_embed_v4.sh                                # 질의 임베딩
$R/envs/ocr/bin/python -I scripts/combine_v4.py v3 v4                       # 최종 코퍼스 (*_manual.csv 반영)
bash scripts/v4_pool.sh                                                     # 풀, 판정 파일, 검증 (v3·v2 체크섬 비교)
$R/envs/ocr/bin/python -I scripts/audit_pool.py export/pooling_v4_lang v4/audit 50 audit_v4   # 무작위 검수용 모음 이미지
$R/envs/egemma/bin/python -I scripts/v4_report.py v4 export/pooling_v4_lang                    # 문서용 숫자
```

- `run_detect_corpus.sh`는 pooling_v1_text 때 같은 설정(첫 프레임, 긴 변 1280px, CRAFT)으로 잰 `text_filter/text_boxes.csv`를 다시 씁니다. 이 파일이 없으면 `detect_corpus.py`를 직접 부르고, 넷째 인자에 `-`를 줍니다. 그러면 모두 새로 잽니다.
- `lang_check.py`와 `presence_check.py`가 만드는 확인 대상 목록은 사람이 눈으로 보고 결정한 것입니다. 그 결정이 `pooling/manual/`의 CSV입니다. `combine_v4.py`는 확인 대상인데 결정이 없는 후보가 있으면 멈춥니다.

### 11단계: 판정자용 사본

풀 폴더를 작업 폴더 아래로 내려받은 뒤 Windows에서 실행했습니다. 사본에는 눈가림 목록, 변환 이미지(형식이 다르거나 너무 큰 이미지의 PNG), 판정 지침이 들어갑니다. 같은 판정자의 이전 판정 중 새 풀에 그대로 남은 쌍(같은 `pair_id`)의 기록은 내용을 바꾸지 않고 옮깁니다.

```bash
python -I judge/make_judge_copy_v3.py <작업 폴더>                 # pooling_v3_text → judge_opus_v3 (judge_opus 판정 이어받음)
python -I judge/make_judge_copy_v4.py <작업 폴더>                 # pooling_v4_lang → judge_opus_v4 (judge_opus_v3, judge_opus 판정 이어받음)
python -I judge/make_judge_copy_v4.py <작업 폴더> --import-only   # 판정 시작 전, judge_opus_v3에 그사이 쌓인 판정만 더 옮김
```

### 12단계: 사람 판정용 영어-한국 100쌍

이전 표본(`pooling_v2`에서 뽑은 `human_eval_EN_KR_100_pairs`)의 질의 자리는 유지합니다. 각 자리의 한국 쌍은, 새 풀에서 균등하게 뽑은 것과 분포가 같으면서 이전 쌍을 최대한 남기도록 고릅니다. 방법과 검증은 `human_eval/방법.md`에 있습니다.

```bash
python -I human_eval/make_human_eval_kr100.py <작업 폴더> <이전 표본 폴더> <출력 폴더> \
    --translations human_eval/new_translations.csv --record selection.csv
```

### 13단계: 판정자 간 일치도와 검정

기본 지표(이차 가중 κ, 정확·±1 일치율, 이진 κ, Kendall τ)에 Krippendorff's α, 체계적 차이 검정, 비열등성, Alternative Annotator Test를 더했습니다. 신뢰구간은 질의 단위 군집 부트스트랩입니다. 지표 설명과 GPT vs Opus 결과 해석은 `agreement/방법.md`에 있습니다. 풀 폴더와 판정 폴더가 들어 있는 작업 폴더에서 실행합니다.

```bash
python -I agreement/agreement.py --pool pooling_v4_lang \
    --llm gpt=judge_gpt_v4/pooling_v4_lang/labels/labels_gpt.jsonl \
    --llm opus=judge_opus_v4/pooling_v4_lang/labels/labels_opus.jsonl \
    --split opus=2026-11-05T20:00 --out <출력 폴더>
# 사람 점수가 생기면 --human <밈쌍_목록.csv (pair_id, <이름>_score 열)> 를 더함
```

공개본에서는 저장소 루트에서 공개 파일로 바로 돌립니다. 코드는 공개본의 열 이름과 위 작업 파일의 열 이름을 모두 읽고, `agreement/results.md`가 그대로 다시 나옵니다.

```bash
python -I agreement/agreement.py --pool data \
    --llm gpt=data/judgments/gpt.jsonl --llm opus=data/judgments/opus.jsonl \
    --human data/human/labels.csv --out <출력 폴더>
```

## 숫자 요약

| | pooling_v1 | pooling_v2 | ocr_clean | pooling_v3_text | pooling_v4_lang (판정 대상) |
|---|---:|---:|---:|---:|---:|
| 후보 코퍼스 | 93,116 | 93,116 | 93,116 | 88,084 | 87,555 |
| 질의 | 150 | 280 | 280 | 280 | 280 |
| pair | 23,261 | 43,339 | 41,934 | 42,966 | 43,030 |
| 고유 후보 | 12,135 | 18,280 | 17,347 | 17,502 | 17,584 |
| 블록 (질의 × 문화권) | 900 | 1,680 | 1,680 | 1,680 | 1,680 |

ocr_clean은 풀에서 pair만 뺀 것이라 코퍼스 수는 그대로입니다. `pooling_v4_lang`의 43,030쌍 중 36,582쌍은 앞 풀들과 같은 `pair_id`를 쓰므로 그 판정을 그대로 씁니다.
