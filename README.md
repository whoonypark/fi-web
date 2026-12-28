# Feeding Intolerance Research Calculator

중환자의 feeding intolerance(FI)를 환자-일 단위로 계산하는 연구용 웹페이지입니다. 서버 없이 브라우저에서 계산하며, 입력값을 저장하거나 전송하지 않습니다.

> For research use only. Not for clinical decision-making. Do not enter patient identifiers.

**지금 들어 있는 것은 연습용 모델입니다.** 무작위로 만든 가상 숫자로 학습했으며, 환자 데이터나 논문 결과와 관계가 없습니다.

`index.html` 하나에 화면, 모델, 계산 프로그램이 모두 들어 있습니다. 두 번 클릭하면 열리고, 인터넷이 없어도 동작합니다. Chrome 97, Safari 16.4 이상이 필요합니다(기능 지원표 기준이며, 옛 버전에서 직접 시험하지는 않았습니다).

## 계산 순서

`입력 → 빈 값 채우기 → 표준화(64비트) → AdaBoost(ONNX) → 임계값 비교`

AdaBoost는 [ONNX Runtime Web](https://onnxruntime.ai/) 1.31.1이 브라우저 안에서 계산합니다(WebAssembly, CPU, 스레드 1개).

빈 값을 채우는 방법은 `config.json`에서 고릅니다.

| 값 | 방법 |
|---|---|
| `"median"` | 학습 데이터의 중앙값 |
| `"mice"` | 중앙값에서 시작해, 다른 입력값으로 계산한 트리 예측값으로 차례로 바꾸는 MICE 방식 |

`"mice"`도 **논문에서 쓴 imputer와 다릅니다.** 논문의 imputer는 웹에 없는 변수를 쓰고 실제 환자의 값을 가져오므로 웹에 넣을 수 없습니다. 그래서 21개 변수만으로 따로 학습합니다. 어느 방법이든 빈 값이 있으면 연구 모델과 결과가 다를 수 있습니다. 무작위 요소가 없어 같은 입력이면 항상 같은 결과가 나옵니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `index.html` | 완성된 페이지. 직접 고치지 않고 `tools/build_html.mjs`로 다시 만듭니다 |
| `src/index.html`, `src/style.css`, `src/app.js` | 화면 |
| `src/impute.js` | 빈 값 채우기 |
| `src/score.js` | 표준화와 ONNX 계산 |
| `src/model.js` | 입력 검사. 예전 AdaBoost 계산 코드는 검증 비교용으로 남겨 두었습니다 |
| `config.json` | 빈 값을 채우는 방법 |
| `model.demo.json`, `model.demo.onnx`, `imputer.demo.json` | 연습용 모델과 imputer |
| `tools/fields.json` | 화면에 보이는 이름, 단위, 허용 범위 |
| `tools/export_model.py`, `tools/export_onnx.py` | 학습된 모델을 JSON과 ONNX로 변환 |
| `tools/build_html.mjs` | HTML 파일 하나로 만들기 |
| `tools/verify.py`, `tools/verify_browser.py` | 검증 (`run_model.mjs`, `inputs.test.mjs`, `build_test_pages.mjs`를 함께 씁니다) |
| `tools/train_demo_model.py` | 연습용 모델 학습 |
| `tools/train_web_imputer.py`, `tools/compare_imputers.py` | 웹용 imputer 학습과 방법 비교. 실제 데이터로는 연구실 서버에서만 실행합니다 |
| `licenses/` | HTML에 함께 넣는 ONNX Runtime의 라이선스 문구 |

## 처음 한 번: 준비

Python 3.11과 Node.js가 필요합니다. 명령은 모두 이 폴더에서 실행합니다.

### macOS (터미널)

```bash
brew install uv node libomp
```

```bash
uv venv --python 3.11 --seed .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
npm ci
```

```bash
.venv/bin/playwright install webkit
```

`libomp`는 imputer를 학습할 때만, `webkit`은 브라우저 검증에만 필요합니다. 브라우저 검증에는 Google Chrome도 있어야 합니다.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
npm ci
```

```powershell
.venv\Scripts\playwright.exe install webkit
```

아래 명령은 macOS 기준입니다. Windows에서는 `.venv/bin/python`을 `.venv\Scripts\python.exe`로 바꿔 실행합니다.

## 실제 모델로 만들기

> **중요:** 연구 책임자가 **"실제 모델 배포 승인"** 이라고 말하기 전에는 실제 모델, 실제 통계값, 실제 imputer와 이것이 들어간 HTML을 커밋하거나 push하지 않습니다. 이 레포와 웹페이지는 공개입니다. HTML 안의 모델은 Base64 글자로 바뀌어 있을 뿐 암호화된 것이 아니므로, 파일을 받은 사람은 누구나 모델을 꺼낼 수 있습니다. [MIMIC 안내](https://mimic.mit.edu/docs/community/derived)는 MIMIC에서 만든 모델을 민감 정보로 다루고 PhysioNet에서 원본과 같은 조건으로 공유하라고 권합니다. 승인 전에 이 조건과 기관 IRB를 확인하세요.

### 1. 파일 모으기

`private/real/` 폴더에 아래 두 파일을 넣습니다. `private/`는 Git에서 제외됩니다. 환자 단위 자료(CSV, `arrays.npz`)는 필요하지 않으니 받지 마세요.

| 파일 | 내용 |
|---|---|
| `cycle_0X.joblib` | 최종 실행에서 대표로 고른 AdaBoost 체크포인트 하나. 임계값도 이 안에 있습니다 |
| `fi_train_scaler_stats.json` | 그 모델의 학습 데이터에서 구한 변수별 평균, 표준편차, 중앙값 |

`fi_train_scaler_stats.json`의 형식입니다. 목록마다 숫자가 21개씩, 모델 입력 순서대로 있어야 하고 반올림하지 않습니다.

```json
{
  "n_train_patient_days": 0,
  "n_train_fi_positive": 0,
  "feature_order": ["en_1day_sum_cc", "day_index", "..."],
  "mean_": [0.0, 0.0],
  "scale_": [1.0, 1.0],
  "median_original_units": [0.0, 0.0]
}
```

- `mean_`, `scale_`: 학습에 쓴 `StandardScaler`의 값입니다. 전처리를 다시 실행하면 MICE 결과가 달라질 수 있으므로, 저장된 표준화 행렬에서 역산한 값을 씁니다.
- `median_original_units`: 결측을 채운 뒤, 표준화하기 전의 중앙값입니다.

`.joblib` 파일은 열 때 코드를 실행할 수 있습니다. 출처를 아는 파일만 넣으세요.

### 2. 변수 정의 확인

이름, 단위, 허용 범위, 설명은 `tools/fields.json`에 있습니다. 모델을 새로 학습했다면 아래 기준이 그대로인지 확인합니다. 기준이 다르면 결과도 틀립니다.

- EN 투여량, `day_index`, `icu_day_index`는 당일 기준입니다. 나이와 체중은 ICU 입실 시 값입니다.
- 활력징후, 검사, SOFA, 배설량, 수액, 노르에피네프린은 전날 값입니다. GRV는 전날 하루 총합입니다.
- 일수는 24시간 단위가 아니라 날짜 차이로 셉니다. EN을 시작한 날과 ICU에 입실한 날이 각각 0일입니다.
- 모델은 EN 시작 후 0~14일에만 적용합니다. 14일을 넘으면 계산하지 않습니다.
- GRV, 배변, 구토는 측정하지 않았거나 기록이 없으면 0을 입력하도록 안내합니다. 빈칸을 0으로 읽지는 않습니다.

### 3. 변환

```bash
.venv/bin/python tools/export_model.py private/real
```

```bash
.venv/bin/python tools/export_onnx.py private/real
```

`model.json`과 `model.onnx`가 생깁니다. 둘 다 Git에서 제외됩니다. 다음 중 하나라도 맞지 않으면 이유를 표시하고 멈춥니다.

- scikit-learn 버전, 모델 종류, 변수 순서
- 두 파일의 학습 행 수와 FI 양성 수
- 정수 변수의 분기값. 원래 단위로 되돌렸을 때 `2.5일`처럼 정수의 중간이어야 합니다
- 중앙값이 `tools/fields.json`의 허용 범위 안에 있는지

### 4. HTML 만들기

```bash
node tools/build_html.mjs study
```

`private/share/FI_calculator_study_model_날짜.html`이 생깁니다. 위쪽에 "confidential test copy"가 표시됩니다. 실제 모델을 `index.html`로 만드는 기능은 일부러 넣지 않았습니다.

### 5. 검증

```bash
.venv/bin/python tools/verify.py private/real
```

```bash
.venv/bin/python tools/verify_browser.py private/real
```

둘 다 마지막 줄이 `ALL CHECKS PASSED`여야 합니다. `FAIL`이 하나라도 있으면 쓰지 않습니다.

- `verify.py`: 가상 입력으로 scikit-learn, 예전 JavaScript, ONNX를 비교합니다. 모든 분기점의 바로 위아래 값과 점수가 임계값과 같은 경우도 확인합니다.
- `verify_browser.py`: 완성된 HTML을 Chrome과 WebKit(Safari의 엔진)에서 네트워크 없이 엽니다. 가상 입력 2,000개를 화면에 넣어 비교하고, 외부 요청이 없는지, 잘못된 입력을 막는지, 모델이 손상되면 오류를 표시하는지 확인합니다. 뒤에 `--timing`을 붙이면 여는 시간만 잽니다.

정수가 아닌 변수의 평균, 표준편차, 중앙값이 맞는지는 이 검증으로 다 알 수 없습니다. 받은 파일의 출처를 따로 확인하세요.

## 웹용 imputer 만들기 (연구실 서버)

실제 데이터로 학습하는 일은 서버에서 사람이 직접 합니다. 연구 환경(miceforest 6.0.3, LightGBM 4.5.0)에서 실행합니다.

```bash
python tools/train_web_imputer.py --fi-repo 연구레포 --data-dir 데이터폴더 --model-dir 모델폴더
```

- Train set의 21개 변수만, 결측을 채우기 전 원래 단위로 씁니다. FI 결과, 식별자, 다른 변수는 넣지 않습니다.
- Train의 행이 모델을 학습한 행과 같은지, 선택 입력 13개의 모델이 모두 만들어졌는지, 잎마다 환자-일이 20개 이상인지 확인하고 아니면 멈춥니다.
- 결과 `imputer.json`에는 트리의 분기 변수, 분기값, 잎 값, 채우는 순서, 설정, 논문과 다르게 한 점만 들어갑니다.

이어서 두 방법을 비교합니다. Validation과 Holdout의 집계값만 출력하며, MIMIC-IV Test는 쓰지 않습니다.

```bash
python tools/compare_imputers.py --fi-repo 연구레포 --data-dir 데이터폴더 --model-dir 모델폴더 --imputer imputer.json
```

`imputer.json`만 이 폴더로 가져온 뒤 `config.json`의 `study`를 `"mice"`로 바꾸고, HTML을 다시 만들어 검증합니다. `imputer.json`도 승인 전에는 올리지 않습니다.

## 연습용 모델 다시 만들기

```bash
.venv/bin/python tools/train_demo_model.py
```

```bash
.venv/bin/python tools/export_model.py build/demo
```

```bash
.venv/bin/python tools/export_onnx.py build/demo
```

```bash
.venv/bin/python tools/train_web_imputer.py --demo
```

```bash
node tools/build_html.mjs demo
```

```bash
.venv/bin/python tools/verify.py build/demo
```

```bash
.venv/bin/python tools/verify_browser.py build/demo
```

`src/`, `config.json`, `tools/fields.json`을 고쳤을 때도 마지막 세 명령을 다시 실행합니다. `fields.json`을 고쳤다면 `export_model.py`부터 실행합니다.

## 배포

`main`에 push하면 1~2분 뒤 웹페이지에 반영됩니다. Git에 한 번 올린 파일은 나중에 지워도 기록에 남습니다. push 전에 `git status`로 실제 모델 파일이 목록에 없는지 확인하세요.

검색엔진 노출은 막혀 있습니다. 노출하려면 `src/index.html`의 `robots` 줄을 지우고 다시 만드세요.
