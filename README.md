# Feeding Intolerance Research Calculator

중환자의 feeding intolerance(FI)를 환자-일 단위로 계산하는 연구용 웹페이지입니다. 서버 없이 브라우저에서 계산하며, 입력값을 저장하거나 전송하지 않습니다.

> For research use only. Not for clinical decision-making. Do not enter patient identifiers.

**지금 들어 있는 것은 연습용 모델입니다.** 무작위로 만든 가상 숫자로 학습했으며, 환자 데이터나 논문 결과와 관계가 없습니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `index.html`, `style.css`, `app.js` | 화면 |
| `model.js` | 입력 검사와 AdaBoost 계산 |
| `config.js` | 사용할 모델 파일을 정하는 한 줄 |
| `model.demo.json` | 연습용 모델 |
| `tools/fields.json` | 화면에 보이는 이름, 단위, 허용 범위 |
| `tools/train_demo_model.py` | 연습용 모델 학습 |
| `tools/export_model.py` | 학습된 모델을 JSON으로 변환 |
| `tools/verify.py` | Python과 JavaScript 결과 비교 |

계산 순서는 `입력 → 빈 값은 중앙값으로 대체 → 표준화 → AdaBoost → 임계값 비교`입니다. 연구에서는 결측을 MICE로 채웠으므로, 빈 값이 있으면 연구 모델과 결과가 다를 수 있습니다.

## 처음 한 번: 준비

Python 3.11과 Node.js가 필요합니다. 명령은 모두 이 폴더의 PowerShell에서 실행합니다.

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 실제 모델로 바꾸기

> **중요:** 실제 모델(`model.json`)은 연구 책임자가 **"실제 모델 배포 승인"** 이라고 말하기 전에는 커밋하거나 push하지 않습니다. 이 레포와 웹페이지는 공개이므로, 올린 모델 파일은 누구나 내려받을 수 있습니다. [MIMIC 안내](https://mimic.mit.edu/docs/community/derived)는 MIMIC에서 만든 모델을 민감 정보로 다루고 PhysioNet에서 원본과 같은 조건으로 공유하라고 권합니다. 승인 전에 이 조건과 기관 IRB를 확인하세요.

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

```powershell
.venv\Scripts\python.exe tools\export_model.py private\real
```

`model.json`이 생깁니다. 다음 중 하나라도 맞지 않으면 이유를 표시하고 멈춥니다.

- scikit-learn 버전, 모델 종류, 변수 순서
- 두 파일의 학습 행 수와 FI 양성 수
- 정수 변수의 분기값. 원래 단위로 되돌렸을 때 `2.5일`처럼 정수의 중간이어야 합니다
- 중앙값이 `tools/fields.json`의 허용 범위 안에 있는지

### 4. 검증

```powershell
.venv\Scripts\python.exe tools\verify.py private\real
```

마지막 줄이 `ALL CHECKS PASSED`여야 합니다. 가상 입력 1,000개의 점수 차이가 1e-9 이하이고 판정이 모두 같은지, 빈 값과 잘못된 값을 제대로 처리하는지 확인합니다. `FAIL`이 하나라도 있으면 배포하지 않습니다.

정수가 아닌 변수의 평균, 표준편차, 중앙값이 맞는지는 이 검증으로 다 알 수 없습니다. 받은 파일의 출처를 따로 확인하세요.

### 5. 모델 전환

`config.js`의 한 줄을 바꿉니다. 화면 코드는 고치지 않습니다.

```js
export const MODEL_FILE = "model.json";
```

"DEMO MODEL" 표시는 모델 파일의 `demo` 값에 따라 자동으로 사라집니다.

### 6. 로컬 실행

```powershell
.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
```

브라우저에서 <http://127.0.0.1:8000>을 엽니다. `index.html`을 직접 두 번 클릭하면 동작하지 않습니다.

### 7. 배포

**"실제 모델 배포 승인"을 받은 뒤에만** 진행합니다. `model.json`은 실수로 올라가지 않게 Git에서 제외되어 있어 `-f`가 필요합니다.

```powershell
git add -f model.json
```

```powershell
git add config.js
```

```powershell
git status
```

목록에 `model.json`과 `config.js`만 있는지 확인합니다. `model.json`에는 트리와 함께 학습 데이터의 변수별 평균, 표준편차, 중앙값이 들어 있습니다.

```powershell
git commit -m "Switch to the approved study model"
```

```powershell
git push
```

1~2분 뒤 웹페이지에 반영됩니다. Git에 한 번 올린 파일은 나중에 지워도 기록에 남습니다.

검색엔진 노출은 실제 모델에서도 막혀 있습니다. 노출하려면 `index.html`의 `robots` 줄을 지우세요.

## 연습용 모델 다시 만들기

```powershell
.venv\Scripts\python.exe tools\train_demo_model.py
```

```powershell
.venv\Scripts\python.exe tools\export_model.py build\demo
```

```powershell
.venv\Scripts\python.exe tools\verify.py build\demo
```
