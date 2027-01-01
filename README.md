# ArkBlocks

AI를 처음 배우는 사람을 위한 블록 코딩 방식의 딥러닝 학습 도구입니다.
코드 대신 데이터셋과 레이어 블록을 연결하면서, 데이터가 어떤 단계를 거쳐 모델을 학습시키는지 눈으로 보고 익히도록 만든 Windows 데스크톱 앱입니다.

```mermaid
flowchart LR
  A[MNIST] --> B[Conv2D] --> C[MaxPooling2D] --> D[Flatten] --> E[Dense]
```

| 항목 | 내용 |
|---|---|
| 기간 | 2025.09 ~ 2025.12 (대학교 3학년 2학기) |
| 과정 | 창업대체학점과정, SW중심대학 창업보육지원 프로그램 |
| 담당 | Windows 클라이언트 전체 (UI, 블록 편집기, 모델 JSON 변환, 데이터셋 전처리, 공유 기능) |

> 이 저장소의 클라이언트는 2025년 11월 9일 버전을 바탕으로 합니다. 이후에 작업한 학습 결과 차트 등은 들어 있지 않습니다.
> 당시의 서버 코드는 유실되었습니다. `server` 폴더는 2027년 1월에 새로 만든 학습 서버입니다.

## 주요 기능

- **블록 편집기**: 데이터셋과 레이어 블록을 캔버스에 놓고, 포트를 끌어 연결
- **레이어 옵션**: 블록마다 하이퍼파라미터 입력
- **모델 JSON 변환**: 블록의 연결 관계와 옵션을 Keras 형식을 목표로 한 모델 설정 JSON으로 변환
- **모델 학습**: 설계한 모델을 실제로 학습시키고, 회차마다 정확도를 표시
- **이미지 데이터셋 만들기**: 클래스별로 이미지 폴더를 불러와 데이터셋으로 저장
- **프로젝트 관리**: 캔버스 자동 저장과 복원, 미리보기 이미지, 같은 PC의 사용자 간 프로젝트 공유

## 개발 과정

| 시기 | 작업 |
|---|---|
| 2025.09 | WinUI 3와 MVVM 학습, 로그인·메인 화면, 블록 연결선 드래그 |
| 2025.10 | 화면을 옮겨도 유지되는 캔버스, 이미지 데이터셋 전처리, 프로젝트 공유와 캔버스 미리보기 |
| 2025.11 초 | 블록 구조 공통화, 블록 연결을 모델 JSON으로 변환 |

## 기술 스택

- **앱**: C#, .NET 8, WinUI 3 (Windows App SDK), CommunityToolkit.Mvvm, Win2D, Lottie
- **학습 서버**: Python, Keras (TensorFlow)

## 구조

```mermaid
flowchart LR
  A[블록 편집기] -->|모델 JSON| B[학습 서버]
  B --> C[Keras 모델 생성·학습]
  C -->|진행률과 정확도| A
```

| 경로 | 역할 |
|---|---|
| `server` | 모델 JSON을 Keras 모델로 바꿔 학습 |
| `Pages` | 로그인, 프로젝트, 모델 설계, 데이터셋, 공유 화면 |
| `Node` | 캔버스에 놓는 블록 컨트롤 |
| `Control` | 블록 연결을 모델 JSON으로 변환, 학습 서버와 통신 |
| `Datas` | 데이터 모델과 로컬 JSON 저장 |
| `ViewModel` | 로그인·회원가입 상태 관리 |

## 학습 서버 실행

Python 3.10 이상이 필요합니다. 앱과 같은 PC에서 실행한 뒤 앱의 "학습하기" 버튼을 누릅니다.

```
cd server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

서버 테스트는 `server` 폴더에서 `python -m unittest`로 실행합니다.

## 앱 빌드

Windows와 .NET SDK 8 이상이 필요합니다. Visual Studio에서 `ArkBlock_Desktop_Client.sln`을 열거나 아래 명령을 실행합니다.

```
dotnet build ArkBlock_Desktop_Client/ArkBlock_Desktop_Client.csproj -p:Platform=x64
```

## 제한 사항

- 기본 데이터셋(MNIST, Fashion MNIST, CIFAR10, CIFAR100)만 학습할 수 있습니다. 직접 만든 데이터셋은 아직 지원하지 않습니다.
- 블록은 갈라지지 않는 한 줄 구조만 학습할 수 있습니다.
- 코드 변환은 동작하지 않습니다.
- 계정은 PC 안에 암호화 없이 저장되는 시연용입니다. 실제로 쓰는 비밀번호를 입력하지 마세요.
