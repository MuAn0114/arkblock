# ArkBlocks

AI를 처음 배우는 사람을 위한 블록 코딩 방식의 딥러닝 학습 도구입니다.
코드 대신 데이터셋과 레이어 블록을 연결하면서, 데이터가 어떤 단계를 거쳐 모델을 학습시키는지 눈으로 보고 익히도록 만든 Windows 데스크톱 앱입니다.

```mermaid
flowchart LR
  A[MNIST] --> B[Conv2D] --> C[MaxPooling2D] --> D[Flatten] --> E[Dense]
```

대학교 3학년 2학기에 진행한 프로젝트의 클라이언트입니다.

> 학습을 담당하던 서버 코드는 유실되어 이 저장소에 없습니다.
> 모델을 설계하고 JSON으로 확인하는 단계까지 동작합니다.

## 주요 기능

- **블록 편집기**: 데이터셋과 레이어 블록을 캔버스에 놓고, 포트를 끌어 연결
- **레이어 옵션**: 블록마다 하이퍼파라미터 입력
- **모델 JSON 변환**: 블록의 연결 관계와 옵션을 Keras 형식을 목표로 한 모델 설정 JSON으로 변환
- **이미지 데이터셋 만들기**: 클래스별로 이미지 폴더를 불러와 데이터셋으로 저장
- **프로젝트 관리**: 캔버스 자동 저장과 복원, 미리보기 이미지, 같은 PC의 사용자 간 프로젝트 공유

## 기술 스택

C#, .NET 8, WinUI 3 (Windows App SDK), CommunityToolkit.Mvvm, Win2D, Lottie

## 구조

| 경로 | 역할 |
|---|---|
| `Pages` | 로그인, 프로젝트, 모델 설계, 데이터셋, 공유 화면 |
| `Node` | 캔버스에 놓는 블록 컨트롤 |
| `Control` | 블록 연결을 모델 JSON으로 변환 |
| `Datas` | 데이터 모델과 로컬 JSON 저장 |
| `ViewModel` | 로그인·회원가입 상태 관리 |

## 빌드

Windows와 .NET SDK 8 이상이 필요합니다. Visual Studio에서 `ArkBlock_Desktop_Client.sln`을 열거나 아래 명령을 실행합니다.

```
dotnet build ArkBlock_Desktop_Client/ArkBlock_Desktop_Client.csproj -p:Platform=x64
```

## 제한 사항

- 모델 학습과 코드 변환은 동작하지 않습니다.
- 계정은 PC 안에 암호화 없이 저장되는 시연용입니다. 실제로 쓰는 비밀번호를 입력하지 마세요.
