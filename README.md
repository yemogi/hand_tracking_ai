# Hand Tracking Alkagi

프로젝트 목표와 개발 범위는 [project.md](project.md)를 참고하세요.

## 프로젝트 구조

- `src/`에는 게임 실행 코드와 기능별 Python 모듈을 둡니다.
- `assets/`에는 게임 이미지와 손 추적 모델 파일을 둡니다.


## Windows 개발 환경

이 프로젝트의 개발 환경은 Anaconda의 Conda로 관리합니다. 새 환경을 만들 때는 프로젝트 폴더에서 아래 명령을 실행하세요.

```powershell
conda env create --file environment.yml
```

이미 `ht_312` 환경이 있으면 같은 파일로 환경을 업데이트하세요.

```powershell
conda env update --name ht_312 --file environment.yml
```

프로젝트 폴더에서 아래 명령으로 게임을 실행하세요.

```powershell
conda run --name ht_312 python src/main.py
```

실행하면 Pygame 창이 열립니다. 창을 닫으면 프로그램이 종료됩니다.

## Windows 배포판 만들기

Python 없이 실행할 수 있는 배포판은 PyInstaller로 만듭니다. 프로젝트 폴더에서 아래 명령을 실행하세요.

```powershell
conda run --name ht_312 powershell -ExecutionPolicy Bypass -File build.ps1
```

`dist\Alkkagi\` 폴더에 실행 파일이 만들어지고, 그 폴더를 압축한 `dist\Alkkagi-windows.zip`도 함께 만들어집니다. 받는 사람은 zip을 풀고 `Alkkagi\Alkkagi.exe`를 실행하면 됩니다. 빌드에 넣을 에셋 목록은 [alkkagi.spec](alkkagi.spec)에 있으니, 게임이 새 에셋을 불러오게 되면 그 목록에도 추가하세요.

배포판은 아직 코드 서명이 없습니다. 그래서 받는 PC에서 SmartScreen 경고가 뜰 수 있고, 스마트 앱 컨트롤이 켜진 PC에서는 실행이 막힙니다.

## 네트워크 대전

네트워크 대전은 `server/`의 중계 서버를 거쳐 두 PC를 연결합니다. 방장이 "방 만들기"를 하면 5자리 코드가 나오고, 참가자가 "방 참가"에서 그 코드를 입력하면 대전이 시작됩니다. 서로 다른 네트워크에 있어도 됩니다.

게임은 별도 설정 없이 Render에 배포된 중계 서버(`wss://alkkagi-relay.onrender.com`)에 접속합니다. 배포 설정은 [render.yaml](render.yaml)에 있고, `server/` 아래가 바뀌면 자동으로 다시 배포됩니다.

Render 무료 플랜이라 15분 동안 접속이 없으면 서버가 잠듭니다. 그 뒤 처음 방을 만들 때는 서버가 깨어나느라 최대 1분쯤 걸립니다.

서버 코드를 고칠 때는 중계 서버를 내 PC에서 띄우고, 환경 변수 `ALKKAGI_SERVER`로 게임이 그 서버에 접속하게 해서 테스트합니다.

```powershell
conda run --name ht_312 python server/relay_server.py
```

```powershell
$env:ALKKAGI_SERVER = "ws://localhost:8765"
conda run --name ht_312 python src/main.py
```

서버는 메시지 내용을 해석하지 않고 같은 방의 상대에게 그대로 전달합니다. 게임 메시지는 아래와 같습니다. 좌표는 각자 화면의 회전과 상관없이 회전하지 않은 바둑판 기준 픽셀입니다.

| 메시지 | 보내는 쪽 | 내용 |
| --- | --- | --- |
| `start` | 방장 | 프로토콜 버전, 바둑알 개수 |
| `shot` | 친 사람 | 친 돌 번호, 맞은 위치, 초기 속도, 세기 |
| `settle` | 친 사람 | 돌이 멈춘 뒤 판 위 모든 돌의 번호, 색, 위치. 받는 쪽은 이 위치로 맞춤 |
| `restart` | 누구나 | 게임이 끝난 뒤 "다시 시작" 버튼을 누름 |
