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

## 네트워크 대전

네트워크 대전은 `server/`의 중계 서버를 거쳐 두 PC를 연결합니다. 방장이 "방 만들기"를 하면 5자리 코드가 나오고, 참가자가 "방 참가"에서 그 코드를 입력하면 대전이 시작됩니다. 서로 다른 네트워크에 있어도 됩니다.

개발 중에는 중계 서버를 내 PC에서 띄우고 게임 창 두 개로 테스트합니다.

```powershell
conda run --name ht_312 python server/relay_server.py
```

게임은 기본으로 `ws://localhost:8765`에 접속합니다. 다른 서버를 쓰려면 환경 변수 `ALKKAGI_SERVER`에 주소를 지정하세요.

```powershell
$env:ALKKAGI_SERVER = "ws://192.168.0.10:8765"
conda run --name ht_312 python src/main.py
```

다른 PC와 대전하려면 두 게임이 같은 서버에 접속해야 합니다. 클라우드 배포 전에는 한 PC에서 서버를 켜고, 두 PC 모두 `ALKKAGI_SERVER`를 그 PC의 주소로 지정합니다. 서버를 켠 PC는 Windows 방화벽에서 TCP 8765 포트의 인바운드 연결을 허용해야 합니다. 같은 공유기에 있으면 내부 IP(`ipconfig`의 IPv4 주소)로 접속할 수 있고, 다른 네트워크라면 서버를 클라우드에 배포하거나 포트포워딩을 해야 합니다.

서버는 메시지 내용을 해석하지 않고 같은 방의 상대에게 그대로 전달합니다. 게임 메시지는 아래와 같습니다. 좌표는 각자 화면의 회전과 상관없이 회전하지 않은 바둑판 기준 픽셀입니다.

| 메시지 | 보내는 쪽 | 내용 |
| --- | --- | --- |
| `start` | 방장 | 프로토콜 버전, 바둑알 개수 |
| `shot` | 친 사람 | 친 돌 번호, 맞은 위치, 초기 속도, 세기 |
| `settle` | 친 사람 | 돌이 멈춘 뒤 판 위 모든 돌의 번호, 색, 위치. 받는 쪽은 이 위치로 맞춤 |
| `restart` | 누구나 | 게임이 끝난 뒤 R로 다시 시작 |
