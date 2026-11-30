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
