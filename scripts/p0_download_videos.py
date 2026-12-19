"""
유튜브 영상 일괄 다운로드 스크립트 (기말 프로젝트 데이터 수집용)

[사전 준비 - 한 번만]
  Windows (PowerShell):
    winget install yt-dlp.yt-dlp    # yt-dlp: 다운로드 도구
    winget install Gyan.FFmpeg      # ffmpeg: 구간 자르기·변환
    → 설치 후 터미널을 닫았다 다시 열어야 명령어가 인식됨
  macOS:
    brew install yt-dlp ffmpeg
  확인:
    yt-dlp --version
    ffmpeg -version

[주의] urls.csv를 엑셀로 만들 때는 "CSV UTF-8(쉼표로 분리)" 형식으로 저장할 것

[입력] data/urls.csv
    url,name,label_hint,start,end
    https://www.youtube.com/watch?v=XXXX,yt_kim_01,side,01:20,01:45
    https://www.youtube.com/watch?v=YYYY,yt_lee_01,hop,,
    - name       : 저장할 파일 이름(확장자 제외). 규칙: yt_<채널약칭>_<번호>
                   영문·숫자·_·- 만 사용. 비우면 유튜브 영상 ID를 이름으로 쓴다
    - label_hint : 내가 예상하는 스텝 종류(메모용, 최종 라벨 아님)
    - start, end : 필요한 구간만 받을 때 (MM:SS 또는 HH:MM:SS). 비우면 영상 전체
                   ※ 구간만 받으면 새 파일의 시간은 0초부터 다시 시작한다.
                     segments.csv의 start_sec/end_sec은 "받은 파일 기준"으로 적는다

[출력]
    data/raw_videos/<name>.mp4
    data/sources.csv : 출처 표기와 영상 단위 분할(데이터 누수 방지)에 쓰는 기록
                       실행할 때마다 새 기록을 뒤에 덧붙인다(기존 기록은 지우지 않음)

[실행] 어느 폴더에서 실행해도 같은 위치에 저장된다
    python scripts/p0_download_videos.py
"""

import csv                     # CSV 파일 읽기·쓰기
import json                    # yt-dlp가 돌려주는 영상 정보(JSON) 해석
import re                      # 파일 이름 규칙 검사(정규식)
import subprocess              # 터미널 명령(yt-dlp)을 파이썬에서 실행
from pathlib import Path       # 경로를 다루기 쉽게 해 주는 도구

# [수정] 실행 위치와 상관없이 프로젝트 루트를 기준으로 경로를 잡는다 (p2·p3와 같은 방식)
ROOT = Path(__file__).resolve().parent.parent      # scripts/의 상위 폴더 = 프로젝트 루트
DATA_DIR = ROOT / "data"                           # 데이터 폴더
URL_CSV = DATA_DIR / "urls.csv"                    # 입력: 받을 영상 목록
OUT_DIR = DATA_DIR / "raw_videos"                  # 출력: MP4 저장 폴더 (.gitignore 대상)
SOURCE_CSV = DATA_DIR / "sources.csv"              # 출력: 출처 기록

# [수정] sources.csv 열 순서를 고정한다 (덧붙여 쓸 때 기존 파일과 열이 어긋나지 않도록)
FIELDS = ["file", "video_id", "label_hint", "start", "end", "title", "channel",
          "upload_date", "duration_sec", "fps", "url", "status"]

# [수정] 파일 이름에 허용할 문자: 영문·숫자·밑줄·하이픈 (한글·공백은 OpenCV/윈도우 경로 문제 예방)
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")

# 화질 선택 규칙: 1080p 이하의 H.264(avc1) mp4 영상 트랙을 우선 고르고, 없으면 1080p 이하 아무 형식
# - 소리는 필요 없으므로 영상 트랙만 받는다 (용량·시간 절약)
# - H.264를 우선하는 이유: OpenCV/MediaPipe가 문제없이 읽는 코덱이기 때문
FORMAT = "bv*[ext=mp4][vcodec^=avc1][height<=1080]/bv*[height<=1080]/b[height<=1080]"


def get_info(url):
    """다운로드 전에 영상 정보(ID, 제목, 채널 등)만 가져온다."""
    result = subprocess.run(
        ["yt-dlp", "-J", "--no-playlist", url],   # -J: 정보만 JSON으로 출력, 다운로드는 안 함
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)              # 문자열 JSON → 파이썬 딕셔너리


def download(url, name, start, end):
    """영상을 받아 data/raw_videos/<name>.mp4 로 저장하고, 저장된 파일 이름을 돌려준다."""
    if start and end:                                      # 구간이 지정된 경우
        section = ["--download-sections", f"*{start}-{end}",   # 이 구간만 받기
                   "--force-keyframes-at-cuts"]                # 자른 지점이 정확하도록 재인코딩
    else:                                                  # 전체 영상
        section = []

    cmd = [
        "yt-dlp",
        "--no-playlist",                       # 재생목록 링크여도 해당 영상 하나만
        "-f", FORMAT,                          # 위에서 정한 화질 규칙
        "--remux-video", "mp4",                # 최종 컨테이너를 mp4로 통일
        "-o", str(OUT_DIR / f"{name}.%(ext)s"),  # [수정] 저장 경로: 파일 이름 = urls.csv의 name
        *section,
        url,
    ]
    subprocess.run(cmd, check=True)            # 실패하면 예외 발생 → 아래에서 기록
    return f"{name}.mp4"


def load_existing_files():
    """[추가] sources.csv에 이미 기록된 파일 이름들을 집합으로 돌려준다 (중복 기록 방지용)."""
    if not SOURCE_CSV.exists():                # 첫 실행이면 기록이 없다
        return set()
    with SOURCE_CSV.open(encoding="utf-8-sig") as f:
        return {row["file"] for row in csv.DictReader(f) if row.get("status") == "ok"}  # 성공한 것만


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)  # 저장 폴더가 없으면 만든다

    with URL_CSV.open(encoding="utf-8-sig") as f:   # utf-8-sig: 엑셀이 붙이는 BOM 문자까지 처리
        rows = [r for r in csv.DictReader(f) if (r.get("url") or "").strip()]  # [수정] 빈 줄은 건너뜀

    if not rows:                               # [추가] 목록이 비면 여기서 끝낸다 (이전엔 records[0]에서 에러)
        print(f"{URL_CSV} 에 받을 영상이 없습니다.")
        return

    # [추가] 시작 전에 name을 한꺼번에 검사한다 (중간에 멈추면 일부만 받아져 헷갈리므로)
    names = [(r.get("name") or "").strip() for r in rows]
    for n in names:
        if n and not NAME_PATTERN.match(n):    # 허용되지 않은 문자가 있으면 중단
            raise ValueError(f"name에 쓸 수 없는 문자가 있습니다: '{n}' (영문·숫자·_·- 만)")
    dup = {n for n in names if n and names.count(n) > 1}   # urls.csv 안에서 같은 이름이 두 번 이상
    if dup:
        raise ValueError(f"urls.csv 안에 중복된 name이 있습니다: {sorted(dup)}")

    done = load_existing_files()               # [추가] 이전 실행에서 이미 받은 파일 목록

    records = []                               # 이번 실행에서 sources.csv에 덧붙일 기록
    for row, name in zip(rows, names):
        url = row["url"].strip()
        start = (row.get("start") or "").strip()
        end = (row.get("end") or "").strip()

        # [추가] 이미 받은 파일이면 다시 받지도, 다시 기록하지도 않는다
        if name and f"{name}.mp4" in done and (OUT_DIR / f"{name}.mp4").exists():
            print(f"[skip] {name}.mp4 (이미 있음)")
            continue

        try:
            info = get_info(url)
            video_id = info["id"]              # 유튜브 고유 ID (예: dQw4w9WgXcQ) - 출처 추적용
            filename = download(url, name or video_id, start, end)  # [수정] name이 비면 ID 사용
            status = "ok"
        except subprocess.CalledProcessError as e:     # yt-dlp가 실패 코드를 돌려준 경우
            video_id, filename, info = "", "", {}
            status = f"failed: {e.returncode}"  # 실패해도 멈추지 않고 다음 영상으로
        except FileNotFoundError:              # [추가] yt-dlp 자체를 못 찾은 경우 → 계속해도 의미 없음
            raise SystemExit("yt-dlp를 찾을 수 없습니다. 설치 후 터미널을 다시 열어 주세요.")

        records.append({
            "file": filename,
            "video_id": video_id,               # ★ 분할 기준: 같은 ID는 학습/검증 한쪽에만
            "label_hint": row.get("label_hint", ""),
            "start": start,                     # 원본 영상에서 잘라 받은 시작 위치 (원본 기준 시간 계산용)
            "end": end,
            "title": info.get("title", ""),
            "channel": info.get("uploader", ""),
            "upload_date": info.get("upload_date", ""),
            "duration_sec": info.get("duration", ""),
            "fps": info.get("fps", ""),         # 참고값. 실제 파일 fps는 받은 뒤 따로 확인
            "url": url,                         # 보고서 출처 표기용
            "status": status,
        })
        print(f"[{status}] {filename or url}")

    if not records:                            # [추가] 전부 건너뛰었으면 기록할 것이 없다
        print("\n새로 받은 영상이 없습니다.")
        return

    # [수정] "w"(덮어쓰기) → "a"(덧붙이기). 파일이 처음 만들어질 때만 헤더를 쓴다
    is_new = not SOURCE_CSV.exists()
    with SOURCE_CSV.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()               # 첫 실행에만 열 이름 줄을 쓴다
        writer.writerows(records)
    print(f"\n완료: {sum(r['status'] == 'ok' for r in records)}/{len(records)}개 성공 → {SOURCE_CSV}")


if __name__ == "__main__":
    main()
