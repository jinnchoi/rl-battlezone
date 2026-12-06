"""학습·평가 진행 상황 보기 (학습 중 다른 터미널에서 실행)

  python -m scripts.progress
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "results", "logs")
EVAL = os.path.join(ROOT, "results", "eval")


def monitor_stats(run_dir: str):
    frames, scores, last_t = 0, [], None
    for f in glob.glob(os.path.join(run_dir, "*.monitor.csv")):
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))[2:]
        for r in rows:
            scores.append(float(r[0]))
            frames += int(r[1])
        mt = os.path.getmtime(f)
        last_t = mt if last_t is None else max(last_t, mt)
    return frames // 4, scores, last_t


def main():
    now = dt.datetime.now()
    print(f"=== {now:%H:%M:%S} 학습 진행 상황 (목표 2,000,000 스텝) ===")
    print(f"{'실행':<16}{'진행률':>8}{'스텝':>12}{'게임 수':>8}{'최근 20게임 평균':>16}{'마지막 기록':>12}  상태")
    for d in sorted(glob.glob(os.path.join(LOGS, "*_s[0-9]"))):
        name = os.path.basename(d)
        steps, scores, last_t = monitor_stats(d)
        info_p = os.path.join(d, "run_info.json")
        if os.path.exists(info_p):
            info = json.load(open(info_p, encoding="utf-8"))
            steps = info.get("trained_steps", steps)
            state = "완료" + (" (마감선)" if info.get("stopped_by_deadline") else "")
        else:
            ago = (now.timestamp() - last_t) / 60 if last_t else None
            state = "진행 중" if (ago is not None and ago < 10) else (f"⚠ {ago:.0f}분째 기록 없음" if ago else "시작 대기")
        recent = scores[-20:]
        avg = f"{sum(recent)/len(recent):,.0f}" if recent else "-"
        last = dt.datetime.fromtimestamp(last_t).strftime("%H:%M:%S") if last_t else "-"
        print(f"{name:<16}{steps/2_000_000*100:>7.0f}%{steps:>12,}{len(scores):>8}{avg:>16}{last:>12}  {state}")

    print("\n=== 평가 결과 (조건별 게임 수 / clean 평균 점수) ===")
    files = sorted(glob.glob(os.path.join(EVAL, "*.csv")))
    if not files:
        print("(아직 없음)")
    for f in files:
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        conds = {r["cond"] for r in rows}
        clean = [float(r["score"]) for r in rows if r["cond"] == "clean"]
        cm = f"{sum(clean)/len(clean):,.0f}" if clean else "-"
        print(f"{os.path.basename(f)[:-4]:<16} 조건 {len(conds):>2}/17  clean 평균 {cm}")

    st = os.path.join(LOGS, "run_all", "status.txt")
    if os.path.exists(st):
        print("\n=== run_all 상태 ===")
        print(open(st, encoding="utf-8").read())


if __name__ == "__main__":
    main()
