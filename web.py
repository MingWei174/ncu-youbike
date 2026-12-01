"""
手機查詢網頁的資料：把最新預測寫成 docs/predictions.json；另外寫 copilot_data.xlsx（給 Copilot Chat 缺車預警助理上傳）

網頁本身是 docs/index.html（固定不變），打開時會讀這個 JSON。
GitHub Actions 每 10 分鐘跑 notify.py 時會順便呼叫 write_web()，再把 docs/ 一起推上 GitHub。
GitHub Pages 設定：Settings → Pages → Branch 選 main、資料夾選 /docs。

本機測試：python web.py   （用 GitHub 上的正式模型預測一次，寫出 docs/predictions.json）
"""
import glob
import json
import math
import os
from datetime import datetime

import pandas as pd

import train

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "docs", "predictions.json")
COPILOT = os.path.join(HERE, "copilot_data.xlsx")   # 給 Copilot Chat 上傳用
CAMPUS = "中央大學"      # 站名有這個關鍵字的算「校內站」
NEAR_KM = 1.5           # 校外站只列出離校內站這麼近的


def _km(lat1, lng1, lat2, lng2):
    """兩個經緯度之間的直線距離（公里），用 haversine 公式"""
    p = math.pi / 180
    h = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lng2 - lng1) * p / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))


def _coords():
    """從最新一個資料檔取得各站座標"""
    files = sorted(glob.glob(os.path.join(HERE, "data", "snapshots*.csv")))
    df = pd.read_csv(files[-1], encoding="utf-8-sig", dtype={"sno": str})
    return df.drop_duplicates("sno").set_index("sno")[["lat", "lng"]]


def write_web(out):
    """out = train.predict() 回傳的表格"""
    meta = train.read_meta() or {}
    h = meta.get("horizon", train.HORIZON)
    pred_col = f"{h}分鐘後預測可借"
    xy = _coords()
    d = out.copy()
    d["站點代號"] = d["站點代號"].astype(str)
    d = d[d["站點代號"].isin(xy.index)]
    d["lat"] = d["站點代號"].map(xy["lat"])
    d["lng"] = d["站點代號"].map(xy["lng"])
    campus = d[d["站名"].astype(str).str.contains(CAMPUS)]
    if campus.empty:
        return
    # 每站到最近校內站的距離（校內站本身是 0）
    d["km"] = [min(_km(la, ln, c.lat, c.lng) for c in campus.itertuples())
               for la, ln in zip(d["lat"], d["lng"])]
    d["campus"] = d["站名"].astype(str).str.contains(CAMPUS)
    # 留下校內站和 NEAR_KM 公里內的校外站；校內站排前面，其餘依距離排序
    d = d[d["campus"] | (d["km"] <= NEAR_KM)].sort_values(["campus", "km"], ascending=[False, True])

    # 給 Copilot Chat 缺車預警助理的精簡預測檔：只有中大三站和周邊站（原本 200 多站容易讀錯、編數字）
    cols = ["站點代號", "站名", "資料時間", "現在可借", pred_col, "缺車預警", "預測空位", "滿柱預警"]
    d[[c for c in cols if c in d.columns]].to_excel(COPILOT, index=False)

    # 網頁 docs/index.html 讀的欄位：now 現在可借、pred 預測可借、empty 預測空位、shortage／full 缺車／滿柱預警
    stations = [{
        "name": str(r["站名"]).replace("YouBike2.0_", ""),
        "campus": bool(r["campus"]),
        "km": round(float(r["km"]), 2),
        "now": int(r["現在可借"]),
        "pred": int(r[pred_col]),
        "empty": int(r["預測空位"]) if "預測空位" in r else None,
        "shortage": r["缺車預警"] == "是",
        "full": r.get("滿柱預警") == "是",
        "time": str(r["資料時間"]),
        "lat": float(r["lat"]), "lng": float(r["lng"]),
    } for _, r in d.iterrows()]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "data_time": str(out["資料時間"].max()),
            "horizon": h,
            "shortage": meta.get("shortage", train.SHORTAGE),
            "model_trained": str(meta.get("trained_at", ""))[:16].replace("T", " "),
            "stations": stations,
        }, f, ensure_ascii=False, indent=1)
    print(f"已輸出手機網頁資料 docs/predictions.json、缺車預警助理資料 copilot_data.xlsx（{len(stations)} 站）")


if __name__ == "__main__":
    write_web(train.predict(write_excel=False, recent=2, update_log=False))
