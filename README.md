# 🧠 Don't Trust The Floor: Neuroevolution

> **零外部依賴純 Python 神經演化演算法攻略惡搞平台跳躍遊戲**  
> Zero-dependency pure Python Neuroevolution (MLP + Genetic Algorithm) agent that learns to beat all 5 deceptive levels of *Don't Trust The Floor*.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero-10B981)](#快速開始-quick-start)
[![Levels Cleared](https://img.shields.io/badge/Levels%20Cleared-5%2F5-success)](#實測結果-benchmarks)
[![Release](https://img.shields.io/badge/Release-v0.1-blue)](#版本發布-release-v01)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

---

## 🌐 線上展示頁面（GitHub Pages）

- **專案展示與 AI 即時試玩頁**：[https://ryanhua02555.github.io/dont-trust-the-floor-neuroevolution/](https://ryanhua02555.github.io/dont-trust-the-floor-neuroevolution/)（原始檔案位於 [`docs/index.html`](docs/index.html)）
  - 內建 **🤖 AI 神經演化自動闖關** 與 **🎮 手動遊玩** 雙模式切換
  - 即時顯示神經網路輸出按鍵狀態（`◀ L`、`R ▶`、`▲ JUMP`）與系統架構／實驗數據
  - 隨附研究小論文 PDF：[`neuroevolution_paper.pdf`](neuroevolution_paper.pdf)

> **GitHub Repository**：[`ryanhua02555/dont-trust-the-floor-neuroevolution`](https://github.com/ryanhua02555/dont-trust-the-floor-neuroevolution)

---

## ✨ 專案亮點（Highlights）

1. **零外部依賴（Zero-Dependency）**：完全使用 Python 標準函式庫（`math`、`random`、`json`、`dataclasses`、`tkinter`）實作，無需安裝 PyTorch、NumPy 或 NEAT-Python。
2. **逐幀物理移植與 17 維感測器**：[game_env.py](game_env.py) 精確還原原版 [index.html](index.html) 物理參數（`vx=±4.2`、`vy=-9.6`、重力 `0.52`、6 幀 Coyote Time）及 5 關惡搞陷阱，並僅從可見地形與狀態提取 17 維正規化感測特徵（不預讀未觸發的隱藏陷阱）。
3. **純手寫神經演化引擎**：[neuroevolution.py](neuroevolution.py) 實作多層感知器（`tanh` 激活）、菁英保留、錦標賽與 **Epsilon-Lexicase 多任務選擇**、BLX 混合交配、停滯自適應高斯突變與隨機移民。
4. **雙模式訓練與全破實證**：[train.py](train.py) 支援專家分工模式（`specialist`，**13.7 秒通過 5/5 關**）與通用單腦模式（`generalist`，同時挑戰 5 關）。
5. **即時桌面視覺化 GUI**：[play_gui.py](play_gui.py) 透過 Python 內建 `tkinter` 提供「觀看最佳 AI 闖關」與「現場逐代從頭演化」雙模式。
6. **意外發現原版第 4 關邊界缺陷**：原版 [index.html](index.html#L181-L187) 第 186 行 `else { player.x = Math.max(0, ...); }` 會把向左走的角色卡在 `x = 0` 而無法抵達 `x < -18` 觸發傳送；已在 [game_env.py](game_env.py#L162-L169) 與 [docs/index.html](docs/index.html) 修正還原設計原意。

---

## 📊 實測結果（Benchmarks）

在 Python 3.11.3（`seed=42`）下的實測數據（詳見 [neuroevolution_paper.pdf](neuroevolution_paper.pdf)）：

### 專家分工模式（`--mode specialist`，每關 `[17, 10, 3]` / 213 參數，族群大小 100）
| 關卡 | 破關陷阱特色 | 收斂世代 | 通關步數 | 累計耗時 | 狀態 |
| --- | --- | ---: | ---: | ---: | :---: |
| Level 1 | 掉落地板 + 逃跑旗幟 | Gen 00 | 263 步 | 0.3 s | ✅ 通過 |
| Level 2 | 兩處觸發式隱藏彈出尖刺 | Gen 01 | 225 步 | 1.0 s | ✅ 通過 |
| Level 3 | 行進間左右鍵秘密反轉 | Gen 14 | 275 步 | 6.9 s | ✅ 通過 |
| Level 4 | 下降天花板 + 高牆阻路 + 左界傳送 | Gen 00 | 21 步 | 7.1 s | ✅ 通過 |
| Level 5 | 極窄 `26px` 安全落點陷阱平台 | Gen 26 | 140 步 | 13.7 s | ✅ 通過 |

### 通用單腦模式（`--mode generalist`，單一 `[17, 16, 3]` / 339 參數，族群大小 120，35 代）
- 於 85.7 秒內達總適應度 **6469.7**，成功以單一網路同時通過 **Level 1（189 步）、Level 2（187 步）、Level 4（21 步）**（3/5 關）。

---

## 🚀 快速開始（Quick Start）

本專案僅需 **Python 3.10+**（Windows 可使用 `py`，macOS/Linux 使用 `python3`），不需執行 `pip install`。

### 1. 開啟 Python AI 視覺化視窗（觀看已訓練好的 AI 連破 5 關）
```bash
py play_gui.py
```

### 2. 重新執行神經演化訓練
```bash
# 專家分工模式（預設，約 14 秒完成 5/5 關演化並輸出 best_brains.json）
py -u train.py --generations 60 --pop-size 100

# 通用單腦模式（單一網路同時挑戰 5 關，輸出 best_genome.json）
py -u train.py --mode generalist --generations 80 --pop-size 120
```

### 3. 在瀏覽器預覽展示頁或原版遊戲
```bash
py -m http.server 8765
```
- 專案展示頁（含 AI 自動遊玩 + 手動遊玩）：`http://localhost:8765/docs/`
- 原始純遊戲版本：`http://localhost:8765/index.html`

---

## 📁 檔案結構（Repository Layout）

| 檔案 | 說明 |
| --- | --- |
| [`docs/index.html`](docs/index.html) | GitHub Pages 專案展示頁面（含內建 AI 即時重播與手動遊玩 Canvas） |
| [`docs/neuroevolution_paper.pdf`](docs/neuroevolution_paper.pdf) | Pages 用研究小論文 PDF 副本 |
| [`game_env.py`](game_env.py) | 純 Python 遊戲物理模擬器與 17 維感測器 |
| [`neuroevolution.py`](neuroevolution.py) | 零依賴 MLP 神經演化引擎（菁英保留、錦標賽、Epsilon-Lexicase、自適應突變） |
| [`train.py`](train.py) | 訓練腳本（支援 `specialist` / `generalist` 雙模式） |
| [`play_gui.py`](play_gui.py) | Python `tkinter` 互動視覺化視窗 |
| [`best_brains.json`](best_brains.json) | 5 關專家分工模式最佳演化權重（可 5/5 通關） |
| [`best_genome.json`](best_genome.json) | 通用單腦模式最佳演化基因組（3/5 通關） |
| [`neuroevolution_paper.pdf`](neuroevolution_paper.pdf) | 5 頁完整技術研究小論文（含架構圖與實驗數據圖表） |
| [`index.html`](index.html) | 原始 HTML5 Canvas 單檔惡搞平台遊戲（保留未修改） |

---

## 🏷️ 版本發布（Release v0.1）

- **[v0.1](https://github.com/ryanhua02555/dont-trust-the-floor-neuroevolution/releases/tag/v0.1)** — 初始神經演化版本：
  - 完成純 Python 零依賴遊戲物理環境與 17 維感測器
  - 實作 MLP + 遺傳演算法（含 Epsilon-Lexicase）並達成 5/5 關全破
  - 附帶 `tkinter` 桌面視覺化視窗、GitHub Pages 互動展示頁面與 5 頁研究小論文 PDF

---

## License

MIT
