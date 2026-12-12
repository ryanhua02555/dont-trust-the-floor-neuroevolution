"""Interactive tkinter GUI to watch the Neuroevolution AI train and play all 5 levels."""

import os
import tkinter as tk
from typing import Dict, List, Optional, Tuple

from game_env import CANVAS_HEIGHT, CANVAS_WIDTH, TrollPlatformerEnv
from neuroevolution import (
    Genome,
    NeuralNetwork,
    NeuroevolutionPopulation,
    load_genome,
    load_multi_brains,
    save_multi_brains,
)
from train import eval_level


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BRAINS_PATH = os.path.join(BASE_DIR, "best_brains.json")
DEFAULT_GENOME_PATH = os.path.join(BASE_DIR, "best_genome.json")


class NeuroevolutionGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Don't Trust The Floor — Python Neuroevolution AI")
        self.root.configure(bg="#111827")
        self.root.resizable(False, False)

        self.env = TrollPlatformerEnv(start_level=0)
        self.brains: List[Genome] = []
        self.nets: List[NeuralNetwork] = []
        self.net: Optional[NeuralNetwork] = None
        self.genome: Optional[Genome] = None
        self.pop: Optional[NeuroevolutionPopulation] = None
        self.train_level: int = 0
        self.trained_brains: List[Genome] = []

        self.mode = "idle"  # "play_best" | "live_train" | "idle"
        self.speed_mult = 1
        self.total_deaths = 0
        self.gen_step_limit = 340
        self.paused = False
        self.last_obs: List[float] = [0.0] * 17
        self.last_actions = (False, False, False)
        self.banner_ticks = 0
        self.banner_text = ""

        self._build_ui()
        self._load_best_if_exists()
        self._tick()

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, bg="#111827", pady=8, padx=14)
        top.pack(fill=tk.X)

        tk.Label(
            top,
            text="🧠 Don't Trust The Floor · Python Neuroevolution AI",
            bg="#111827",
            fg="#f9fafb",
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)

        self.stats_lbl = tk.Label(
            top,
            text="Level 1/5 | Deaths: 0",
            bg="#111827",
            fg="#f87171",
            font=("Segoe UI", 10, "bold"),
        )
        self.stats_lbl.pack(side=tk.RIGHT)

        self.quip_lbl = tk.Label(
            self.root,
            text="載入中...",
            bg="#1f2937",
            fg="#fde047",
            font=("Segoe UI", 10, "bold"),
            pady=8,
            padx=12,
            width=84,
            relief=tk.SOLID,
            bd=1,
        )
        self.quip_lbl.pack(padx=14, pady=(0, 8))

        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg="#fef3c7",
            highlightthickness=3,
            highlightbackground="#374151",
        )
        self.canvas.pack(padx=14)

        nn_frame = tk.Frame(self.root, bg="#1f2937", pady=6, padx=12)
        nn_frame.pack(fill=tk.X, padx=14, pady=(8, 4))

        self.nn_info_lbl = tk.Label(
            nn_frame,
            text="Gen: - | Fitness: - | Status: -",
            bg="#1f2937",
            fg="#93c5fd",
            font=("Consolas", 10, "bold"),
        )
        self.nn_info_lbl.pack(side=tk.LEFT)

        self.action_lbl = tk.Label(
            nn_frame,
            text="[ ◀ L ○ ]  [ R ▶ ○ ]  [ ▲ JUMP ○ ]",
            bg="#1f2937",
            fg="#e5e7eb",
            font=("Consolas", 10, "bold"),
        )
        self.action_lbl.pack(side=tk.RIGHT)

        ctrl = tk.Frame(self.root, bg="#111827", pady=10, padx=14)
        ctrl.pack(fill=tk.X)

        btn_style = dict(
            bg="#1f2937",
            fg="#ffffff",
            activebackground="#374151",
            activeforeground="#ffffff",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=6,
            relief=tk.FLAT,
            cursor="hand2",
        )

        tk.Button(
            ctrl,
            text="▶ 觀看最佳 AI 闖關",
            command=self.start_play_best,
            bg="#10b981",
            **{k: v for k, v in btn_style.items() if k != "bg"},
        ).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(
            ctrl,
            text="🧬 現場從頭演化",
            command=self.start_live_train,
            bg="#3b82f6",
            **{k: v for k, v in btn_style.items() if k != "bg"},
        ).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(ctrl, text="↻ 重跑本關", command=self.restart_level, **btn_style).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(ctrl, text="⏭ 下一關", command=self.next_level, **btn_style).pack(side=tk.LEFT, padx=(0, 6))

        self.pause_btn = tk.Button(ctrl, text="⏸ 暫停", command=self.toggle_pause, **btn_style)
        self.pause_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.speed_btn = tk.Button(ctrl, text="⚡ 速度: 1x", command=self.cycle_speed, **btn_style)
        self.speed_btn.pack(side=tk.RIGHT)

    def _load_saved_models(self) -> bool:
        if os.path.exists(DEFAULT_BRAINS_PATH):
            self.brains = load_multi_brains(DEFAULT_BRAINS_PATH)
            self.nets = [g.to_network() for g in self.brains]
            return len(self.brains) == TrollPlatformerEnv.NUM_LEVELS
        if os.path.exists(DEFAULT_GENOME_PATH):
            g = load_genome(DEFAULT_GENOME_PATH)
            self.brains = [g for _ in range(TrollPlatformerEnv.NUM_LEVELS)]
            self.nets = [g.to_network() for _ in range(TrollPlatformerEnv.NUM_LEVELS)]
            return True
        return False

    def _select_active_level_brain(self, level_idx: int) -> None:
        if self.nets and 0 <= level_idx < len(self.nets):
            self.genome = self.brains[level_idx]
            self.net = self.nets[level_idx]

    def _load_best_if_exists(self) -> None:
        if self._load_saved_models():
            self.mode = "play_best"
            self.env.load_level(0)
            self._select_active_level_brain(0)
            cleared_cnt = sum(b.levels_cleared for b in self.brains)
            self.quip_lbl.config(
                text=f"已載入神經演化模型（{cleared_cnt}/5 關可通關），AI 自動遊玩中！"
            )
        else:
            self.start_live_train()

    def start_play_best(self) -> None:
        if not self._load_saved_models():
            if len(self.trained_brains) == TrollPlatformerEnv.NUM_LEVELS:
                self.brains = list(self.trained_brains)
                self.nets = [g.to_network() for g in self.brains]
            else:
                self.start_live_train()
                return

        self.mode = "play_best"
        self.paused = False
        self.banner_ticks = 0
        self.pause_btn.config(text="⏸ 暫停")
        self.total_deaths = 0
        self.env.load_level(0)
        self._select_active_level_brain(0)
        self.quip_lbl.config(text="▶ 最佳神經演化 AI 挑戰 Level 1-5 開始！")

    def _init_level_pop(self, level_idx: int) -> None:
        self.train_level = level_idx
        self.pop = NeuroevolutionPopulation(
            layer_sizes=[17, 10, 3],
            pop_size=90,
            elite_count=6,
            mutation_rate=0.20,
            mutation_sigma=0.30,
            crossover_rate=0.35,
            tournament_size=4,
        )

    def start_live_train(self) -> None:
        self.mode = "live_train"
        self.paused = False
        self.banner_ticks = 0
        self.pause_btn.config(text="⏸ 暫停")
        self.total_deaths = 0
        self.trained_brains = []
        self._init_level_pop(0)
        self._run_one_generation()

    def _run_one_generation(self) -> None:
        if self.pop is None:
            return

        lvl = self.train_level

        def eval_single(net: NeuralNetwork) -> Tuple[float, int, Dict[str, float]]:
            score, cleared, steps = eval_level(net, lvl)
            return score, (1 if cleared else 0), {"steps": float(steps)}

        gen_best = self.pop.evaluate(eval_single)
        best = self.pop.best_ever or gen_best
        self.genome = best
        self.net = best.to_network()

        self.env.load_level(lvl)
        if best.levels_cleared == 1:
            self.quip_lbl.config(
                text=f"🎉 第 {lvl + 1} 關演化成功（第 {self.pop.generation} 代）！展示通關過程..."
            )
        else:
            self.quip_lbl.config(
                text=f"🧬 正在演化 Level {lvl + 1}/5 ｜ 第 {self.pop.generation} 代最佳分數：{best.fitness:.1f}"
            )
        self.pop.step_generation()

    def restart_level(self) -> None:
        self.banner_ticks = 0
        self.env.load_level(self.env.level)
        if self.mode == "play_best":
            self._select_active_level_brain(self.env.level)

    def next_level(self) -> None:
        self.banner_ticks = 0
        nxt = (self.env.level + 1) % TrollPlatformerEnv.NUM_LEVELS
        self.env.load_level(nxt)
        if self.mode == "play_best":
            self._select_active_level_brain(nxt)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_btn.config(text="▶ 繼續" if self.paused else "⏸ 暫停")

    def cycle_speed(self) -> None:
        order = [1, 2, 4]
        idx = (order.index(self.speed_mult) + 1) % len(order)
        self.speed_mult = order[idx]
        self.speed_btn.config(text=f"⚡ 速度: {self.speed_mult}x")

    def _step_ai(self) -> None:
        if self.net is None:
            return

        if self.banner_ticks > 0:
            self.banner_ticks -= 1
            if self.banner_ticks == 0 and self.mode == "play_best":
                self.env.load_level(0)
                self._select_active_level_brain(0)
                self.total_deaths = 0
            return

        obs = self.env.get_observation()
        left, right, jump, _ = self.net.decide(obs)
        self.last_obs = obs
        self.last_actions = (left, right, jump)

        died, cleared = self.env.step(left, right, jump)
        if died:
            self.total_deaths += 1
            if self.mode == "live_train":
                self._run_one_generation()
            else:
                self.env.load_level(self.env.level)
        elif cleared:
            if self.mode == "live_train":
                if self.genome is not None:
                    self.trained_brains.append(self.genome.clone())
                if self.train_level + 1 < TrollPlatformerEnv.NUM_LEVELS:
                    self._init_level_pop(self.train_level + 1)
                    self._run_one_generation()
                else:
                    save_multi_brains(self.trained_brains, DEFAULT_BRAINS_PATH)
                    self.brains = list(self.trained_brains)
                    self.nets = [g.to_network() for g in self.brains]
                    self.mode = "play_best"
                    self.banner_ticks = 90
                    self.banner_text = "🏆 現場演化完成！全部 5 關通關！"
                    self.quip_lbl.config(text=f"{self.banner_text} 已儲存至 best_brains.json")
            else:
                if self.env.level + 1 < TrollPlatformerEnv.NUM_LEVELS:
                    nxt = self.env.level + 1
                    self.env.load_level(nxt)
                    self._select_active_level_brain(nxt)
                    self.quip_lbl.config(text=f"✅ 通關！進入 Level {nxt + 1}/5")
                else:
                    self.banner_ticks = 90
                    self.banner_text = f"🏆 AI 通過全部 5 關！總死亡次數：{self.total_deaths}"
                    self.quip_lbl.config(text=self.banner_text)
        elif self.mode == "live_train" and self.env.steps >= self.gen_step_limit:
            self._run_one_generation()

    def _draw_scene(self) -> None:
        c = self.canvas
        c.delete("all")

        for p in self.env.platforms:
            if p.dropped:
                continue
            c.create_rectangle(p.x, p.y, p.x + p.w, p.y + p.h, fill="#92400e", outline="")
            c.create_rectangle(p.x, p.y, p.x + p.w, p.y + 6, fill="#b45309", outline="")

        if self.env.level == 3:
            c.create_rectangle(0, 0, CANVAS_WIDTH, self.env.ceiling_y + 24, fill="#dc2626", outline="")

        for s in self.env.spikes:
            if s.hidden:
                continue
            cnt = max(1, int(s.w // 14))
            sw = s.w / cnt
            for i in range(cnt):
                c.create_polygon(
                    s.x + i * sw, s.y + s.h,
                    s.x + i * sw + sw / 2, s.y,
                    s.x + (i + 1) * sw, s.y + s.h,
                    fill="#dc2626",
                    outline="",
                )

        g = self.env.goal
        c.create_rectangle(g.x + 2, g.y, g.x + 6, g.y + g.h, fill="#111827", outline="")
        c.create_polygon(
            g.x + 6, g.y,
            g.x + 28, g.y + 10,
            g.x + 6, g.y + 20,
            fill="#10b981",
            outline="",
        )

        pl = self.env.player
        c.create_rectangle(pl.x, pl.y, pl.x + pl.w, pl.y + pl.h, fill="#111827", outline="")
        c.create_rectangle(pl.x + 5, pl.y + 6, pl.x + 9, pl.y + 11, fill="#ffffff", outline="")
        c.create_rectangle(pl.x + 15, pl.y + 6, pl.x + 19, pl.y + 11, fill="#ffffff", outline="")

        mode_str = "LIVE EVOLUTION" if self.mode == "live_train" else "BEST AI"
        c.create_text(
            12,
            14,
            anchor="nw",
            text=f"[{mode_str}] {self.env.last_event}",
            fill="#111827",
            font=("Consolas", 10, "bold"),
        )

        if self.banner_ticks > 0:
            c.create_rectangle(90, 145, 630, 235, fill="#10b981", outline="#065f46", width=3)
            c.create_text(
                360,
                190,
                text=self.banner_text,
                fill="#ffffff",
                font=("Segoe UI", 14, "bold"),
            )

        self.stats_lbl.config(text=f"Level {self.env.level + 1}/5 | Steps: {self.env.steps} | Deaths: {self.total_deaths}")
        gen_txt = str(max(0, self.pop.generation - 1)) if (self.pop is not None and self.mode == "live_train") else "Trained"
        fit_txt = f"{self.genome.fitness:.1f}" if self.genome is not None else "-"
        clr_txt = "CLEARED" if (self.genome is not None and self.genome.levels_cleared >= 1) else "EVOLVING"
        self.nn_info_lbl.config(text=f"Gen: {gen_txt} | Fitness: {fit_txt} | State: {clr_txt}")

        l, r, j = self.last_actions
        l_tag = "◀ L ●" if l else "◀ L ○"
        r_tag = "R ▶ ●" if r else "R ▶ ○"
        j_tag = "▲ JUMP ●" if j else "▲ JUMP ○"
        inv_tag = " | SWAPPED!" if self.env.inverted else ""
        self.action_lbl.config(text=f"[{l_tag}]  [{r_tag}]  [{j_tag}]{inv_tag}")

    def _tick(self) -> None:
        if not self.paused and self.mode != "idle":
            for _ in range(self.speed_mult):
                self._step_ai()
        self._draw_scene()
        self.root.after(16, self._tick)


def main() -> None:
    root = tk.Tk()
    NeuroevolutionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
