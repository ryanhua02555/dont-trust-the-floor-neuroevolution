"""Exact Python port of Don't Trust The Floor physics, traps, and 5 levels."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


CANVAS_WIDTH = 720
CANVAS_HEIGHT = 380


@dataclass
class Platform:
    x: float
    y: float
    w: float
    h: float
    trap_drop: bool = False
    dropped: bool = False


@dataclass
class Spike:
    x: float
    y: float
    w: float
    h: float
    hidden: bool = False
    trigger_x: float = 0.0


@dataclass
class Goal:
    x: float
    y: float
    w: float
    h: float
    run_away: bool = False
    fake_win_trigger: bool = False


@dataclass
class Player:
    x: float = 46.0
    y: float = 260.0
    vx: float = 0.0
    vy: float = 0.0
    w: float = 24.0
    h: float = 24.0
    on_ground: bool = False
    coyote: int = 0


def rect_hit(ax: float, ay: float, aw: float, ah: float,
             bx: float, by: float, bw: float, bh: float) -> bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


class TrollPlatformerEnv:
    """Deterministic simulation matching index.html frame-for-frame."""

    NUM_LEVELS = 5

    def __init__(self, start_level: int = 0) -> None:
        self.level: int = start_level
        self.deaths: int = 0
        self.steps: int = 0
        self.ceiling_y: float = -40.0
        self.inverted: bool = False
        self.flag_moved: bool = False
        self.player: Player = Player()
        self.platforms: List[Platform] = []
        self.spikes: List[Spike] = []
        self.goal: Goal = Goal(0, 0, 26, 36)
        self.last_event: str = ""
        self.load_level(start_level)

    def load_level(self, idx: int) -> None:
        self.level = idx
        self.steps = 0
        self.inverted = False
        self.flag_moved = False
        self.ceiling_y = -40.0
        self.player = Player()
        self.spikes = []
        self.last_event = f"Level {idx + 1}"

        if idx == 0:
            self.platforms = [
                Platform(0, 310, 240, 70),
                Platform(240, 310, 120, 70, trap_drop=True),
                Platform(360, 310, 360, 70),
            ]
            self.goal = Goal(520, 274, 26, 36, run_away=True)
        elif idx == 1:
            self.platforms = [
                Platform(0, 310, 190, 70),
                Platform(250, 280, 140, 24),
                Platform(460, 310, 260, 70),
            ]
            self.spikes = [
                Spike(300, 280, 38, 16, hidden=True, trigger_x=255),
                Spike(540, 310, 42, 16, hidden=True, trigger_x=500),
            ]
            self.goal = Goal(650, 274, 26, 36)
        elif idx == 2:
            self.platforms = [
                Platform(0, 310, 210, 70),
                Platform(260, 285, 170, 24),
                Platform(490, 310, 230, 70),
            ]
            self.spikes = [Spike(330, 269, 28, 16, hidden=False)]
            self.goal = Goal(650, 274, 26, 36)
        elif idx == 3:
            self.ceiling_y = 0.0
            self.platforms = [
                Platform(0, 310, 720, 70),
                Platform(580, 180, 26, 130),
            ]
            self.goal = Goal(645, 274, 26, 36)
        else:
            self.platforms = [
                Platform(0, 310, 220, 70),
                Platform(290, 290, 120, 24, trap_drop=True),
                Platform(480, 310, 240, 70),
            ]
            self.goal = Goal(640, 274, 26, 36, fake_win_trigger=True)

    def step(self, left: bool, right: bool, jump: bool) -> Tuple[bool, bool]:
        """Advance one frame. Returns (died, level_cleared)."""
        self.steps += 1
        p = self.player

        if self.level == 2 and p.x > 215 and not self.inverted:
            self.inverted = True
            self.last_event = "Controls swapped!"

        go_l = right if self.inverted else left
        go_r = left if self.inverted else right
        if go_l and not go_r:
            p.vx = -4.2
        elif go_r and not go_l:
            p.vx = 4.2
        elif go_l and go_r:
            # Matches JS `if (goL) ... else if (goR) ...`
            p.vx = -4.2
        else:
            p.vx *= 0.72

        if p.on_ground:
            p.coyote = 6
        elif p.coyote > 0:
            p.coyote -= 1

        if jump and p.coyote > 0:
            p.vy = -9.6
            p.on_ground = False
            p.coyote = 0

        p.vy = min(12.0, p.vy + 0.52)
        p.x += p.vx

        if self.level == 3:
            if p.x < -18:
                p.x = float(CANVAS_WIDTH - 30)
                self.last_event = "Wrapped left -> right!"
            else:
                p.x = min(float(CANVAS_WIDTH - p.w), p.x)
        else:
            p.x = max(0.0, min(float(CANVAS_WIDTH - p.w), p.x))

        for plat in self.platforms:
            if plat.dropped:
                continue
            if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vx > 0:
                    p.x = plat.x - p.w
                elif p.vx < 0:
                    p.x = plat.x + plat.w

        p.y += p.vy
        p.on_ground = False
        for plat in self.platforms:
            if (
                plat.trap_drop
                and not plat.dropped
                and p.x + p.w > plat.x + 26
                and p.x < plat.x + plat.w
            ):
                plat.dropped = True
                self.last_event = "Trap floor dropped!"
            if plat.dropped:
                continue
            if rect_hit(p.x, p.y, p.w, p.h, plat.x, plat.y, plat.w, plat.h):
                if p.vy > 0:
                    p.y = plat.y - p.h
                    p.vy = 0.0
                    p.on_ground = True
                elif p.vy < 0:
                    p.y = plat.y + plat.h
                    p.vy = 0.0

        if self.goal.run_away and not self.flag_moved and p.x > 470:
            self.flag_moved = True
            self.goal.x = 668.0
            self.last_event = "Flag ran away!"

        if self.level == 3:
            self.ceiling_y += 0.36
            if p.y < self.ceiling_y + 24:
                self.deaths += 1
                self.last_event = "Crushed by ceiling!"
                return True, False

        for s in self.spikes:
            if s.hidden and p.x + p.w > s.trigger_x:
                s.hidden = False
                s.y -= 16
                self.last_event = "Spike popped up!"
            if not s.hidden and rect_hit(p.x, p.y, p.w, p.h, s.x, s.y, s.w, s.h):
                self.deaths += 1
                self.last_event = "Hit spike!"
                return True, False

        if p.y > CANVAS_HEIGHT + 20:
            self.deaths += 1
            self.last_event = "Fell into void!"
            return True, False

        if rect_hit(p.x, p.y, p.w, p.h, self.goal.x, self.goal.y, self.goal.w, self.goal.h):
            self.last_event = f"Cleared Level {self.level + 1}!"
            return False, True

        return False, False

    def _has_ground_at(self, px: float, py_min: float, py_max: float) -> float:
        """Return normalized height indicator (1.0 if solid platform intersects column)."""
        for plat in self.platforms:
            if plat.dropped:
                continue
            if plat.x <= px <= plat.x + plat.w and plat.y <= py_max and plat.y + plat.h >= py_min:
                return 1.0
        return 0.0

    def _wall_ahead(self, start_x: float, end_x: float, py: float, ph: float) -> float:
        """Detect solid obstacle blocking horizontal movement."""
        lo_x, hi_x = min(start_x, end_x), max(start_x, end_x)
        for plat in self.platforms:
            if plat.dropped:
                continue
            if plat.x < hi_x and plat.x + plat.w > lo_x:
                if plat.y < py + ph - 2 and plat.y + plat.h > py:
                    return 1.0
        return 0.0

    def _spike_ahead(self, start_x: float, end_x: float, py: float, ph: float) -> float:
        lo_x, hi_x = min(start_x, end_x), max(start_x, end_x)
        for s in self.spikes:
            if s.hidden:
                continue
            if s.x < hi_x and s.x + s.w > lo_x and s.y < py + ph + 28 and s.y + s.h > py - 40:
                return 1.0
        return 0.0

    def get_observation(self) -> List[float]:
        """Extract normalized sensory inputs for the neural network (17 features)."""
        p = self.player
        cx = p.x + p.w * 0.5
        cy = p.y + p.h * 0.5
        gx = self.goal.x + self.goal.w * 0.5
        gy = self.goal.y + self.goal.h * 0.5

        ground_here = self._has_ground_at(cx, p.y + p.h - 2, p.y + p.h + 45)
        ground_r1 = self._has_ground_at(cx + 28, p.y + p.h - 35, p.y + p.h + 55)
        ground_r2 = self._has_ground_at(cx + 64, p.y + p.h - 35, p.y + p.h + 55)
        ground_r3 = self._has_ground_at(cx + 104, p.y + p.h - 35, p.y + p.h + 55)
        ground_l1 = self._has_ground_at(cx - 28, p.y + p.h - 35, p.y + p.h + 55)

        wall_r = self._wall_ahead(p.x + p.w, p.x + p.w + 48, p.y, p.h)
        wall_l = self._wall_ahead(p.x - 48, p.x, p.y, p.h)

        spike_r1 = self._spike_ahead(p.x + p.w, p.x + p.w + 42, p.y, p.h)
        spike_r2 = self._spike_ahead(p.x + p.w + 42, p.x + p.w + 90, p.y, p.h)

        has_ceiling = 1.0 if self.level == 3 else 0.0
        ceiling_dist = (p.y - (self.ceiling_y + 24)) / 300.0 if self.level == 3 else 1.0

        return [
            p.x / CANVAS_WIDTH,
            p.y / CANVAS_HEIGHT,
            p.vx / 5.0,
            p.vy / 12.0,
            1.0 if p.on_ground else 0.0,
            1.0 if self.inverted else 0.0,
            has_ceiling,
            max(0.0, min(1.0, ceiling_dist)),
            (gx - cx) / CANVAS_WIDTH,
            (gy - cy) / CANVAS_HEIGHT,
            ground_here,
            ground_r1,
            ground_r2,
            ground_r3,
            ground_l1,
            wall_r - wall_l,
            max(spike_r1, 0.7 * spike_r2),
        ]
