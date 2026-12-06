"""
On-screen visual confirmation toast for Mando ECS voice commands on Comma Four (mici).

Receives non-blocking JSON datagrams on `/tmp/mando_ecs_ui.sock` from `ecs_voiced`
("listening") and `mando_ecsd` ("confirmed" / "queued" / "error") and renders a
compact high-contrast banner near the top of the onroad camera view whenever no
higher-priority driving alert is displayed.
"""
from __future__ import annotations

import math
import time
import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.sunnypilot.mando_ecs.can_bridge import ECS_UI_SOCK_PATH, EcsJsonReceiver
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget


_STATE_STYLES: dict[str, tuple[rl.Color, rl.Color, rl.Color]] = {
  # state -> (background, border/accent, subtitle)
  "listening": (rl.Color(10, 24, 42, 232), rl.Color(0, 212, 255, 255), rl.Color(175, 235, 255, 235)),
  "confirmed": (rl.Color(10, 32, 20, 235), rl.Color(34, 229, 132, 255), rl.Color(180, 245, 210, 235)),
  "queued": (rl.Color(42, 28, 6, 235), rl.Color(255, 180, 32, 255), rl.Color(255, 225, 160, 235)),
  "error": (rl.Color(48, 12, 16, 238), rl.Color(255, 72, 82, 255), rl.Color(255, 190, 195, 235)),
}


class EcsToastOverlay(Widget):
  def __init__(self):
    super().__init__()
    self._rx = EcsJsonReceiver(ECS_UI_SOCK_PATH)
    self._title = ""
    self._subtitle = ""
    self._state = "confirmed"
    self._expires_at = 0.0
    self._allow_draw = True
    self._alpha = FirstOrderFilter(0.0, 0.08, 1 / gui_app.target_fps)

    self._font_bold: rl.Font = gui_app.font(FontWeight.BOLD)
    self._font_medium: rl.Font = gui_app.font(FontWeight.MEDIUM)

  def __del__(self):
    if getattr(self, "_rx", None) is not None:
      self._rx.close()

  def set_allow_draw(self, allow: bool) -> None:
    self._allow_draw = allow

  def _poll_events(self, now_s: float) -> None:
    if self._rx is None:
      return
    for msg in self._rx.drain():
      title = str(msg.get("title") or "").strip()
      if not title:
        continue
      self._title = title
      self._subtitle = str(msg.get("subtitle") or "").strip()
      state = str(msg.get("state") or "confirmed")
      self._state = state if state in _STATE_STYLES else "confirmed"
      try:
        dur = max(0.5, min(10.0, float(msg.get("duration_s", 3.5))))
      except (TypeError, ValueError):
        dur = 3.5
      self._expires_at = now_s + dur

  def _render(self, rect: rl.Rectangle) -> None:
    now_s = time.monotonic()
    self._poll_events(now_s)

    visible = self._allow_draw and bool(self._title) and now_s < self._expires_at
    alpha = self._alpha.update(1.0 if visible else 0.0)
    if alpha < 0.02 or not self._title:
      return

    bg_base, accent_base, sub_base = _STATE_STYLES.get(self._state, _STATE_STYLES["confirmed"])
    bg = rl.Color(bg_base.r, bg_base.g, bg_base.b, int(bg_base.a * alpha))
    accent = rl.Color(accent_base.r, accent_base.g, accent_base.b, int(accent_base.a * alpha))
    title_col = rl.Color(255, 255, 255, int(250 * alpha))
    sub_col = rl.Color(sub_base.r, sub_base.g, sub_base.b, int(sub_base.a * alpha))

    margin_x = 16
    box_w = max(180.0, rect.width - margin_x * 2)
    box_h = 78.0 if self._subtitle else 52.0
    box_x = rect.x + (rect.width - box_w) / 2.0
    box_y = rect.y + 12.0 + (1.0 - alpha) * -14.0
    box = rl.Rectangle(box_x, box_y, box_w, box_h)

    rl.draw_rectangle_rounded(box, 0.28, 12, bg)
    rl.draw_rectangle_rounded_lines_ex(box, 0.28, 12, 3.0, accent)

    # Status dot on left (pulses while listening)
    dot_alpha = alpha
    if self._state == "listening":
      dot_alpha *= 0.45 + 0.55 * (0.5 + 0.5 * math.sin(now_s * 8.0))
    dot_col = rl.Color(accent_base.r, accent_base.g, accent_base.b, int(255 * dot_alpha))
    dot_x = int(box_x + 22)
    dot_y = int(box_y + box_h / 2.0)
    rl.draw_circle(dot_x, dot_y, 7.0, dot_col)

    text_x = box_x + 40.0
    avail_w = box_w - 54.0

    # Fit title font size cleanly inside box width
    title_size = 30
    while title_size > 20 and measure_text_cached(self._font_bold, self._title, title_size).x > avail_w:
      title_size -= 2

    if self._subtitle:
      rl.draw_text_ex(self._font_bold, self._title, rl.Vector2(text_x, box_y + 10.0), title_size, 0, title_col)
      sub_size = 22
      while sub_size > 15 and measure_text_cached(self._font_medium, self._subtitle, sub_size).x > avail_w:
        sub_size -= 1
      rl.draw_text_ex(self._font_medium, self._subtitle, rl.Vector2(text_x, box_y + 44.0), sub_size, 0, sub_col)
    else:
      t_h = measure_text_cached(self._font_bold, self._title, title_size).y
      rl.draw_text_ex(self._font_bold, self._title, rl.Vector2(text_x, box_y + (box_h - t_h) / 2.0), title_size, 0, title_col)
