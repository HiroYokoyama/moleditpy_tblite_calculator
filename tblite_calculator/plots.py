"""Small QPainter plots for the AIMNet2 and OrbMol Calculators.

No plotting library is needed: an optimisation trace and a stick
spectrum are a few lines and rectangles.  Both plugins keep this file
identical.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

ACCENT = QColor("#1f77b4")
SECOND = QColor("#d62728")
SELECTED = QColor("#ff7f0e")


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick positions covering [lo, hi]."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo] if math.isfinite(lo) else []
    raw = (hi - lo) / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step - 1e-9) * step
    ticks, t = [], first
    while t <= hi + step * 1e-9:
        ticks.append(0.0 if abs(t) < step * 1e-9 else t)
        t += step
    return ticks


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        return f"{v:.0e}"
    if a >= 100:
        return f"{v:.0f}"
    return f"{v:.3g}"


class Plot(QWidget):
    """One x/y panel: lines and/or vertical sticks, optional log y axis.

    ``stickClicked`` reports the index of the stick nearest to a click.
    """

    stickClicked = Signal(int)

    def __init__(self, xlabel: str = "", ylabel: str = "", parent=None):
        super().__init__(parent)
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.log_y = False
        self.x_reversed = False
        self.lines: list[tuple[list, list, QColor]] = []
        self.sticks: tuple[list, list] = ([], [])
        self.hlines: list[tuple[float, QColor]] = []
        self.selected: int | None = None
        self.empty_text = "No data"
        self.x_range: tuple[float, float] | None = None
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    # -- data ------------------------------------------------------------

    def clear(self):
        self.lines, self.sticks, self.hlines, self.selected = [], ([], []), [], None
        self.x_range = None
        self.update()

    def set_line(self, xs, ys, color: QColor = ACCENT, index: int = 0):
        while len(self.lines) <= index:
            self.lines.append(([], [], color))
        self.lines[index] = (list(xs), list(ys), color)
        self.update()

    def set_sticks(self, xs, heights):
        self.sticks = (list(xs), list(heights))
        self.update()

    def has_data(self) -> bool:
        return any(len(x) for x, _y, _c in self.lines) or bool(self.sticks[0])

    # -- geometry --------------------------------------------------------

    def _ty(self, v: float) -> float:
        return math.log10(v) if self.log_y else v

    def _data_ranges(self):
        xs, ys = [], []
        for x, y, _c in self.lines:
            xs += x
            ys += y
        xs += self.sticks[0]
        ys += self.sticks[1]
        if self.sticks[0]:
            ys.append(0.0)
        ys += [v for v, _c in self.hlines]
        if self.log_y:
            ys = [v for v in ys if v > 0]
        xs = [v for v in xs if math.isfinite(v)]
        ys = [self._ty(v) for v in ys if math.isfinite(v)]
        if not xs or not ys:
            return None
        x0, x1 = self.x_range or (min(xs), max(xs))
        y0, y1 = min(ys), max(ys)
        if x1 == x0:
            x0, x1 = x0 - 1, x1 + 1
        if y1 == y0:
            pad = abs(y0) * 0.1 or 1.0
            y0, y1 = y0 - pad, y1 + pad
        else:
            pad = (y1 - y0) * 0.08
            y0, y1 = y0 - (0 if (self.sticks[0] and not self.log_y) else pad), y1 + pad
        return x0, x1, y0, y1

    def _frame(self) -> QRectF:
        fm = self.fontMetrics()
        left = fm.horizontalAdvance("-0.000e+00") + 14
        top = 8 + (fm.height() + 2 if self.ylabel else 0)  # title row above the frame
        return QRectF(left, top, max(10, self.width() - left - 12),
                      max(10, self.height() - top - 2 * fm.height() - 10))

    def _mapper(self):
        ranges = self._data_ranges()
        if ranges is None:
            return None
        x0, x1, y0, y1 = ranges
        r = self._frame()

        def to_px(x, y):
            fx = (x - x0) / (x1 - x0)
            if self.x_reversed:
                fx = 1 - fx
            fy = (self._ty(y) - y0) / (y1 - y0)
            return QPointF(r.left() + fx * r.width(), r.bottom() - fy * r.height())

        return to_px, ranges, r

    # -- painting --------------------------------------------------------

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        text_color = self.palette().color(self.foregroundRole())
        mapped = self._mapper()
        if mapped is None:
            p.setPen(text_color)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_text)
            p.end()
            return
        to_px, (x0, x1, y0, y1), r = mapped
        grid = QColor(text_color)
        grid.setAlpha(40)
        fm = self.fontMetrics()

        # axes, grid and tick labels
        p.setPen(QPen(grid, 1))
        y_target = max(2, min(5, int(r.height() // (fm.height() * 1.6))))
        for t in nice_ticks(y0, y1, y_target):
            y = r.bottom() - (t - y0) / (y1 - y0) * r.height()
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.save()
            p.setPen(text_color)
            label = _fmt(10 ** t) if self.log_y else _fmt(t)
            p.drawText(QRectF(0, y - fm.height() / 2, r.left() - 6, fm.height()),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
            p.restore()
        for t in nice_ticks(x0, x1, 6):
            x = to_px(t, 10 ** y0 if self.log_y else y0).x()
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.save()
            p.setPen(text_color)
            p.drawText(QRectF(x - 40, r.bottom() + 2, 80, fm.height()),
                       Qt.AlignmentFlag.AlignHCenter, _fmt(t))
            p.restore()
        p.setPen(QPen(text_color, 1))
        p.drawRect(r)
        p.drawText(QRectF(r.left(), r.bottom() + fm.height() + 2, r.width(), fm.height()),
                   Qt.AlignmentFlag.AlignHCenter, self.xlabel)
        p.drawText(QRectF(r.left(), r.top() - fm.height() - 3, r.width(), fm.height()),
                   Qt.AlignmentFlag.AlignLeft, self.ylabel)

        p.setClipRect(r)
        for value, color in self.hlines:
            if self.log_y and value <= 0:
                continue
            y = to_px(x0, value).y()
            p.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))

        for xs, ys, color in self.lines:
            pts = [to_px(x, y) for x, y in zip(xs, ys)
                   if math.isfinite(x) and math.isfinite(y) and (y > 0 or not self.log_y)]
            if not pts:
                continue
            path = QPainterPath(pts[0])
            for pt in pts[1:]:
                path.lineTo(pt)
            p.setPen(QPen(color, 1.6))
            p.drawPath(path)
            if len(pts) < 60:
                p.setBrush(color)
                for pt in pts:
                    p.drawEllipse(pt, 2.2, 2.2)
                p.setBrush(Qt.BrushStyle.NoBrush)

        base = 10 ** y0 if self.log_y else max(y0, 0.0)
        for i, (x, h) in enumerate(zip(*self.sticks)):
            color = SELECTED if i == self.selected else ACCENT
            p.setPen(QPen(color, 2.5 if i == self.selected else 1.4))
            p.drawLine(to_px(x, base), to_px(x, h))
        p.end()

    def mousePressEvent(self, event):
        mapped = self._mapper()
        if mapped is None or not self.sticks[0]:
            return super().mousePressEvent(event)
        to_px = mapped[0]
        x = event.position().x()
        dist = [abs(to_px(sx, 0 if not self.log_y else 1).x() - x) for sx in self.sticks[0]]
        best = min(range(len(dist)), key=dist.__getitem__)
        if dist[best] <= 8:
            self.stickClicked.emit(best)
        return super().mousePressEvent(event)


class ConvergencePlot(QWidget):
    """Energy (relative to the latest step) and Fmax per optimisation step."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.energy = Plot("Step", "Energy relative to latest step (kcal/mol)")
        self.fmax = Plot("Step", "Max force (eV/A, log scale)")
        self.fmax.log_y = True
        for plot in (self.energy, self.fmax):
            plot.empty_text = "Run an optimization to see its progress"
            layout.addWidget(plot)
        self.steps: list[int] = []
        self.energies_ev: list[float] = []
        self.fmaxes: list[float] = []
        self.threshold: float | None = None

    def reset(self, threshold: float | None = None):
        self.steps, self.energies_ev, self.fmaxes = [], [], []
        self.threshold = threshold
        self.energy.clear()
        self.fmax.clear()
        if threshold:
            self.fmax.hlines = [(threshold, SECOND)]

    def add_point(self, step: int, energy_ev: float, fmax: float):
        self.steps.append(step)
        self.energies_ev.append(energy_ev)
        self.fmaxes.append(fmax)
        self._redraw()

    def relative_kcal(self) -> list[float]:
        if not self.energies_ev:
            return []
        last = self.energies_ev[-1]
        return [(e - last) * 23.060547830619 for e in self.energies_ev]

    def _redraw(self):
        self.energy.set_line(self.steps, self.relative_kcal())
        self.fmax.set_line(self.steps, self.fmaxes, SECOND)


def broadened(freqs, heights, fwhm: float = 20.0, lo: float | None = None,
              hi: float | None = None, points: int = 600):
    """Lorentzian-broadened spectrum on a grid: (xs, ys), peak-normalised."""
    pairs = [(f, h) for f, h in zip(freqs, heights) if f > 0 and h is not None]
    if not pairs:
        return [], []
    lo = 0.0 if lo is None else lo
    hi = max(f for f, _h in pairs) * 1.1 + 50 if hi is None else hi
    g = fwhm / 2.0
    xs = [lo + (hi - lo) * i / (points - 1) for i in range(points)]
    ys = [sum(h * g * g / ((x - f) ** 2 + g * g) for f, h in pairs) for x in xs]
    top = max(ys) or 1.0
    return xs, [y / top for y in ys]


class SpectrumPlot(Plot):
    """Vibrational stick spectrum, wavenumber decreasing to the right.

    With intensities the sticks are scaled to the strongest band and a
    broadened envelope is drawn; without, every band has unit height.
    """

    def __init__(self, parent=None):
        super().__init__("Wavenumber (cm-1)", "", parent)
        self.x_reversed = True
        self.empty_text = "Run a frequency calculation to see the spectrum"
        self.index_map: list[int] = []

    def set_spectrum(self, freqs, intensities=None):
        self.clear()
        keep = [i for i, f in enumerate(freqs) if f > 0]
        self.index_map = keep
        xs = [freqs[i] for i in keep]
        if not xs:
            self.update()
            return
        if intensities is not None:
            vals = [max(float(intensities[i] or 0.0), 0.0) for i in keep]
            top = max(vals) or 1.0
            heights = [v / top for v in vals]
            self.ylabel = "Relative IR intensity"
            env_x, env_y = broadened(xs, heights, hi=max(xs) * 1.1 + 50)
            self.set_line(env_x, env_y, QColor(150, 150, 150))
        else:
            heights = [1.0] * len(xs)
            self.ylabel = "Band positions (no intensities)"
        self.x_range = (0.0, max(xs) * 1.1 + 50)
        self.set_sticks(xs, heights)

    def select_mode(self, mode_index: int | None):
        self.selected = (self.index_map.index(mode_index)
                         if mode_index in self.index_map else None)
        self.update()

    def mode_for_stick(self, stick_index: int) -> int:
        return self.index_map[stick_index]
