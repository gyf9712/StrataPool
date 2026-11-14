"""Layout check run before saving every paper figure.

Problems reported:
  - two drawn text labels whose boxes overlap (rotated tick labels of the same axis are exempt: their axis-aligned boxes
    overlap although the glyphs do not);
  - a text label lying over another axes that shows an image (e.g. a label covering a slide thumbnail).
Only text that is actually drawn is considered: tick labels of switched-off axes and ticks outside the view are skipped.
Prints every problem and returns the number found."""
import sys

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass


def _tick_labels(ax):
    """(drawn, all) tick-label texts of an axes."""
    drawn, every = set(), set()
    for axis in (ax.xaxis, ax.yaxis):
        for t in axis.get_major_ticks() + axis.get_minor_ticks():
            every.update((id(t.label1), id(t.label2)))
        if not ax.axison or not axis.get_visible():
            continue
        for t in axis._update_ticks():
            for lab in (t.label1, t.label2):
                if lab.get_visible():
                    drawn.add(id(lab))
    return drawn, every


def check(fig, name, pad=1.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    drawn, every = set(), set()
    for ax in fig.axes:
        d, e = _tick_labels(ax)
        drawn |= d
        every |= e
    seen, boxes = set(), []
    from matplotlib.text import Text
    for t in fig.findobj(match=Text):
        if id(t) in seen:
            continue
        seen.add(id(t))
        try:
            if not t.get_visible() or not str(t.get_text()).strip():
                continue
        except Exception:
            continue
        if id(t) in every and id(t) not in drawn:
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        boxes.append((t, bb.padded(-pad)))
    problems = 0
    rot = lambda t: t.get_rotation() % 90 != 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ta, a), (tb, b) = boxes[i], boxes[j]
            if a.overlaps(b) and not (rot(ta) and rot(tb)):
                print(f"[{name}] text overlap: '{str(ta.get_text()).strip()[:30]}'  <->  '{str(tb.get_text()).strip()[:30]}'")
                problems += 1
    for ax in fig.axes:
        if not ax.images:
            continue
        abb = ax.get_window_extent(r).padded(-2)
        for t, bb in boxes:
            if getattr(t, "axes", None) is ax:
                continue
            if bb.overlaps(abb):
                print(f"[{name}] text '{str(t.get_text()).strip()[:30]}' lies over an image panel")
                problems += 1
    print(f"[{name}] layout check: {problems} problem(s)")
    return problems
