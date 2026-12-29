#!/usr/bin/env python3
"""Record docs/images/livmach_demo.gif: the breathing, beating body next to the body monitor.

    .venv/bin/python tools/make_readme_gif.py [--seconds 4] [--fps 12.5]

The simulation clock is stepped frame by frame (not real time), so 3D motion and monitor traces are in
exact sync. With 15 breaths/min and 75 bpm, 4 s hold one breath and five beats: the 3D part loops seamlessly.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "images", "livmach_demo.gif"))
    ap.add_argument("--height", type=int, default=400)
    a = ap.parse_args()

    from PIL import Image
    from livmach.motion import cardiac_phase, pulse_phase, respiratory_phase
    from livmach.viewer import run

    HR, RR, DEPTH = 75.0, 15.0, 1.0
    state = {"hr": HR, "rr": RR, "depth": DEPTH, "heart_on": True, "breath_on": True}

    def qimage_to_pil(q):
        q = q.convertToFormat(q.Format.Format_RGB888)
        w, h, bpl = q.width(), q.height(), q.bytesPerLine()
        arr = np.frombuffer(q.constBits(), np.uint8, h * bpl).reshape(h, bpl)[:, :w * 3].reshape(h, w, 3)
        return Image.fromarray(arr.copy())

    def record(win, app):
        win.timer.stop()                                    # we drive the clock
        win.pane_btns.button(1).setChecked(True)          # Physiology: the live simulation
        win._open_monitor()
        mon = win.monitor
        mon.resize(1000, 500)
        # camera: torso, slightly from the left-front, skin translucent
        lo, hi = win.model.bounds()
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.76 * (hi[2] - lo[2])])
        d = np.array([0.35, -1.0, 0.10]); d /= np.linalg.norm(d)
        win.pl.camera_position = [tuple(c + d * 1500), tuple(c), (0, 0, 1)]
        win.pl.camera.view_angle = 30
        win.pl.reset_camera_clipping_range()
        t0 = 12.0                                           # pre-fill the monitor sweeps (12 s resp sweep)
        for t in np.arange(0.0, t0, 1 / 50):
            mon.tick(t, state)
        from PySide6 import QtWidgets as _W
        export_y = mon.findChild(_W.QGroupBox).geometry().top() - 4
        frames = []
        n = int(round(a.seconds * a.fps))
        for i in range(n):
            t = t0 + i / a.fps
            r = respiratory_phase(t, RR) * DEPTH
            win._set_phase(r, cardiac_phase(t, HR), pulse_phase(t, HR))
            win.pl.render()
            mon.tick(t, state)
            app.processEvents()
            body = Image.fromarray(win.pl.screenshot(return_img=True))
            W, H = body.size                                # crop the centre of the 3D view
            cw = int(H * 0.9)
            body = body.crop(((W - cw) // 2, 0, (W + cw) // 2, H)).resize((int(a.height * 0.9), a.height),
                                                                           Image.LANCZOS)
            m = qimage_to_pil(mon.grab().toImage())
            m = m.crop((0, 0, m.width, export_y))           # traces + numbers only, no export controls
            m = m.resize((int(m.width * a.height / m.height), a.height), Image.LANCZOS)
            f = Image.new("RGB", (body.width + m.width, a.height))
            f.paste(body, (0, 0))
            f.paste(m, (body.width, 0))
            frames.append(f)
        pal = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
        q[0].save(a.out, save_all=True, append_images=q[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
        print(f"{a.out}: {len(q)} frames, {q[0].size}, {os.path.getsize(a.out) / 1e6:.1f} MB")
        app.quit()

    run(on_start=record)


if __name__ == "__main__":
    main()
