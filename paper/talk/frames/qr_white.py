"""QR_white.jpg: the bare QR code (black on white, >= 4-module quiet zone, 1568 px square) for the tall QR card in
column 1 (11-29 white pass; that version was made ad hoc and pointed at the Railway deep link). Needs segno."""
import io
import os
import sys

from PIL import Image

from viewer_url import VIEWER_URL

sys.path.insert(0, os.environ.get("SEGNO_PATH", ""))
import segno  # noqa: E402  (pip install segno; SEGNO_PATH = where it is, if not in the env)

T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIDE = 1568
qr = segno.make(VIEWER_URL, error="m")
n = qr.symbol_size(border=4)[0]
buf = io.BytesIO()
qr.save(buf, kind="png", scale=SIDE // n, border=4)    # whole pixels per module
code = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
im = Image.new("RGB", (SIDE, SIDE), "white")
im.paste(code, ((SIDE - code.size[0]) // 2, (SIDE - code.size[1]) // 2))
im.save(os.path.join(T, "prezi_upload", "QR_white.jpg"), quality=95)
print(VIEWER_URL, f"{n} modules incl. quiet zone, {SIDE // n} px each")
