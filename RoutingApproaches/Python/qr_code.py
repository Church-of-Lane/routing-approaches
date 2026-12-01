"""Generate QR codes linking to the project page."""
import segno

URL = "https://jahanrashidi.com/routing-approaches"
BACKGROUND = "#1E3765"
FOREGROUNDS = {"gold": "#F1C500", "white": "#FFFFFF"}

qr = segno.make(URL, error="h")
for name, color in FOREGROUNDS.items():
    for ext, kwargs in (("png", {"scale": 20}), ("svg", {"scale": 10})):
        qr.save(f"qr/qr_{name}.{ext}", dark=color, light=BACKGROUND, border=4, **kwargs)
print(qr.designator)
