"""11-30 Euclid card + nested areas: v29.pdf = COV_nested (survey_split.nested), EUCLID_spacecraft (ESA artist
impression, data/euclid/Euclid_spacecraft_ESA24912474.jpg from Wikimedia Commons, CC BY-SA 3.0 IGO), the two chart
versions (f1_survey_chart.py, "10,000" tick), then the 35 badges (slide_badges.py -> v29_badges.pdf).
In Prezi the Euclid card sits inside the chart's Euclid dot (100 canvas units wide) and fades in with the dot."""
import os
import subprocess

from PIL import Image

from pack_upload_v13 import T, U, pdf

Image.open(os.path.join(T, "data", "euclid", "Euclid_spacecraft_ESA24912474.jpg")).convert("RGB") \
    .resize((2400, 1350), Image.LANCZOS).save(os.path.join(U, "EUCLID_spacecraft.jpg"), quality=92)
items = [("COV_nested", "v24/COV_nested.jpg"), ("EUCLID", "EUCLID_spacecraft.jpg"),
         ("CHART_base", "F1v8_wide_or_sharp_base.jpg"), ("CHART_euclid", "F1v8_wide_or_sharp_euclid.jpg")]
tmp = os.path.join(T, "prezi_pdf", "v29_jpg.pdf")
pdf(items, tmp)
subprocess.run(["gs", "-q", "-sDEVICE=pdfwrite", "-dAutoFilterColorImages=false", "-dColorImageFilter=/DCTEncode",
                "-dDownsampleColorImages=false", "-dJPEGQ=90", "-o", os.path.join(T, "prezi_pdf", "v29.pdf"), tmp,
                os.path.join(U, "v29_badges.pdf")], check=True)
os.remove(tmp)
