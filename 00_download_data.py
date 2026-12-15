"""Download the raw UCI file into data/diabetic_data.csv (CC BY 4.0, UCI dataset 296)."""
import io, os, urllib.request, zipfile

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
os.makedirs("data", exist_ok=True)
try:
    with urllib.request.urlopen(URL, timeout=60) as resp:
        zipBytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(zipBytes)) as zf:
        zf.extract("diabetic_data.csv", "data")
    print("saved data/diabetic_data.csv")
except Exception as err:
    print("Download failed:", err)
    print("Get the zip manually from https://archive.ics.uci.edu/dataset/296 and put")
    print("diabetic_data.csv in the data/ folder.")
