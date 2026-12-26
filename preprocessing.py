import re

NORMALISASI = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "sy": "saya",
    "km": "kamu",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
}

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan",
    "ini", "itu", "juga", "atau", "nya", "saja", "aja", "ada",
    "saya", "aku", "kamu", "kita", "kami", "mereka", "akan",
    "adalah", "oleh", "sebagai", "tentang", "si", "pun", "lah",
}

KATA_NEGASI = {"tidak", "bukan", "belum", "kurang", "jangan"}


def bersihkan_teks(teks: str) -> str:
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\S+", " ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    kata_list = []
    for kata in teks.split():
        kata = NORMALISASI.get(kata, kata)
        if kata not in STOPWORDS_ID and len(kata) > 1:
            kata_list.append(kata)

    # Gabungkan kata negasi dengan kata berikutnya memakai garis bawah (_)
    hasil = []
    i = 0
    while i < len(kata_list):
        if kata_list[i] in KATA_NEGASI and i + 1 < len(kata_list):
            hasil.append(f"{kata_list[i]}_{kata_list[i + 1]}")
            i += 2
        else:
            hasil.append(kata_list[i])
            i += 1
    return " ".join(hasil)
