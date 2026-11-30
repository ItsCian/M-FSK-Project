"""Spectrogramme d'une trame émise, pour la figure du poster.

Génère le signal "Bonjour" en M = 4 avec mfsk.emettre() et trace son spectrogramme.
Lancer dans le dossier recepteur/ :  python spectrogramme.py
-> crée fig_spectrogramme.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

import mfsk

x, sym = mfsk.emettre("Bonjour", 4)  # signal joué par le haut-parleur
f, t, S = spectrogram(x, mfsk.FS, nperseg=2048, noverlap=1792)

fig, ax = plt.subplots(figsize=(12, 3))
ax.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", cmap="Blues", vmin=-80, vmax=-25)
ax.set_ylim(500, 5200)
ax.set_xlabel("Temps (s)")
ax.set_ylabel("Fréquence (Hz)")
ax.set_title("Trame émise : « Bonjour », M = 4", loc="left")
fig.savefig("fig_spectrogramme.png", dpi=200, bbox_inches="tight")
print(f"{len(sym)} notes, durée {len(x) / mfsk.FS:.2f} s -> fig_spectrogramme.png")