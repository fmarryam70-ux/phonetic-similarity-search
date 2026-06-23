import matplotlib.pyplot as plt
import numpy as np
import time
import faiss
import pickle
import phonetics
from nltk.corpus import cmudict
from sentence_transformers import SentenceTransformer
from g2p_en import G2p

# ── Load ──────────────────────────────────────────────
print("Loading...")
index = faiss.read_index("phonetic_index.faiss")
with open("words_list.pkl", "rb") as f:
    valid_words = pickle.load(f)
cmu = cmudict.dict()
g2p = G2p()
model = SentenceTransformer('all-MiniLM-L6-v2')

# ── CMU + G2P function (same as app.py) ───────────────
def get_phones(word):
    if word in cmu:
        return cmu[word][0], "CMU"
    phones = g2p(word)
    phones = [p for p in phones if p != ' ']
    return phones, "G2P"

def get_results(word, top_k=10):
    word = word.lower()
    phones, source = get_phones(word)
    phone_str = " ".join(phones)
    t1 = time.time()
    emb = model.encode([phone_str]).astype('float32')
    distances, indices = index.search(emb, top_k)
    t2 = time.time()
    results = [(valid_words[i], round(float(d), 4)) for i, d in zip(indices[0], distances[0])]
    return results, round((t2 - t1) * 1000, 1), source

# ── Data ──────────────────────────────────────────────
# CMU words + G2P words dono test karein
test_words = ["smith", "catherine", "ahmad", "zainab", "maryam", "waqar"]
all_results = {}
all_times   = {}
all_sources = {}
for w in test_words:
    res, t, src = get_results(w)
    all_results[w] = res
    all_times[w]   = t
    all_sources[w] = src
    print(f"  {w} [{src}]: {t}ms")

# ── Style ─────────────────────────────────────────────
plt.style.use('dark_background')
BG    = '#0a1628'
BG2   = '#0f1f3d'
GRID  = '#1e3a5f'
BLUE  = '#3b82f6'
LBLUE = '#60a5fa'
GREEN = '#10b981'
PURP  = '#8b5cf6'
AMBER = '#f59e0b'
RED   = '#ef4444'

def base_fig(title):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG2)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors='#94a3b8', labelsize=9)
    ax.set_title(title, color='white', fontsize=13,
                 fontweight='bold', pad=12)
    ax.yaxis.label.set_color('#94a3b8')
    ax.xaxis.label.set_color('#94a3b8')
    fig.suptitle('CP-310 ML & AI | UET Taxila — CMU + G2P System',
                 fontsize=9, color='#475569', y=0.02)
    return fig, ax

# ════════════════════════════════════════════════════
# Graph 1 — smith (CMU)
# ════════════════════════════════════════════════════
fig1, ax1 = base_fig('Top 10 Similar Words — "smith" [CMU Dictionary]')
words_s = [r[0] for r in all_results["smith"]]
dists_s = [r[1] for r in all_results["smith"]]
colors1 = [BLUE if i < 3 else LBLUE for i in range(len(words_s))]
bars = ax1.barh(words_s[::-1], dists_s[::-1],
                color=colors1[::-1], edgecolor='none', height=0.6)
for bar, val in zip(bars, dists_s[::-1]):
    ax1.text(val + 0.001, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=8, color='#94a3b8')
ax1.set_xlabel('Distance Score (lower = more similar)')
ax1.set_xlim(0, max(dists_s) * 1.3)
ax1.grid(axis='x', color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph1_smith.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph1_smith.png")

# ════════════════════════════════════════════════════
# Graph 2 — catherine (CMU)
# ════════════════════════════════════════════════════
fig2, ax2 = base_fig('Top 10 Similar Words — "catherine" [CMU Dictionary]')
words_c = [r[0] for r in all_results["catherine"]]
dists_c = [r[1] for r in all_results["catherine"]]
colors2 = [GREEN if i < 3 else '#34d399' for i in range(len(words_c))]
bars2 = ax2.barh(words_c[::-1], dists_c[::-1],
                 color=colors2[::-1], edgecolor='none', height=0.6)
for bar, val in zip(bars2, dists_c[::-1]):
    ax2.text(val + 0.001, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=8, color='#94a3b8')
ax2.set_xlabel('Distance Score (lower = more similar)')
ax2.set_xlim(0, max(dists_c) * 1.3)
ax2.grid(axis='x', color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph2_catherine.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph2_catherine.png")

# ════════════════════════════════════════════════════
# Graph 3 — zainab (G2P) ← naya!
# ════════════════════════════════════════════════════
fig3, ax3 = base_fig('Top 10 Similar Words — "zainab" [G2P Model]')
words_z = [r[0] for r in all_results["zainab"]]
dists_z = [r[1] for r in all_results["zainab"]]
colors3 = [PURP if i < 3 else '#a78bfa' for i in range(len(words_z))]
bars3 = ax3.barh(words_z[::-1], dists_z[::-1],
                 color=colors3[::-1], edgecolor='none', height=0.6)
for bar, val in zip(bars3, dists_z[::-1]):
    ax3.text(val + 0.001, bar.get_y() + bar.get_height()/2,
             f'{val:.4f}', va='center', fontsize=8, color='#94a3b8')
ax3.set_xlabel('Distance Score (lower = more similar)')
ax3.set_xlim(0, max(dists_z) * 1.3)
ax3.grid(axis='x', color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph3_zainab.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph3_zainab.png")

# ════════════════════════════════════════════════════
# Graph 4 — Search Time (CMU vs G2P clearly labeled)
# ════════════════════════════════════════════════════
fig4, ax4 = base_fig('Search Time per Query — CMU vs G2P')
bar_colors4 = []
for w in test_words:
    bar_colors4.append(BLUE if all_sources[w] == "CMU" else PURP)
bars4 = ax4.bar(test_words, list(all_times.values()),
                color=bar_colors4, edgecolor='none', width=0.5)
for bar, val, w in zip(bars4, all_times.values(), test_words):
    label = f'{val}ms\n[{all_sources[w]}]'
    ax4.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.3,
             label, ha='center', fontsize=8,
             color='white', fontweight='bold')
ax4.set_xlabel('Query Word')
ax4.set_ylabel('Time (ms)')
ax4.grid(axis='y', color=GRID, linestyle='--', alpha=0.5)
from matplotlib.patches import Patch
legend = [Patch(color=BLUE, label='CMU Dictionary'),
          Patch(color=PURP, label='G2P Model')]
ax4.legend(handles=legend, fontsize=10, framealpha=0.2, labelcolor='white')
plt.tight_layout()
plt.savefig('graph4_searchtime.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph4_searchtime.png")

# ════════════════════════════════════════════════════
# Graph 5 — Distance by Rank (CMU word vs G2P word)
# ════════════════════════════════════════════════════
fig5, ax5 = base_fig('Distance Score by Rank — CMU vs G2P Words')
compare = [("smith", BLUE, "CMU"), ("catherine", GREEN, "CMU"), ("zainab", PURP, "G2P")]
for word, color, src in compare:
    dists = [r[1] for r in all_results[word]]
    ax5.plot(range(1, 11), dists, marker='o', markersize=6,
             label=f'{word} [{src}]', color=color, linewidth=2.5)
ax5.set_xticks(range(1, 11))
ax5.set_xlabel('Rank (1 = most similar)')
ax5.set_ylabel('Distance Score')
ax5.legend(fontsize=10, framealpha=0.2, labelcolor='white')
ax5.grid(True, color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph5_rankline.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph5_rankline.png")

# ════════════════════════════════════════════════════
# Graph 6 — Top-1 vs Top-3 vs Top-10
# ════════════════════════════════════════════════════
fig6, ax6 = base_fig('Average Distance: Top-1 vs Top-3 vs Top-10')
top1  = [all_results[w][0][1] for w in test_words]
top3  = [np.mean([all_results[w][i][1] for i in range(3)]) for w in test_words]
top10 = [np.mean([all_results[w][i][1] for i in range(10)]) for w in test_words]
x = np.arange(len(test_words))
w = 0.25
ax6.bar(x - w, top1,  w, label='Top-1',  color=BLUE,  edgecolor='none')
ax6.bar(x,     top3,  w, label='Top-3',  color=GREEN, edgecolor='none')
ax6.bar(x + w, top10, w, label='Top-10', color=PURP,  edgecolor='none')
ax6.set_xticks(x)
ax6.set_xticklabels(test_words, rotation=15)
ax6.set_ylabel('Average Distance Score')
ax6.legend(fontsize=10, framealpha=0.2, labelcolor='white')
ax6.grid(axis='y', color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph6_topk.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph6_topk.png")

# ════════════════════════════════════════════════════
# Graph 7 — Phonetic Encoding Length
# ════════════════════════════════════════════════════
fig7, ax7 = base_fig('Phonetic Encoding Length — Soundex vs Metaphone vs ARPAbet/G2P')
enc_words     = ["smith", "catherine", "ahmad", "zainab", "maryam"]
soundex_len   = [len(phonetics.soundex(w)) for w in enc_words]
metaphone_len = [len(phonetics.metaphone(w)) for w in enc_words]
arpabet_len   = []
for w in enc_words:
    ph, _ = get_phones(w)
    arpabet_len.append(len(ph))
x2 = np.arange(len(enc_words))
ax7.bar(x2 - 0.25, soundex_len,   0.25, label='Soundex',        color=BLUE,  edgecolor='none')
ax7.bar(x2,        metaphone_len, 0.25, label='Metaphone',      color=AMBER, edgecolor='none')
ax7.bar(x2 + 0.25, arpabet_len,  0.25, label='ARPAbet / G2P',  color=GREEN, edgecolor='none')
ax7.set_xticks(x2)
ax7.set_xticklabels(enc_words)
ax7.set_ylabel('Code Length')
ax7.legend(fontsize=10, framealpha=0.2, labelcolor='white')
ax7.grid(axis='y', color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph7_encoding.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph7_encoding.png")

# ════════════════════════════════════════════════════
# Graph 8 — Distance Distribution Histogram
# ════════════════════════════════════════════════════
fig8, ax8 = base_fig('Distance Score Distribution (all queries combined)')
all_dists = []
for w in test_words:
    all_dists.extend([r[1] for r in all_results[w]])
ax8.hist(all_dists, bins=15, color=BLUE, edgecolor=BG2, alpha=0.9)
ax8.axvline(np.mean(all_dists), color=AMBER, linestyle='--',
            linewidth=2, label=f'Mean: {np.mean(all_dists):.3f}')
ax8.axvline(np.median(all_dists), color=GREEN, linestyle='--',
            linewidth=2, label=f'Median: {np.median(all_dists):.3f}')
ax8.set_xlabel('Distance Score')
ax8.set_ylabel('Frequency')
ax8.legend(fontsize=10, framealpha=0.2, labelcolor='white')
ax8.grid(axis='y', color=GRID, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('graph8_histogram.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph8_histogram.png")

# ════════════════════════════════════════════════════
# Graph 9 — Best Match Quality
# ════════════════════════════════════════════════════
fig9, ax9 = base_fig('Best Match Quality — Distance to 2nd Result')
best_dists  = [all_results[w][1][1] for w in test_words]
bar_colors9 = [BLUE if all_sources[w] == "CMU" else PURP for w in test_words]
bars9 = ax9.bar(test_words, best_dists,
                color=bar_colors9, edgecolor='none', width=0.5)
for bar, val in zip(bars9, best_dists):
    ax9.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.002,
             f'{val:.4f}', ha='center', fontsize=9,
             color='white', fontweight='bold')
ax9.set_ylabel('Distance Score (lower = better)')
ax9.set_xlabel('Query Word')
ax9.grid(axis='y', color=GRID, linestyle='--', alpha=0.5)
from matplotlib.patches import Patch
legend9 = [Patch(color=BLUE, label='CMU Dictionary'),
           Patch(color=PURP, label='G2P Model')]
ax9.legend(handles=legend9, fontsize=10, framealpha=0.2, labelcolor='white')
plt.tight_layout()
plt.savefig('graph9_bestmatch.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("Saved: graph9_bestmatch.png")

# ── Show ──────────────────────────────────────────────
print("\nAll 9 graphs saved! Opening windows...")
plt.show()