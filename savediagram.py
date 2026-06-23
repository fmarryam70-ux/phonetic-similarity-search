import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

fig, ax = plt.subplots(figsize=(10, 14))
fig.patch.set_facecolor('#0a1628')
ax.set_facecolor('#0a1628')
ax.set_xlim(0, 10)
ax.set_ylim(0, 14)
ax.axis('off')

def box(ax, x, y, w, h, label, sub, color, tcolor='white'):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.1", facecolor=color, edgecolor='#ffffff22', linewidth=0.5))
    ax.text(x+w/2, y+h/2+0.12, label, ha='center', va='center',
            fontsize=11, fontweight='bold', color=tcolor)
    ax.text(x+w/2, y+h/2-0.18, sub, ha='center', va='center',
            fontsize=8.5, color='#ffffffaa')

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle='->', color='#64748b', lw=1.2))

# Phase labels
for phase, y in [('Phase 1',12.3),('Phase 2',10.0),('Phase 3',7.3),('Phase 4',5.0),('Phase 5',2.7)]:
    ax.text(0.1, y, phase, fontsize=8, color='#475569')

# Title
ax.text(5, 13.5, 'Phonetic Similarity Search — System Pipeline',
        ha='center', fontsize=13, fontweight='bold', color='white')
ax.text(5, 13.1, 'CP-310 Machine Learning & AI | UET Taxila',
        ha='center', fontsize=9, color='#64748b')

# Phase 1 — User Input
box(ax, 2.5, 11.8, 5, 0.9, 'User Input', 'Word / name / phrase', '#1e293b')
arrow(ax, 5, 11.8, 5, 11.2)

# Phase 2 — CMU + G2P
box(ax, 0.5, 9.8, 3.5, 0.9, 'CMU Dictionary', '~130,000 words', '#0f4c3a')
box(ax, 6, 9.8, 3.5, 0.9, 'G2P Neural Model', 'Out-of-vocabulary', '#2d1b69')
ax.annotate('', xy=(2.25, 10.75), xytext=(4.5, 11.8),
    arrowprops=dict(arrowstyle='->', color='#64748b', lw=1))
ax.annotate('', xy=(7.75, 10.75), xytext=(5.5, 11.8),
    arrowprops=dict(arrowstyle='->', color='#64748b', lw=1))
ax.text(3.2, 11.35, 'In CMU?', fontsize=7.5, color='#94a3b8')
ax.text(6.2, 11.35, 'Not found', fontsize=7.5, color='#94a3b8')

# Merge to ARPAbet
ax.annotate('', xy=(5, 9.2), xytext=(2.25, 9.8),
    arrowprops=dict(arrowstyle='->', color='#64748b', lw=1))
ax.annotate('', xy=(5, 9.2), xytext=(7.75, 9.8),
    arrowprops=dict(arrowstyle='->', color='#64748b', lw=1))
box(ax, 2.5, 8.3, 5, 0.9, 'ARPAbet Phoneme String', 'e.g.  S M IH1 TH', '#1e3a8f')
arrow(ax, 5, 8.3, 5, 7.6)

# Phase 3 — Embedding
box(ax, 1.5, 6.6, 7, 0.9, 'Sentence Transformer', 'all-MiniLM-L6-v2  →  384-dim vector', '#713f12')
arrow(ax, 5, 6.6, 5, 5.9)

# Phase 4 — FAISS
box(ax, 1.5, 4.9, 7, 0.9, 'FAISS Vector Index', 'L2 nearest-neighbour search  (k=10)', '#7f1d1d')
arrow(ax, 5, 4.9, 5, 4.2)

# Phase 5 — Flask UI
box(ax, 1.5, 3.2, 7, 0.9, 'Flask Web Interface', 'Top 10 results + phonetic details', '#14532d')

# Dataset note
ax.add_patch(mpatches.FancyBboxPatch((7.8, 6.6), 1.8, 0.9,
    boxstyle="round,pad=0.1", facecolor='none', edgecolor='#334155',
    linewidth=0.8, linestyle='dashed'))
ax.text(8.7, 7.05, 'Pre-indexed\nCMU dataset', ha='center', va='center',
        fontsize=7.5, color='#64748b')
ax.annotate('', xy=(8.5, 6.6), xytext=(8.5, 7.5),
    arrowprops=dict(arrowstyle='->', color='#334155', lw=0.8))

plt.tight_layout()
plt.savefig('pipeline_diagram.png', dpi=200, bbox_inches='tight', facecolor='#0a1628')
print("Saved: pipeline_diagram.png")
plt.show()