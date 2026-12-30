"""Remove the large widget-state blob that Deepchecks/Plotly add to notebook metadata (keeps all cells and outputs)."""
import sys, nbformat
p = sys.argv[1] if len(sys.argv) > 1 else 'AI_Ethics_STARTER.ipynb'
nb = nbformat.read(p, as_version=4); nb.metadata.pop('widgets', None); nbformat.write(nb, p)
import os; print(f'{p}: {os.path.getsize(p)/1e6:.2f} MB')
