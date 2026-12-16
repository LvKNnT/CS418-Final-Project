"""Generate latex/figures/adapters.tex (TikZ) from the saved adapter_list.npy of runs 101 (SAFM) and 102 (ACM).
Run from the project root with the conda env: .conda-safm/python.exe latex/figures/make_adapter_fig.py"""
import glob, numpy as np
TASKS = ["e2enlg", "rnnlg.rest", "rnnlg.hotel", "rnnlg.laptop"]
SHORT = ["E2E", "Rest.", "Hotel", "Laptop"]
COL = {"0": "white", "1": "c1", "2": "c2", "3": "c3", "4": "c4"}
out = [r"\begin{tikzpicture}[x=0.52cm,y=0.42cm,font=\scriptsize]"]
y0 = 0
for name, rid in [("SAFM", "101"), ("ACM", "102")]:
    lst = np.load(glob.glob(f"runs/models/gpt2/lll/{rid}_*/rnnlg.laptop/adapter_list.npy")[0])
    out.append(rf"\node[anchor=east,font=\scriptsize\bfseries] at (-1.3,{y0+0.5}) {{{name}}};")
    for t in range(4):
        y = y0 - t
        out.append(rf"\node[anchor=east] at (-0.1,{y-0.5}) {{{SHORT[t]}}};")
        for l in range(12):
            a = lst[l][t + 1]
            new = a != "0" and all(lst[l][s] != a for s in range(1, t + 1))
            out.append(rf"\fill[{COL[a]}] ({l},{y-1}) rectangle ({l+1},{y});")
            out.append(rf"\draw[gray!60] ({l},{y-1}) rectangle ({l+1},{y});")
            if a != "0":
                lab = r"\textbf{" + a + "}" if new else a
                out.append(rf"\node at ({l+0.5},{y-0.5}) {{{lab}}};")
    y0 -= 5
for l in range(12):
    out.append(rf"\node at ({l+0.5},{y0+0.4}) {{{l+1}}};")
out.append(rf"\node at (6,{y0-0.4}) {{GPT-2 layer}};")
out.append(r"\end{tikzpicture}")
open("latex/figures/adapters.tex", "w").write("\n".join(out) + "\n")
print("wrote latex/figures/adapters.tex")
