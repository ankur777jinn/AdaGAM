import h5py, numpy as np, matplotlib, os, json
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "D:/Antigravity/AdaGAM_results/mc_data/modelnet_c"; OUT = os.path.dirname(os.path.abspath(__file__))
cls = json.load(open("D:/Antigravity/AdaGAM_results/web_build/manifest.json"))["classes"]
def load(n):
    with h5py.File(f"{R}/{n}.h5") as f: return f["data"][:], f["label"][:].reshape(-1)
clean, lab = load("clean"); outl, _ = load("add_global_4"); jit, _ = load("jitter_2")
want = ["airplane","chair","guitar","bookshelf","lamp","car","toilet","piano","bottle","laptop","person","table"]
def ply(p, xyz):
    with open(p, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        for x,y,z in xyz: f.write(f"{x:.5f} {y:.5f} {z:.5f}\n")
def png(p, xyz, title):
    fig = plt.figure(figsize=(4,4), dpi=150); ax = fig.add_subplot(projection="3d")
    ax.scatter(xyz[:,0], xyz[:,2], xyz[:,1], s=2, c=xyz[:,1], cmap="viridis"); ax.set_title(title)
    ax.set_axis_off(); ax.view_init(20, -60); lim=1; ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim); ax.set_zlim(-lim,lim)
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
rows=[]
for c in want:
    i = int(np.where(lab == cls.index(c))[0][0])
    for tag, arr in [("clean", clean), ("outliers", outl), ("jitter", jit)]:
        base = f"{OUT}/{c}_{tag}"; ply(base + ".ply", arr[i]); png(base + ".png", arr[i], f"{c} ({tag}) · test #{i}")
    rows.append(f"| {c} | {i} | {c}_clean.ply | {c}_outliers.ply | {c}_jitter.ply |")
open(f"{OUT}/README.md","w").write("# Demo samples (ModelNet-C test set)\n\nUpload any .ply at https://ankur777jinn.github.io/AdaGAM/ (\"upload your own\"). The .png next to each file is a picture of that point cloud. True class is the file name.\n\n- clean: original test object\n- outliers: Add-Global severity 5 (stray points; where AdaGAM tends to win)\n- jitter: Jitter severity 3 (noise; where AdaGAM tends to lose)\n\n| class | test index | clean | outliers | jitter |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
print("done", len(rows))
