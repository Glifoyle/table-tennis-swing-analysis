import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

plt.rcParams["font.family"] = "BIZ UDPGothic"

TEAL = "#0B5B56"
TEAL2 = "#3E8C85"
MIST = "#F1F7F5"
GRAY = "#4E5C5B"
LIGHT = "#8FA5A2"
INK = "#1B1B1B"

fig, ax = plt.subplots(figsize=(10, 6.4), dpi=220)
ax.set_xlim(0.25, 9.85); ax.set_ylim(7.45, 0.4)
ax.set_aspect("equal"); ax.axis("off")

# table (portrait, long axis away from the player)
tx, ty, tw, th = 5.18, 1.00, 2.45, 3.95
ax.add_patch(Rectangle((tx, ty), tw, th, facecolor=MIST, edgecolor=TEAL, lw=2.2, zorder=1))
net_y = ty + th / 2
ax.plot([tx, tx + tw], [net_y, net_y], color=TEAL, lw=3.4, zorder=3, solid_capstyle="butt")
ax.text(tx + tw / 2, net_y - 0.10, "ネット", ha="center", va="bottom", fontsize=12, color=TEAL)
ax.text(tx + tw + 0.14, ty + th / 2, "2.74 m × 1.525 m", rotation=270, ha="center", va="center",
        fontsize=9.5, color=LIGHT)

# player outside the table, near end
px, py = 6.40, 5.65
ax.add_patch(Circle((px, py), 0.115, facecolor=INK, edgecolor="white", lw=1.2, zorder=6))
ax.text(px + 0.24, py, "選手（台の外）", ha="left", va="center", fontsize=12.5, color=INK)

ipad = (px, 6.85)
iphone = (2.30, py)

ax.plot([ipad[0], px], [ipad[1], py], color=TEAL2, lw=1.5, ls=(0, (5, 4)), zorder=2)
ax.plot([iphone[0], px], [iphone[1], py], color=TEAL2, lw=1.5, ls=(0, (5, 4)), zorder=2)

def camera(x, y, w, h):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=TEAL, edgecolor=TEAL, lw=1, zorder=5))

camera(*ipad, w=0.52, h=0.34)
camera(*iphone, w=0.34, h=0.52)

ax.text(ipad[0] + 0.42, ipad[1] - 0.12, "iPad（正後方）", ha="left", va="center",
        fontsize=12.5, color=TEAL, fontweight="bold")
ax.text(ipad[0] + 0.42, ipad[1] + 0.18, "4K / 60 fps", ha="left", va="center", fontsize=10.5, color=GRAY)

ax.text(iphone[0] - 0.28, iphone[1] - 0.62, "iPhone（側面・身体と平行）", ha="left", va="bottom",
        fontsize=12.5, color=TEAL, fontweight="bold")
ax.text(iphone[0] - 0.28, iphone[1] - 0.33, "1080p / 60 fps", ha="left", va="bottom", fontsize=10.5, color=GRAY)

# right angle: rays go left and down from the player, so the bracket sits lower-left
bx, by = px - 0.32, py + 0.32
ax.plot([px, bx], [by, by], color=GRAY, lw=1.2, zorder=4)
ax.plot([bx, bx], [by, py], color=GRAY, lw=1.2, zorder=4)
ax.text(bx - 0.12, by, "約 90°", ha="right", va="center", fontsize=11, color=GRAY)

ax.text(0.45, 6.55, "三脚の高さ：両方とも 1.5 m", ha="left", va="center", fontsize=11.5, color=GRAY)
ax.text(0.45, 6.92, "撮影は屋内・1 人・1 打法", ha="left", va="center", fontsize=9.5, color=LIGHT)

plt.subplots_adjust(0, 0, 1, 1)
fig.savefig("presentation_assets/setup_correct.png", dpi=220, facecolor="white")
print("ok")
