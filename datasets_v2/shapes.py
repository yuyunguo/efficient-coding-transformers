"""Pure-numpy shape rendering for the v2 generators. All writers take a uint8 canvas and an intensity value."""
import numpy as np

SHAPES8 = ['vertical_bar', 'horizontal_bar', 'diagonal', 'cross',
           'circle', 'square', 'triangle_up', 'triangle_down']


def draw8(img, name, r, c, size, v):
    s = img.shape[0]
    if name == 'vertical_bar':
        img[r:r + size, c:c + max(2, size // 4)] = v
    elif name == 'horizontal_bar':
        img[r:r + max(2, size // 4), c:c + size] = v
    elif name == 'diagonal':
        t = max(2, size // 5)
        for d in range(size):
            ri, ci = r + d, c + d
            if 0 <= ri < s and 0 <= ci < s:
                img[ri:min(s, ri + t), ci:min(s, ci + t)] = v
    elif name == 'cross':
        arm, t = size // 2, max(2, size // 5)
        cx, cy = r + size // 2, c + size // 2
        img[max(0, cx - arm):min(s, cx + arm), max(0, cy - t // 2):min(s, cy + t // 2 + 1)] = v
        img[max(0, cx - t // 2):min(s, cx + t // 2 + 1), max(0, cy - arm):min(s, cy + arm)] = v
    elif name == 'circle':
        rad = size // 2
        cx, cy = r + rad, c + rad
        for di in range(-rad, rad + 1):
            for dj in range(-rad, rad + 1):
                if di * di + dj * dj <= rad * rad and 0 <= cx + di < s and 0 <= cy + dj < s:
                    img[cx + di, cy + dj] = v
    elif name == 'square':
        img[r:r + size, c:c + size] = v
    elif name in ('triangle_up', 'triangle_down'):
        mid = c + size // 2
        for row in range(size):
            frac = (row + 1) / size if name == 'triangle_up' else 1.0 - (row + 1) / size
            hw = int(frac * size / 2)
            if 0 <= r + row < s:
                img[r + row, max(0, mid - hw):min(s, mid + hw + 1)] = v
    else:
        raise KeyError(name)


FEATURE_SHAPES = ['edge', 'corner', 'dot', 'cross', 'ring']


def draw_feature(img, shape_idx, orient, x, y, p, v=255):
    """Feature shapes. `p` is the shape parameter (length / size / radius / arm / outer radius).
    v2 change: 'dot' gets a tick (up vs right) so its two orientations render differently."""
    s = img.shape[0]
    name = FEATURE_SHAPES[shape_idx]
    if name == 'edge':
        if orient == 0: img[x:min(s, x + p), y] = v
        else: img[x, y:min(s, y + p)] = v
    elif name == 'corner':
        if orient == 0:
            img[x:x + p, y] = v; img[x, y:y + p] = v
        else:
            img[x:x + p, y + p - 1] = v; img[x, y:y + p] = v
    elif name == 'dot':
        for di in range(-p, p + 1):
            for dj in range(-p, p + 1):
                if di * di + dj * dj <= p * p and 0 <= x + di < s and 0 <= y + dj < s:
                    img[x + di, y + dj] = v
        for k in range(p + 1, p + 4):                       # 3-pixel tick
            if orient == 0: img[x - k, y] = v               # up
            else: img[x, y + k] = v                         # right
    elif name == 'cross':
        for d in range(-p, p + 1):
            if orient == 0:
                if 0 <= x + d < s: img[x + d, y] = v
                if 0 <= y + d < s: img[x, y + d] = v
            else:
                if 0 <= x + d < s and 0 <= y + d < s: img[x + d, y + d] = v
                if 0 <= x + d < s and 0 <= y - d < s: img[x + d, y - d] = v
    elif name == 'ring':
        r_in = max(1, p - 1 - orient)
        for di in range(-p, p + 1):
            for dj in range(-p, p + 1):
                d2 = di * di + dj * dj
                if 0 <= x + di < s and 0 <= y + dj < s and r_in * r_in < d2 <= p * p:
                    img[x + di, y + dj] = v
