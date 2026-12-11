#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""团子表情包二期处理脚本（HALL-26）。

在 HALL-19 程序化矢量母版（512×512 透明底 PNG）的基础上做三件事：

1. 手绘质感 pass：边缘有机抖动（低频噪声位移）+ 纸纹颗粒 + 温润明暗
   （左上柔光 / 右下暖影）+ 描边墨色深浅调制。噪声幅度刻意压低，
   保证 `docs/character_bible.md` 第九节配色速查表的识别锚点
   （#F5A85C / #E0813C / #FFF4E3 / #2B4C7E / #FFD166 / #E8A33D）不被偏移。
2. 平台导出：微信 240 / Telegram 512 / 飞书 240，并修正第 16 张
   文件名笔误（tuanzi_16_baoifa.png → tuanzi_16_baofa.png）。
3. 动效：7 款核心表情（01/03/04/05/06/16/17）渲染透明底循环动画，
   输出 GIF 240×240（微信/飞书）与 APNG 512×512（全 alpha 高质）。
4. 总览拼图重绘（4×5 网格，Hiragino Sans GB）。

用法：
    python3 process_stickers_v3.py --src <512 源图目录> [--only 01,04] [--no-texture]

幂等性：质感 pass 只应作用于未加质感的源图。重跑导出时请
`--src assets/stickers --no-texture`（母版已含质感）。
"""

import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

MASTER_DIR = os.path.join(HERE)                      # assets/stickers/（512 母版）
PLATFORM_DIR = os.path.join(REPO, "assets", "stickers_png")
ANIM_DIR = os.path.join(REPO, "assets", "stickers_animated")
GIF_DIR = os.path.join(ANIM_DIR, "gif")
APNG_DIR = os.path.join(ANIM_DIR, "apng")

# 第 16 张文件名笔误修正：笔误名 -> 正确名
RENAMES = {"tuanzi_16_baoifa.png": "tuanzi_16_baofa.png"}

SLUGS = {
    "01": "moyu", "02": "zuozuo", "03": "youjiaban", "04": "shougong",
    "05": "ganbei", "06": "haomeng", "07": "quancheng", "08": "wenzhu",
    "09": "yikou", "10": "heianquan", "11": "dupi", "12": "keyide",
    "13": "mobanche", "14": "shoudian", "15": "buyongxie", "16": "baofa",
    "17": "shengqi", "18": "shuijiao", "19": "tuirenguan", "20": "dengshei",
}
CAPTIONS = {
    "01": "合法摸鱼", "02": "过来坐坐", "03": "又加班？！", "04": "搞定收工！",
    "05": "辛苦啦，干杯！", "06": "好梦不催", "07": "星光全城第一", "08": "都稳住了！",
    "09": "就吃一口", "10": "黑眼圈警告", "11": "肚皮免费出租", "12": "你可以的！",
    "13": "末班车来了？", "14": "本猫在守店", "15": "不用谢啦…", "16": "星光大爆发！",
    "17": "本猫生气了", "18": "睡他三天三夜", "19": "今日特推", "20": "等谁来接",
}
ANIM_IDS = ["01", "03", "04", "05", "06", "16", "17"]

FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def out_name(num, ext=".png"):
    """正确命名（含 #16 笔误修正）。"""
    return f"tuanzi_{num}_{SLUGS[num]}{ext}"


LEGACY_NAMES = {"16": "tuanzi_16_baoifa.png"}  # HALL-19 笔误旧名


def src_name_for(num, names):
    """在源目录中找到该编号对应的文件（兼容笔误旧名）。"""
    for cand in (out_name(num), LEGACY_NAMES.get(num)):
        if cand and cand in names:
            return cand
    return out_name(num)


# ---------------------------------------------------------------- 质感 pass

def smooth_noise(h, w, rng, cells, amp):
    """cells×cells 控制点的平滑值噪声，范围约 ±amp（rng 为 numpy Generator）。"""
    g = (rng.random((cells + 1, cells + 1)).astype(np.float32) * 2 - 1) * 127 + 128
    im = Image.fromarray(g.astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return (np.asarray(im, dtype=np.float32) - 128) / 127.0 * amp


def bilinear_warp(img, dx, dy):
    """对 RGBA 浮点图做 (dx, dy) 双线性位移场采样。"""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sy = np.clip(yy + dy, 0, h - 1.001)
    sx = np.clip(xx + dx, 0, w - 1.001)
    y0 = np.clip(sy.astype(np.int32), 0, h - 2)
    x0 = np.clip(sx.astype(np.int32), 0, w - 2)
    fy = (sy - y0)[..., None]
    fx = (sx - x0)[..., None]
    return (img[y0, x0] * (1 - fy) * (1 - fx) + img[y0 + 1, x0] * fy * (1 - fx)
            + img[y0, x0 + 1] * (1 - fy) * fx + img[y0 + 1, x0 + 1] * fy * fx)


def texture_pass(rgba_u8, rng):
    """手绘质感：边缘抖动 + 纸纹 + 暖光 + 墨色调制。返回 RGBA uint8。"""
    src = rgba_u8.astype(np.float32)
    h, w = src.shape[:2]
    alpha = src[..., 3] / 255.0

    # 1) 低频位移场：让轮廓带手绘的不规则抖动（±2px @512）
    dx = smooth_noise(h, w, rng, 9, 2.0)
    dy = smooth_noise(h, w, rng, 9, 2.0)
    img = bilinear_warp(src, dx, dy)
    alpha = img[..., 3] / 255.0
    rgb = img[..., :3]

    # 2) 纸纹：细颗粒 + 低频云状斑驳，仅作用于不透明区
    grain = rng.standard_normal((h, w)).astype(np.float32) * 2.0
    mottle = smooth_noise(h, w, rng, 42, 1.4)
    mask = (alpha > 0.02).astype(np.float32)
    rgb += ((grain + mottle) * mask)[..., None]

    # 3) 温润明暗：左上柔光、右下略暖暗（±3.5%，不移动色相锚点）
    yn = np.linspace(0, 1, h)[:, None]
    xn = np.linspace(0, 1, w)[None, :]
    light = 1 - (0.55 * yn + 0.45 * xn)          # 0..1，左上亮
    shade = (light - 0.5) * 0.07
    rgb *= (1 + shade * mask)[..., None]
    warm = np.clip(0.5 - light, 0, 1) * 2 * mask  # 右下暖影补偿
    rgb[..., 0] += 3.0 * warm
    rgb[..., 2] -= 2.5 * warm

    # 4) 描边墨色深浅调制：深色描边像素带笔压变化
    lum = rgb.mean(axis=-1)
    ink = (lum < 115) & (alpha > 0.5)
    ink_n = smooth_noise(h, w, rng, 36, 0.09)
    rgb[ink] *= (1 + ink_n[ink, None])

    out = np.concatenate([np.clip(rgb, 0, 255), img[..., 3:4]], axis=-1)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 动效

def glow_layer(size, amp, color=(255, 209, 102), cx=0.5, cy=0.58, radius=0.46):
    h, w = size[1], size[0]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx / w - cx) ** 2 + ((yy / h - cy) * (h / w)) ** 2)) / radius
    g = np.clip(1 - d, 0, 1) ** 2 * amp * 255
    layer = np.zeros((h, w, 4), np.uint8)
    layer[..., 0], layer[..., 1], layer[..., 2] = color
    layer[..., 3] = g.astype(np.uint8)
    return Image.fromarray(layer, "RGBA")


def draw_star(layer, cx, cy, r, alpha, color=(255, 209, 102)):
    """四角星闪，2× 超采样抗锯齿。"""
    alpha = max(0.0, min(1.0, alpha))
    if alpha <= 0.01:
        return
    s = 2
    tmp = Image.new("RGBA", (layer.width * s, layer.height * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    x, y, rr = cx * s, cy * s, r * s
    inner = rr * 0.34
    pts = []
    for i in range(8):
        ang = math.pi / 2 * i - math.pi / 2
        rad = rr if i % 2 == 0 else inner
        pts.append((x + rad * math.cos(ang), y + rad * math.sin(ang)))
    d.polygon(pts, fill=color + (int(alpha * 255),))
    layer.alpha_composite(tmp.resize(layer.size, Image.LANCZOS))


def frame_params(num):
    """8 帧关键帧：dy/dx 位移、sx/sy 压扁拉伸、rot 摆角、glow 光晕、stars 星闪。"""
    N = 8
    base = [dict(dy=0, dx=0, sx=1, sy=1, rot=0, glow=0.0, stars=[]) for _ in range(N)]
    if num == "01":  # 打盹呼吸起伏（逐帧取值互异，避免编码器去重）
        dy = [0, 1, 2, 2.8, 3, 2.4, 1.2, 0.3]
        for i in range(N):
            base[i].update(dy=dy[i], rot=dy[i] * 0.18)
    elif num == "03":  # 震惊颤动
        dx = [0, 2.5, -2.5, 2.5, -2.5, 2, -2, 0]
        sy = [1, 1.02, 1.0, 1.02, 1.0, 1.01, 1.0, 1]
        for i in range(N):
            base[i].update(dx=dx[i], sy=sy[i])
    elif num == "04":  # 庆祝跳起 + 落地压扁 + 星闪
        dy = [0, -5, -10, -12, -8, -3, 0, 0]
        sq = {6: (1.05, 0.94), 7: (1.02, 0.98)}
        star_a = [0, 0.4, 0.9, 1.0, 0.8, 0.3, 0, 0]
        for i in range(N):
            sx, sy = sq.get(i, (1, 1))
            base[i].update(dy=dy[i], sx=sx, sy=sy, glow=0.10 + 0.06 * star_a[i],
                           stars=[(118, 112, 15, star_a[i]), (392, 98, 12, star_a[(i + 3) % N]),
                                  (352, 152, 9, star_a[(i + 5) % N])])
    elif num == "05":  # 举杯轻晃 + 暖光呼吸
        rot = [-1.6, -0.9, 0, 0.9, 1.6, 0.9, 0, -0.9]
        glow = [0.08, 0.12, 0.16, 0.20, 0.22, 0.20, 0.16, 0.12]
        for i in range(N):
            base[i].update(rot=rot[i], glow=glow[i],
                           stars=[(196, 300, 8, glow[i] * 3), (316, 296, 7, glow[(i + 4) % N] * 3)])
    elif num == "06":  # 困倦呼吸 + 轻倾（逐帧取值互异）
        dy = [0, 0.8, 1.6, 2.2, 2.4, 1.8, 0.9, 0.2]
        for i in range(N):
            base[i].update(dy=dy[i], rot=dy[i] * 0.3)
    elif num == "16":  # 星光大爆发：跳 + 六芒星闪 + 光晕脉冲
        dy = [0, -4, -9, -11, -7, -2, 0, 0]
        glow = [0.14, 0.20, 0.28, 0.32, 0.28, 0.20, 0.14, 0.12]
        stars = [(100, 122, 15), (408, 108, 13), (78, 298, 11), (430, 288, 12),
                 (152, 58, 10), (356, 50, 11)]
        for i in range(N):
            base[i].update(dy=dy[i], glow=glow[i],
                           stars=[(x, y, r, 0.5 + 0.5 * math.sin(2 * math.pi * (i / N + k / 6)))
                                  for k, (x, y, r) in enumerate(stars)])
    elif num == "17":  # 生气颤抖
        dx = [0, 2, -2, 2, -2, 2, -2, 0]
        for i in range(N):
            base[i].update(dx=dx[i], rot=dx[i] * 0.35)
    return base


def render_frame(base, p):
    im = base
    if p["sx"] != 1 or p["sy"] != 1:
        w, h = im.size
        im = im.resize((max(1, round(w * p["sx"])), max(1, round(h * p["sy"]))), Image.LANCZOS)
    if p["rot"]:
        im = im.rotate(p["rot"], resample=Image.BICUBIC, expand=False,
                       center=(im.width / 2, im.height / 2))
    canvas = Image.new("RGBA", base.size, (0, 0, 0, 0))
    canvas.paste(im, ((base.width - im.width) // 2, (base.height - im.height) // 2), im)
    # 亚像素平移：避免取整后相邻帧字节相同被 GIF/APNG 编码器去重
    if p["dx"] or p["dy"]:
        canvas = canvas.transform(base.size, Image.AFFINE,
                                  (1, 0, -p["dx"], 0, 1, -p["dy"]), resample=Image.BICUBIC)
    if p["glow"] > 0:
        canvas = Image.alpha_composite(glow_layer(base.size, p["glow"]), canvas)
    for (x, y, r, a) in p["stars"]:
        draw_star(canvas, x, y, r, a)
    return canvas


# ---------------------------------------------------------------- GIF / APNG

def to_gif_frame(im, palette_ref):
    """RGBA → P（GIF 单色透明索引 255），统一调色板避免帧间闪色。"""
    alpha = im.getchannel("A")
    if palette_ref is None:
        p = im.convert("RGB").quantize(colors=255, method=Image.MEDIANCUT,
                                      dither=Image.Dither.NONE)
        palette_ref = p
    else:
        p = im.convert("RGB").quantize(palette=palette_ref, dither=Image.Dither.NONE)
    mask = alpha.point(lambda a: 255 if a <= 128 else 0)
    p.paste(255, mask)
    return p


def save_apng(frames512, path):
    frames512[0].save(path, format="PNG", save_all=True, append_images=frames512[1:],
                      duration=100, loop=0, compress_level=9)


# ---------------------------------------------------------------- 拼图

def load_font(size, bold=True):
    for idx in ((1, 0) if bold else (0, 1)):
        try:
            return ImageFont.truetype(FONT_PATH, size, index=idx)
        except OSError:
            continue
    return ImageFont.load_default()


def make_contact_sheet(masters):
    W, H = 1124, 1732
    bg = (255, 248, 238)
    sheet = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(sheet)
    f_title = load_font(56)
    f_sub = load_font(30, bold=False)
    f_num = load_font(26, bold=False)
    d.text((W / 2, 62), "团子 · 星光便利店 表情包总览", font=f_title,
           fill=(122, 78, 46), anchor="mm")
    d.text((W / 2, 118), "20 款 · 透明底 · 手绘质感 v3 · 微信 240 / Telegram 512 / 飞书 240",
           font=f_sub, fill=(160, 122, 90), anchor="mm")
    cols, cell_w, top = 4, W // 4, 160
    cell_h = (H - top - 20) // 5
    for i, num in enumerate(sorted(masters)):
        r, c = divmod(i, cols)
        cx = c * cell_w + cell_w // 2
        cy = top + r * cell_h
        im = masters[num].resize((240, 240), Image.LANCZOS)
        sheet.paste(im, (cx - 120, cy + 8), im)
        # 彩色文案已烘焙在贴图底部，这里只补灰色索引行（与 v2 拼图布局一致）
        d.text((cx, cy + 278), f"{num} {CAPTIONS[num]}", font=f_num,
               fill=(150, 117, 90), anchor="mm")
    return sheet


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="512 源图目录")
    ap.add_argument("--only", default="", help="仅处理指定编号，逗号分隔")
    ap.add_argument("--no-texture", action="store_true", help="跳过质感 pass")
    ap.add_argument("--no-anim", action="store_true")
    ap.add_argument("--no-sheet", action="store_true")
    args = ap.parse_args()

    np_rng = np.random.default_rng(20261211)

    only = set(x.strip() for x in args.only.split(",") if x.strip())
    names = os.listdir(args.src)
    os.makedirs(MASTER_DIR, exist_ok=True)
    for sub in (GIF_DIR, APNG_DIR,
                os.path.join(PLATFORM_DIR, "wechat"),
                os.path.join(PLATFORM_DIR, "telegram"),
                os.path.join(PLATFORM_DIR, "feishu")):
        os.makedirs(sub, exist_ok=True)

    masters = {}
    for num in sorted(SLUGS):
        if only and num not in only:
            continue
        src_file = src_name_for(num, names)
        src_path = os.path.join(args.src, src_file)
        im = Image.open(src_path).convert("RGBA")
        if im.size != (512, 512):
            im = im.resize((512, 512), Image.LANCZOS)
        if args.no_texture:
            textured = np.asarray(im)
        else:
            textured = texture_pass(np.asarray(im), np_rng)
        master = Image.fromarray(textured, "RGBA")
        masters[num] = master
        master.save(os.path.join(MASTER_DIR, out_name(num)))

        # 平台导出
        master.save(os.path.join(PLATFORM_DIR, "telegram", out_name(num)))
        for plat in ("wechat", "feishu"):
            master.resize((240, 240), Image.LANCZOS).save(
                os.path.join(PLATFORM_DIR, plat, out_name(num)))
        print(f"[static] {num} {src_file} -> {out_name(num)}")

    # 动效
    if not args.no_anim:
        for num in ANIM_IDS:
            if only and num not in only:
                continue
            if num not in masters:
                mpath = os.path.join(MASTER_DIR, out_name(num))
                if not os.path.exists(mpath):
                    continue
                masters[num] = Image.open(mpath).convert("RGBA")
            base = masters[num]
            params = frame_params(num)
            frames512 = [render_frame(base, p) for p in params]
            frames240 = [f.resize((240, 240), Image.LANCZOS) for f in frames512]
            slug = out_name(num)
            save_apng(frames512, os.path.join(APNG_DIR, slug.replace(".png", "") + ".png"))
            # GIF：统一调色板
            ref = to_gif_frame(frames240[0], None)
            gif_frames = [ref] + [to_gif_frame(f, ref) for f in frames240[1:]]
            gif_frames[0].save(os.path.join(GIF_DIR, slug.replace(".png", "") + ".gif"),
                               save_all=True, append_images=gif_frames[1:],
                               duration=100, loop=0, transparency=255, disposal=2)
            print(f"[anim] {num} -> {slug} gif+apng ({len(frames512)} frames)")

    # 拼图
    if not args.no_sheet and not only:
        sheet = make_contact_sheet(masters)
        sheet.save(os.path.join(REPO, "assets", "contact_sheet.png"))
        doc_sheet = os.path.join(REPO, "assets", "docs", "contact_sheet.png")
        if os.path.isdir(os.path.dirname(doc_sheet)):
            sheet.save(doc_sheet)
        print("[sheet] contact_sheet.png regenerated")


if __name__ == "__main__":
    main()