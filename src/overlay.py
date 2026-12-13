# Side panels for the 3840x2160 master (4:3 picture 2880x2160 centred; panels live in the 480 px black bars).
# usage: python overlay.py label.png                                  -> static RGBA layer (left legend, right headings)
#        python overlay.py --readouts telemetry.json out.rgba [f0 f1]  -> raw RGBA frames (RW x RH) of the live readouts
import sys, json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, BAR = 3840, 2160, 480
FD = os.environ.get('FONT_DIR', '/System/Library/Fonts')
FT = os.path.join(FD, 'Hiragino Sans GB.ttc')
NOTO = '/usr/share/fonts/opentype/noto/NotoSansCJK-{}.ttc'


def F(s, b=1):
    if os.path.exists(FT):
        return ImageFont.truetype(FT, s, index=b)
    return ImageFont.truetype(NOTO.format('Bold' if b else 'Regular'), s, index=2)   # SC face
WH = (238, 238, 238, 255)
GR = (160, 166, 178, 255)
BL = (110, 190, 255, 255)       # Cherenkov blue (close to the rendered hue)
CY = (150, 225, 255, 255)
YE = (255, 214, 120, 255)
RD = (255, 130, 110, 255)
RX = W - BAR + 34               # right panel text x
RY = 860                       # top of the live readout block (panel y)
RW, RH = BAR, H - RY


def static(out):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = 34

    def line(y, text, font, fill, gap=16):
        d.text((x, y), text, font=font, fill=fill)
        return y + font.size + gap

    y = 70
    y = line(y, 'U-235', F(100), BL, 8)
    y = line(y, '蒙特卡洛', F(70), WH, 8)
    y = line(y, '中子输运', F(70), WH)
    y += 50
    y = line(y, '黑色剪影区', F(60), WH, 10)
    y = line(y, '= 吸收区', F(50, 0), GR, 6)
    y = line(y, '燃料 + 2% 碳化硼', F(44, 0), GR)
    y += 40
    y = line(y, '蓝光 = 切伦科夫', F(56), CY, 8)
    y = line(y, '辐射，强度取决于', F(44, 0), GR, 6)
    y = line(y, '裂变率分布', F(44, 0), GR)
    y += 50
    y = line(y, '裂变中子在水中慢化', F(46, 0), WH, 8)
    y = line(y, '↓', F(44, 0), GR, 6)
    y = line(y, '热中子诱发', F(46, 0), WH, 8)
    y = line(y, 'U-235 裂变', F(46, 0), WH, 8)
    y = line(y, '↓', F(44, 0), GR, 6)
    y = line(y, 'γ 射线经康普顿', F(46, 0), WH, 8)
    y = line(y, '散射产生高速电子', F(46, 0), WH, 8)
    y = line(y, '（快于水中光速 c/n）', F(38, 0), GR, 6)
    y = line(y, '↓', F(44, 0), GR, 6)
    y = line(y, '切伦科夫辐射', F(60), BL)
    for i, t in enumerate(('数值模拟', '8 群二维中子输运', '5% 浓缩 UO2 + 轻水', '截面 ENDF/B-VIII.0', '堆芯 2.4 m × 1.8 m',
                           '仿真时间 1 帧 = 1/30 s', '自动曝光（1 s 均值）')):
        d.text((x, H - 380 + 50 * i), t, font=F(34, 0), fill=GR)

    # right panel headings
    x = RX
    y = 70
    d.text((x, y), '临界控制', font=F(60), fill=WH); y += 100
    d.text((x, y), '有效增殖因数', font=F(48, 0), fill=GR); y += 64
    d.text((x, y), 'k_eff', font=F(72), fill=YE); y += 104
    d.text((x, y), 'k_eff = 1：', font=F(44, 0), fill=GR); y += 58
    d.text((x, y), '链式裂变自持', font=F(44, 0), fill=GR); y += 80
    d.text((x, y), '均匀调节吸收体', font=F(46, 0), fill=WH); y += 62
    d.text((x, y), '浓度自动增减', font=F(46, 0), fill=WH); y += 62
    d.text((x, y), '将 k_eff 维持', font=F(46, 0), fill=WH); y += 62
    d.text((x, y), '在 1.00 附近', font=F(46, 0), fill=WH); y += 62
    im.save(out)


def readouts(tele_path, out, f0=None, f1=None):
    tele = json.load(open(tele_path))
    if f0 is not None:
        tele = [t for t in tele if f0 <= t['f'] < f1]
    fb, fm, fs = F(84), F(52), F(40, 0)
    ks = np.array([t['k_dyn'] for t in tele])
    with open(out, 'wb') as fo:
        for i, r in enumerate(tele):
            im = Image.new('RGBA', (RW, RH), (0, 0, 0, 255))
            d = ImageDraw.Draw(im)
            x, y = 34, 0
            d.text((x, y), 'k_eff（瞬时）', font=fs, fill=GR); y += 52
            d.text((x, y), f"{r['k_dyn']:.4f}", font=fb, fill=YE); y += 116
            # k_eff trace, last 10 s, band 0.99 .. 1.01
            gx0, gx1, gy0, gy1 = x, RW - 30, y, y + 190
            d.rectangle([gx0, gy0, gx1, gy1], outline=(80, 80, 90, 255), width=2)
            yc = (gy0 + gy1) / 2
            d.line([(gx0, yc), (gx1, yc)], fill=(90, 90, 100, 255), width=1)
            seg = ks[max(0, i - 299):i + 1]
            if len(seg) > 1:
                xx = np.linspace(gx1 - (gx1 - gx0) * (len(seg) - 1) / 299, gx1, len(seg))
                yy = yc - np.clip(seg - 1, -0.01, 0.01) / 0.01 * (gy1 - gy0) / 2
                d.line(list(zip(xx.tolist(), yy.tolist())), fill=YE, width=4)
            d.text((gx0 + 6, gy0 + 2), '1.01', font=F(28, 0), fill=GR)
            d.text((gx0 + 6, gy1 - 34), '0.99', font=F(28, 0), fill=GR)
            y = gy1 + 8
            d.text((x, y), '近 10 秒', font=F(30, 0), fill=GR); y += 64
            d.text((x, y), '调节吸收体 B4C 当量', font=F(36, 0), fill=GR); y += 52
            d.text((x, y), f"{r['ctrl_permil']:.2f} ‰", font=fm, fill=WH); y += 80
            d.text((x, y), '热功率 / 额定', font=fs, fill=GR); y += 52
            pp = r['P_rel'] * 100
            d.text((x, y), (f"{pp:.0f} %" if pp >= 10 else f"{pp:.2g} %" if pp >= 1e-3 else f"{pp:.1e} %"), font=fm, fill=WH); y += 80
            d.text((x, y), '热中子通量 (峰值)', font=fs, fill=GR); y += 52
            e = math.floor(math.log10(max(r['phi_th_max'], 1)))
            d.text((x, y), f"{r['phi_th_max'] / 10 ** e:.1f}×10^{e}", font=fm, fill=CY); y += 66
            d.text((x, y), '/(cm^2·s)', font=F(36, 0), fill=GR); y += 70
            d.text((x, y), f"帧 {r['f']}", font=F(36, 0), fill=GR)
            fo.write(im.tobytes())
    print(len(tele), 'readout frames')


if __name__ == '__main__':
    if sys.argv[1] == '--readouts':
        a = sys.argv[2:]
        readouts(a[0], a[1], *(int(v) for v in a[2:4])) if len(a) >= 4 else readouts(a[0], a[1])
    else:
        static(sys.argv[1])
