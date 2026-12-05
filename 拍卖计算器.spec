# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

assets=('evidence.npz','templates.npz','reader.onnx','gold-icons.npz',
        'auction-data-3.4.json','role-picker.png','calculator-model.npz','calculator-50000.npz','calculator-100000.npz','calculator-100000-low-gold.npz',
        'clue-order-0.npz','clue-order-50000.npz','clue-order-100000.npz')
a=Analysis(['auction_calculator.py'],
    datas=[(str(Path(SPECPATH)/n),'.') for n in assets],
    excludes=['matplotlib','scipy','PIL','rapidocr_onnxruntime','quickjs'])
def files(rows):
    return [r for r in rows if not Path(r[0]).name.lower().startswith('opencv_videoio_ffmpeg')]
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,files(a.binaries),files(a.datas),[],name='拍卖计算器',console=False,upx=False)
