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
def build_exe(scripts,name):
    return EXE(pyz,scripts,files(a.binaries),files(a.datas),[],name=name,console=False,upx=False)

exe=build_exe(a.scripts,'拍卖计算器')
compat_hook=('compat_capture',str(Path(SPECPATH)/'compat_capture.py'),'PYSOURCE')
compat=build_exe([*a.scripts[:-1],compat_hook,a.scripts[-1]],'拍卖计算器-兼容版')
