"""A translucent backing for the calculator's colour-keyed Tk client area."""
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
from pathlib import Path
from tkinter import ttk

import hud_theme as hud


user32 = ct.WinDLL('user32', use_last_error=True)
gdi32 = ct.WinDLL('gdi32', use_last_error=True)
kernel32 = ct.WinDLL('kernel32', use_last_error=True)
kernel32.GetModuleHandleW.restype = wt.HMODULE
gdi32.CreateSolidBrush.restype = wt.HBRUSH
user32.CreateWindowExW.restype = wt.HWND
user32.CreateWindowExW.argtypes = [wt.DWORD,wt.LPCWSTR,wt.LPCWSTR,wt.DWORD,
    ct.c_int,ct.c_int,ct.c_int,ct.c_int,wt.HWND,wt.HMENU,wt.HINSTANCE,wt.LPVOID]
user32.SetWindowPos.argtypes = [wt.HWND,wt.HWND,ct.c_int,ct.c_int,ct.c_int,ct.c_int,wt.UINT]
user32.SetLayeredWindowAttributes.argtypes = [wt.HWND,wt.COLORREF,wt.BYTE,wt.DWORD]
user32.GetAncestor.argtypes = [wt.HWND,wt.UINT]
user32.GetAncestor.restype = wt.HWND
user32.DestroyWindow.argtypes = [wt.HWND]
user32.ShowWindow.argtypes = [wt.HWND,ct.c_int]


class WindowClass(ct.Structure):
    _fields_ = [('style',wt.UINT),('proc',ct.c_void_p),('class_extra',ct.c_int),('window_extra',ct.c_int),
                ('instance',wt.HINSTANCE),('icon',wt.HICON),('cursor',wt.HANDLE),('brush',wt.HBRUSH),
                ('menu',wt.LPCWSTR),('name',wt.LPCWSTR)]


class CalculatorBackdrop:
    window_class = 'ZZZAuctionCalculatorBackdrop'
    registered = False

    def __init__(self,root,table,preferences=None):
        self.root = root
        self.table = table
        self.hwnd = None
        self.percent = 0
        self.compact=False
        self.preferences = preferences or Path(os.environ['LOCALAPPDATA'])/'拍卖计算器'/'外观.json'
        try:
            data=json.loads(self.preferences.read_bytes())
        except (OSError,ValueError):data={}
        self.settings=data if isinstance(data,dict) else {}
        self.show_recommendations=self.settings.get('show_recommendations') is not False
        self.auto_dock=self.settings.get('auto_dock') is not False
        try:
            self.saved = max(0,min(100,int(self.settings['background_transparency'])))
        except (OSError,KeyError,ValueError,TypeError,OverflowError):
            self.saved = 0
        for event in ('<Configure>','<Map>','<Unmap>','<FocusIn>'):
            root.bind(event,self.sync,add='+')
        root.bind('<Destroy>',self.close,add='+')

    def create(self):
        instance = kernel32.GetModuleHandleW(None)
        if not CalculatorBackdrop.registered:
            wc = WindowClass()
            wc.name = self.window_class
            wc.proc = ct.cast(user32.DefWindowProcW,ct.c_void_p)
            wc.instance = instance
            rgb = bytes.fromhex(hud.BG[1:])
            wc.brush = gdi32.CreateSolidBrush(int.from_bytes(rgb,'little'))
            if not user32.RegisterClassW(ct.byref(wc)):
                raise ct.WinError(ct.get_last_error())
            CalculatorBackdrop.registered = True
        # A click-through, non-activating tool window, initially hidden.
        hwnd = user32.CreateWindowExW(0x080800A0,self.window_class,None,0x80000000,
                                      0,0,0,0,None,None,instance,None)
        if not hwnd:raise ct.WinError(ct.get_last_error())
        return hwnd

    def set(self,value):
        percent = max(0,min(100,round(float(value))))
        if percent==self.percent:return
        if not self.hwnd and 0<percent<100:self.hwnd = self.create()
        if self.hwnd:user32.SetLayeredWindowAttributes(self.hwnd,0,round(255*(100-percent)/100),2)
        if bool(percent)!=bool(self.percent):
            self.root.attributes('-transparentcolor',hud.BG if percent else '')
            style = ttk.Style(self.table)
            base = hud.BG if percent else hud.PANEL
            style.configure('HUD.Treeview',background=base,fieldbackground=base)
            self.table.tag_configure('even',background=base)
            self.table.tag_configure('odd',background=hud.BG if percent else hud.ROW_ALT)
        self.percent = percent
        self.sync()

    def sync(self,event=None):
        if not self.hwnd or event and event.widget!=self.root:return
        if self.compact or self.percent in (0,100) or not self.root.winfo_ismapped() or self.root.state()=='iconic':
            user32.ShowWindow(self.hwnd,0)
            return
        # Insert immediately behind the Tk frame. The native title bar, glyphs
        # and controls belong to Tk and retain their original opacity.
        top = user32.GetAncestor(self.root.winfo_id(),2)
        user32.SetWindowPos(self.hwnd,top,self.root.winfo_rootx(),self.root.winfo_rooty(),
                            self.root.winfo_width(),self.root.winfo_height(),0x0050)

    def save(self,*_):
        if (self.percent==self.saved and self.settings.get('show_recommendations',True)==self.show_recommendations
                and self.settings.get('auto_dock',True)==self.auto_dock):return
        try:
            self.preferences.parent.mkdir(parents=True,exist_ok=True)
            pending = self.preferences.with_suffix('.tmp')
            data=dict(self.settings,background_transparency=self.percent,show_recommendations=self.show_recommendations,
                      auto_dock=self.auto_dock)
            pending.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
            pending.replace(self.preferences)
            self.saved = self.percent
            self.settings = data
        except OSError:
            pass

    def close(self,event):
        if event.widget!=self.root:return
        self.save()
        if self.hwnd:
            user32.DestroyWindow(self.hwnd)
            self.hwnd = None
