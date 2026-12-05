from tkinter import ttk
import ctypes

BG='#171a1c'
PANEL='#22272a'
ROW_ALT='#282d30'
EDGE='#3b4244'
TEXT='#f1f3ed'
MUTED='#b8c0be'
LIME='#e0f778'
INK='#1c2316'
AMBER='#ffd993'
MINT='#9ce0ca'
UI='Microsoft YaHei UI'
NUM='Consolas'
RARITY={'Z':'#ff8b79','S':'#ffd169','A':'#cd9bf5','B':'#80baff','C':'#88d5a2'}
CLUE_COLORS={'首选':LIME,'次选':MINT,'第三':RARITY['B']}


def clue_priority(label):
    return next((rank for rank in CLUE_COLORS if label.endswith(rank)), '')


def dark_caption(window):
    hwnd=ctypes.windll.user32.GetParent(window.winfo_id())
    enabled=ctypes.c_int(1)
    ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd,20,ctypes.byref(enabled),ctypes.sizeof(enabled))


def table_style(parent):
    style=ttk.Style(parent)
    # The native Windows heading ignores background colours. Clam honours the palette.
    if style.theme_use()!='clam':style.theme_use('clam')
    style.configure('HUD.Treeview',background=PANEL,fieldbackground=PANEL,foreground=TEXT,
                    lightcolor=PANEL,darkcolor=PANEL,bordercolor=EDGE,
                    borderwidth=0,relief='flat',font=(NUM,10))
    style.configure('HUD.Treeview.Heading',background=BG,foreground=MUTED,relief='flat',
                    font=(UI,9),padding=(6,3),borderwidth=0)
    style.map('HUD.Treeview.Heading',background=[('active',BG)])
    style.map('HUD.Treeview',background=[('selected','#3d4a39')],foreground=[('selected',TEXT)])
    return style
