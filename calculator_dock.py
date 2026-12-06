"""Hover-to-expand summary on the nearest side of the current Windows work area."""
import ctypes as ct
from ctypes import wintypes as wt
import time
import tkinter as tk

from calculator_backdrop import user32, gdi32
import hud_theme as hud
from live_tables import RedCaseTable


class MonitorInfo(ct.Structure):
    _fields_=[('size',wt.DWORD),('monitor',wt.RECT),('work',wt.RECT),('flags',wt.DWORD)]


user32.MonitorFromWindow.argtypes=[wt.HWND,wt.DWORD]
user32.MonitorFromWindow.restype=wt.HANDLE
user32.GetMonitorInfoW.argtypes=[wt.HANDLE,ct.POINTER(MonitorInfo)]
user32.GetWindowRect.argtypes=[wt.HWND,ct.POINTER(wt.RECT)]
user32.SetWindowRgn.argtypes=[wt.HWND,wt.HRGN,wt.BOOL]
gdi32.CreateRectRgn.argtypes=[ct.c_int]*4
gdi32.CreateRectRgn.restype=wt.HRGN
gdi32.DeleteObject.argtypes=[wt.HANDLE]


def work_area(hwnd):
    info=MonitorInfo(size=ct.sizeof(MonitorInfo))
    monitor=user32.MonitorFromWindow(hwnd,2)
    if monitor and user32.GetMonitorInfoW(monitor,ct.byref(info)):
        return info.work


class EdgeDock:
    def __init__(self,root,backdrop,width):
        self.root=root
        self.backdrop=backdrop
        self.side=''
        self.left_at=None
        self.region=None
        self.content=None
        self.strip=tk.Frame(root,bg=hud.PANEL,padx=8,pady=3)
        title=tk.Frame(self.strip,bg=hud.PANEL)
        title.pack(fill='x')
        self.caption=tk.Label(title,text='期望总值',bg=hud.PANEL,fg=hud.TEXT,font=(hud.UI,9))
        self.caption.pack(side='left')
        self.value=tk.Label(title,bg=hud.PANEL,fg=hud.LIME,font=(hud.NUM,15,'bold'))
        self.value.pack(side='left',padx=(5,0))
        wrap=min(width-24,round(root.winfo_fpixels('2.65i')))
        self.lines=[tk.Label(self.strip,bg=hud.PANEL,font=(hud.UI,9),anchor='w',
                             justify='left',wraplength=wrap,bd=0) for _ in range(3)]
        self.case_table=RedCaseTable(self.strip)
        self.risk=tk.Label(self.strip,bg=hud.PANEL,fg=hud.RARITY['S'],font=(hud.UI,9),
                           anchor='w',justify='left',wraplength=wrap,bd=0)

    def show(self,view,show_clues,settlement_mean):
        amount='—'
        caption='期望总值'
        if view.caption=='已读线索冲突':caption=view.caption
        elif view.caption in ('预计藏品总值 · 期望','盘面分组期望','藏品总值'):
            amount=view.amount
        elif view.caption in ('参考区间中点','格均候选均值'):
            caption=view.caption;amount=view.amount
        elif view.caption in ('本盘快速估值','盘面期望粗估'):
            caption='盘面暂估';amount=view.amount
        elif view.caption.startswith('全箱格均价') or view.reliability_source in ('本盘组合计算中','本盘组合已结算','本盘推演中断'):
            caption='格均候选' if view.caption.startswith('全箱格均价') else '已算总值' if view.accepted_trials else '参考范围'
            amount=view.amount
            if ' / ' in amount or ' ～ ' in amount:
                separator=' / ' if ' / ' in amount else ' ～ '
                parts=amount.replace(',','').split(separator)
                if all(x.isdigit() for x in parts):
                    amount=separator.join(f'{int(x)/10000:.2f}' for x in parts)+' 万'
        elif view.stage=='结算':
            caption=view.caption
            if view.caption=='结算藏品总值':amount=view.amount
            elif settlement_mean is not None:
                amount=f'拍前 {settlement_mean:,}'
        if view.stage=='盘面暂不可读 · 上次估值':caption='上次盘面估值'
        elif view.stage.endswith('沿用已读盘面'):caption='沿用已读盘面'
        if view.bands:
            label,probability=view.bands[0]
            caption+=f'\n{label}　{probability}'
        if view.hit_window and view.reliability_pct is not None:
            timing='拍前' if view.stage=='结算' else '当前'
            caption+=f'\n{timing}命中概率 {view.reliability_pct:.1f}%（±{view.reliability_tolerance_pct}%）'
        if view.stage=='结算' and view.price_delta:
            accuracy=f'{view.accuracy_pct:.1f}%' if view.accuracy_pct is not None else '无法计算'
            caption+='\n结算准确度 '+accuracy
        rows=tuple((name,rank) for name,_,rank in view.cards if hud.clue_priority(rank)) if show_clues else ()
        detail='\n'.join(filter(None,(view.red_info,view.risk_notice)))
        content=caption,amount,rows,detail,view.red_cases,view.stage=='结算'
        if self.content==content:return
        self.content=content
        self.case_table.show(view.red_cases,view.stage=='结算')
        self.caption.configure(text=caption)
        self.value.configure(text=amount)
        if detail:
            self.risk.configure(text=detail)
            self.risk.pack(fill='x',after=self.caption.master)
        else:self.risk.pack_forget()
        for index,line in enumerate(self.lines):
            if index>=len(rows):
                line.pack_forget()
                continue
            name,rank=rows[index]
            line.configure(text=f'{rank}  {name}',fg=hud.CLUE_COLORS[hud.clue_priority(rank)])
            line.pack(fill='x')

    def expand(self):
        self.left_at=None
        if not self.side:return
        hwnd=user32.GetAncestor(self.root.winfo_id(),2)
        work=work_area(hwnd)
        rect=wt.RECT()
        if work and user32.GetWindowRect(hwnd,ct.byref(rect)):
            self.move(hwnd,rect,max(work.left,min(rect.left,work.right-(rect.right-rect.left))),
                      max(work.top,min(rect.top,work.bottom-(rect.bottom-rect.top))))
        user32.SetWindowRgn(hwnd,None,True)
        self.strip.place_forget()
        self.side=''
        self.region=None
        self.backdrop.compact=False
        self.backdrop.sync()

    @staticmethod
    def move(hwnd,rect,x,y):
        if (x,y)!=(rect.left,rect.top):
            # Keep keyboard focus and the existing topmost order while playing.
            user32.SetWindowPos(hwnd,None,x,y,0,0,0x0015)

    def tick(self,enabled,reviewing,now=None,pointer=None):
        if not enabled or reviewing:
            self.expand()
            return
        if not self.root.winfo_viewable() or self.root.state()!='normal':
            self.left_at=None
            return
        hwnd=user32.GetAncestor(self.root.winfo_id(),2)
        rect=wt.RECT()
        if not user32.GetWindowRect(hwnd,ct.byref(rect)):return
        px,py=self.root.winfo_pointerxy() if pointer is None else pointer
        margin=round(self.root.winfo_fpixels('0.12i'))
        if not self.side:
            if (rect.left-margin<=px<rect.right+margin and rect.top-margin<=py<rect.bottom+margin
                    or user32.GetAsyncKeyState(1)&0x8000 or self.root.grab_current()):
                self.left_at=None
                return
            now=time.monotonic() if now is None else now
            if self.left_at is None:self.left_at=now
            if now-self.left_at<1.:return
        work=work_area(hwnd)
        if not work:return
        if not self.side:
            self.side='left' if rect.left-work.left<=work.right-rect.right else 'right'
            self.strip.place(relx=0 if self.side=='left' else 1,y=0,anchor='nw' if self.side=='left' else 'ne')
            self.strip.lift()
            self.root.update_idletasks()
            self.backdrop.compact=True
            self.backdrop.sync()
        x,y=self.strip.winfo_rootx(),self.strip.winfo_rooty()
        w,h=self.strip.winfo_width(),self.strip.winfo_height()
        left,top=x-rect.left,y-rect.top
        region=left,top,left+w,top+h
        # Clip the same native window to the summary. Its title bar and the
        # full panel stop receiving clicks, without activating a second window.
        if region!=self.region:
            clip=gdi32.CreateRectRgn(*region)
            if not clip or not user32.SetWindowRgn(hwnd,clip,True):
                if clip:gdi32.DeleteObject(clip)
                self.expand()
                return
            self.region=region  # Windows owns the applied region.
        edge_x=work.left if self.side=='left' else work.right-w
        edge_y=max(work.top,min(y,work.bottom-h))
        self.move(hwnd,rect,edge_x-left,edge_y-top)
        if edge_x-margin<=px<edge_x+w+margin and edge_y-margin<=py<edge_y+h+margin:
            self.expand()
