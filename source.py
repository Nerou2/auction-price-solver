import ctypes as ct
from ctypes import wintypes as wt
import threading
import time
import os
from windows_capture import WindowsCapture
from vision import normalize

u,k=ct.windll.user32,ct.windll.kernel32
k.OpenProcess.argtypes=[wt.DWORD,wt.BOOL,wt.DWORD];k.OpenProcess.restype=wt.HANDLE
k.QueryFullProcessImageNameW.argtypes=[wt.HANDLE,wt.DWORD,wt.LPWSTR,ct.POINTER(wt.DWORD)]
k.CloseHandle.argtypes=[wt.HANDLE]
def find_game():
    found=[]
    cbtype=ct.WINFUNCTYPE(wt.BOOL,wt.HWND,wt.LPARAM)
    @cbtype
    def visit(hwnd,_):
        if not u.IsWindowVisible(hwnd):return True
        name=ct.create_unicode_buffer(200);u.GetWindowTextW(hwnd,name,200)
        if name.value.strip().lower() not in ('绝区零','絕區零','zenless zone zero','ゼンレスゾーンゼロ'):return True
        pid=wt.DWORD();u.GetWindowThreadProcessId(hwnd,ct.byref(pid))
        h=k.OpenProcess(0x1000,False,pid)
        if h:
            path=ct.create_unicode_buffer(2048);size=wt.DWORD(len(path))
            try:
                if k.QueryFullProcessImageNameW(h,0,path,ct.byref(size)) and os.path.basename(path.value).lower() in ('zenlesszonezero.exe','zenlesszonezerobeta.exe'):
                    found.append(hwnd);return False
            finally:k.CloseHandle(h)
        return True
    u.EnumWindows(visit,0)
    return found[0] if found else None

def client_frame(hwnd,frame):
    height,width=frame.shape[:2]
    client=wt.RECT();origin=wt.POINT(0,0)
    if not u.GetClientRect(hwnd,ct.byref(client)) or not u.ClientToScreen(hwnd,ct.byref(origin)):return None
    if (width,height)==(client.right,client.bottom):return frame
    # Capture reports DWM's visible frame on Windows 11. Some compositors
    # include the invisible resize border and use GetWindowRect instead.
    visible=wt.RECT();outer=wt.RECT()
    ct.windll.dwmapi.DwmGetWindowAttribute(hwnd,9,ct.byref(visible),ct.sizeof(visible))
    u.GetWindowRect(hwnd,ct.byref(outer))
    for bounds in (visible,outer):
        if abs(bounds.right-bounds.left-width)>2 or abs(bounds.bottom-bounds.top-height)>2:continue
        x,y=origin.x-bounds.left,origin.y-bounds.top
        if 0<=x<x+client.right<=width and 0<=y<y+client.bottom<=height:
            return frame[y:y+client.bottom,x:x+client.right]
    return None

class GameSource:
    def __init__(self,minimum_update_interval=110):
        self.minimum_update_interval=minimum_update_interval
        self.sample_period=0.
        self._capture_options = dict(cursor_capture=False, draw_border=False,
                                     minimum_update_interval=minimum_update_interval)
        if os.environ.get('AUCTION_CAPTURE_SYSTEM_DEFAULTS')=='1':
            self._capture_options=dict.fromkeys(self._capture_options)
        self.control=None;self.window=None;self.latest=None;self.stamp=0;self.lock=threading.Lock();self.generation=0
    def set_sample_period(self,seconds):
        if seconds==self.sample_period:return
        self.sample_period=seconds
        if self._capture_options['minimum_update_interval'] is not None:
            self._capture_options['minimum_update_interval']=max(self.minimum_update_interval,round(seconds*1000))
            self.close()

    def attach(self,hwnd):
        self.close()
        unsupported_options = {
            'toggling the capture border is not supported': 'draw_border',
            'toggling cursor capture is not supported': 'cursor_capture',
            'setting a minimum update interval is not supported': 'minimum_update_interval',
        }
        while True:
            self.window = hwnd
            try:
                self.control = self._start_capture(hwnd)
                return
            except Exception as error:
                self.close()
                message = str(error).lower()
                option = next((key for text, key in unsupported_options.items() if text in message), None)
                if option is None or self._capture_options[option] is None:
                    raise
                # None leaves this setting to Windows. Remember it across reconnects.
                self._capture_options[option] = None

    def _start_capture(self,hwnd):
        generation=self.generation
        cap=WindowsCapture(window_hwnd=hwnd, **self._capture_options)
        @cap.event
        def on_frame_arrived(frame,control):
            now=time.monotonic()
            if generation!=self.generation or now-self.stamp<self.sample_period*.95:return
            client=client_frame(hwnd,frame.frame_buffer)
            if client is None or min(client.shape[:2])<180:return
            image=normalize(client)
            with self.lock:
                if generation==self.generation:self.latest=image;self.stamp=time.monotonic()
        @cap.event
        def on_closed():
            if generation==self.generation:self.window=None
        return cap.start_free_threaded()
    def read(self):
        with self.lock:return self.latest,self.stamp
    def close(self):
        self.generation+=1
        if self.control:
            try:self.control.stop()
            except Exception:pass
        self.control=None;self.window=None
        with self.lock:self.latest=None;self.stamp=0
