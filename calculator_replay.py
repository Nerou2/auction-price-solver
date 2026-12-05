"""Stage snapshots shared by the live calculator and the previous-game viewer."""
import json
import math
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile


TABLE_TITLES=('品质','金红','位置','品类','占格','在售','未知品类')


def covered_space_text(used,capacity):
    return f'预计未揭示占格 0 格　·　已见占格 {used}/{capacity}　·　盘面空位 {capacity-used} 格'


@dataclass(frozen=True)
class Display:
    stage: str
    role: str=''
    caption: str='预计藏品总值'
    amount: str='—'
    evidence: str=''
    cards: tuple=()
    note: str=''
    action: str=''
    space: str=''
    tables: dict|None=None
    entry: int=0
    shop_until: float|None=None
    valuables: tuple=()
    bands: tuple=()
    expectation_label: str=''
    expectation_amount: str=''
    reliability_pct: float|None=None
    reliability_tolerance_pct: int|None=None
    price_delta: str=''
    clue_notice: str=''
    actual_net: int|None=None
    reliability_source: str=''
    accepted_trials: int|None=None

    def at_time(self,now):
        if self.shop_until is None:return self
        seconds=max(0,math.ceil(self.shop_until-now))
        stage=f'{self.stage} · {seconds} 秒'
        if seconds:return replace(self,stage=stage,shop_until=None)
        tables=dict(self.tables or {})
        if '在售' in tables:tables['在售']=(tables['在售'][0],[])
        return replace(self,stage=stage,cards=(),action='',tables=tables,shop_until=None)


def load_replay(path):
    if path is None:return ()
    try:
        data=json.loads(path.read_text(encoding='utf-8'))
        if data['version']!=1 or not isinstance(data['pages'],list):return ()
        pages=[]
        for row in data['pages']:
            if isinstance(row,dict) and row.get('reliability_pct') is not None:
                # The first release recorded the ±20% probability without its tolerance.
                row.setdefault('reliability_tolerance_pct',20)
            page=Display(**row)
            if not all(isinstance(getattr(page,k),str) for k in
                       ('stage','role','caption','amount','evidence','note','action','space','expectation_label','expectation_amount','price_delta','clue_notice')):return ()
            if '线索已补到已知藏品' in page.space and '预计还藏 0 件' in page.evidence:
                first,sep,rest=page.space.partition('\n')
                match=re.fullmatch(r'预计占 (\d+)/(\d+) 格　·　预计空 (\d+) 格　·　线索已补到已知藏品',first)
                if match:
                    used,cap,empty=map(int,match.groups())
                    if used+empty==cap and f'直接已见 {used}/{cap} 格' in page.evidence:
                        row['space']=covered_space_text(used,cap)+sep+rest
            if page.stage=='结算' and 'price_delta' not in row:
                # Older receipts kept the signed difference on the last line of the comparison.
                match=re.search(r'(?m)^(拍前参考值 [\d,]+) · 实价差 ([+-][\d,]+)\Z',page.action)
                if match:
                    row['price_delta']=match[2]
                    row['action']=page.action[:match.start()]+match[1]
            if page.stage=='结算' and 'actual_net' not in row:
                lines=row.get('action','').splitlines()
                for i,line in enumerate(lines):
                    match=re.fullmatch(r'本局实际净收益 ([+-][\d,]+)',line)
                    if match:
                        row['actual_net']=int(match[1].replace(',',''))
                        row['action']='\n'.join(lines[:i]+lines[i+1:])
                        break
            if row.get('actual_net') is not None and type(row['actual_net'])!=int:return ()
            if type(page.entry)!=int:return ()
            if page.reliability_source not in ('','先验估计','相近盘面估计','本盘模拟','线索已确定','等待读取盘面','本盘组合计算中','本盘组合已结算','本盘推演中断'):return ()
            if page.accepted_trials is not None and (type(page.accepted_trials)!=int or page.accepted_trials<0):return ()
            if page.reliability_pct is not None and (
                type(page.reliability_pct) not in (int,float) or not 0<=page.reliability_pct<=100
                or type(page.reliability_tolerance_pct)!=int or not 0<page.reliability_tolerance_pct<=100
            ):return ()
            for name,size in (('cards',3),('valuables',2),('bands',2)):
                values=getattr(page,name)
                if not isinstance(values,(tuple,list)) or any(
                    not isinstance(v,list) or len(v)!=size or not all(isinstance(x,str) for x in v) for v in values
                ):return ()
                row[name]=tuple(map(tuple,values))
            if page.tables is not None:
                if not isinstance(page.tables,dict) or set(page.tables)!=set(TABLE_TITLES):return ()
                for headers,rows in page.tables.values():
                    if not isinstance(headers,list) or len(headers)!=5 or not isinstance(rows,list):return ()
                    if any(not isinstance(r,list) or len(r)!=len(headers) for r in rows):return ()
            pages.append(Display(**dict(row,shop_until=None)))
        return tuple(pages)
    except (OSError,ValueError,KeyError,TypeError):
        return ()


def write_replay(path,pages):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as stream:
            tmp=Path(stream.name)
            json.dump({'version':1,'pages':[asdict(p) for p in pages]},stream,ensure_ascii=False)
        os.replace(tmp,path)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
