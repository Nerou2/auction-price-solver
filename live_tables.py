from tkinter import ttk, font
import tkinter as tk
from advice import CATS, GRADES
from grade_forecast import short_clue
from clue_prices import public_order
from clue_rules import personal_price, personal_exhausted
import hud_theme as hud


def amount(value):
    if value is None:return '—'
    return f'{float(value):,.2f}'.rstrip('0').rstrip('.')


def span(low,high):
    return amount(low) if float(low)==float(high) else f'{amount(low)}–{amount(high)}'


def count_text(values):
    if len(values)==1:return str(values[0])
    gaps={b-a for a,b in zip(values,values[1:])}
    if gaps=={1}:return span(values[0],values[-1])
    if len(values)>4 and len(gaps)==1:
        if gaps=={2}:return span(values[0],values[-1])+('（奇数）' if values[0]%2 else '（偶数）')
        return f'{values[0]}、{values[1]}、…、{values[-1]}'
    return '、'.join(map(str,values))

def live_tables(marks,stats,bounds,offers,quotes,clues,group_counts=None,stage=None,estimated_counts=False):
    facts={(s['scope'],s['kind']):s for s in stats}
    def metric(scope,kind):
        fact=facts.get((scope,kind))
        if fact:return span(fact['value'],fact.get('upper',fact['value']))
        return '—'
    def totals(scope):
        count,price=metric(scope,'件数'),metric(scope,'总价')
        if scope in bounds:
            lo,hi,low,high=bounds[scope]
            if count=='—':
                options=(group_counts or {}).get(scope)
                count=count_text(options) if options else span(lo,hi)
                if estimated_counts:count='约'+count
            if price=='—' and (low==high or (scope,'单件均价') in facts):
                price=span(low,high)
                if estimated_counts and (scope,'件数') not in facts:price='约'+price
        return count,price
    tables={}
    for title,key,scopes in [('品质','q',reversed(GRADES)),('品类','cat',CATS)]:
        rows=[]
        for scope in scopes:
            count,price=totals(scope)
            mean=metric(scope,'单件均价')
            if mean=='—' and count.isdigit() and int(count)>0:
                total=facts.get((scope,'总价'))
                if total and 'upper' not in total:mean=amount(float(total['value'])/int(count))
            rows.append((scope,sum(m.get(key)==scope for m in marks),count,mean,price))
        unknown=sum(not m.get(key) for m in marks)
        if unknown:rows.append(('待识别',unknown,'—','—','—'))
        tables[title]=((title,'已见','件数范围','单件均价','组内总价'),rows)
    means=[]
    for s in stats:
        if s['kind'] not in ('单件均价','每格均价'):continue
        scope,kind=s['scope'],s['kind']
        count,price=totals(scope)
        means.append((scope,'每件' if kind=='单件均价' else '每格',metric(scope,kind),
                      count+' 件' if kind=='单件均价' and count!='—' else metric(scope,'占格')+' 格' if kind=='每格均价' and (scope,'占格') in facts else '—',price))
    tables['均价']=(('范围','单位','均价','件 / 格数','组内总价'),means)
    market=[]
    quotes_by_slot={q['slot']:q for q in quotes}
    for o in offers:
        q=quotes_by_slot.get(o['slot'],{})
        text=clues.get(o.get('id'))
        status='已购' if o.get('obtained') else '已成交' if o.get('won') else '锁定' if o.get('locked') else q.get('status','在售' if text else '待识别')
        price=personal_price(offers) if stage=='线索购买' and not (o.get('obtained') or o.get('locked')) else o.get('cost')
        market.append((o['slot'],short_clue(text) if text else '待识别',amount(q.get('next',price)),amount(q.get('cap')),status))
    tables['在售']=(('号','线索','报价','上限','状态'),market)
    return tables


def offer_comparison(stage, offers, quotes, clues):
    if stage not in ('线索购买','线索拍卖') or not offers:
        return None
    personal=stage=='线索购买'
    limit_reached=personal and personal_exhausted(offers)
    price=personal_price(offers) if personal else None
    title='线索' if not personal else '线索 · 每张 '+(amount(price) if price is not None else '待确认')
    headers=(title,'估算净增益','建议') if personal else (title,'出价','估算净增益','建议')
    show_error=any('error_reduction' in q for q in quotes)
    if show_error:headers=(*headers[:-2],'预计少估错',*headers[-2:])
    offers_by_slot={o['slot']:o for o in offers}
    if personal:
        ordered=list(quotes)
    elif any(q['status']=='参考' for q in quotes):
        ordered=sorted(quotes,key=lambda q:q['status']!='领先')
    else:
        ordered=public_order(quotes)
    quoted={q['slot'] for q in ordered}
    ordered.extend(dict(slot=o['slot']) for o in offers if o['slot'] not in quoted)
    rows=[]
    for q in ordered:
        o=offers_by_slot[q['slot']]
        text=clues.get(o.get('id'))
        name=f"{o['slot']}号 "+(short_clue(text) if text else '线索待识别')
        status=q.get('status','待估值' if text else '待识别')
        if o.get('obtained'):status='已购' if personal else '已成交'
        elif o.get('won'):status='已成交'
        elif o.get('locked') or limit_reached:status='锁定'
        if status in ('可选','可竞价'):
            status='首选' if not rows else '备选'
        elif personal and not rows and len(quotes)>1 and status=='跳过' and q.get('cap',0)>0:
            status='若买首选'
        elif status=='参考' and not rows:
            status='信息优先'
        profit=q.get('net')
        net='—' if profit is None else f'{profit:+,}' if profit else '0'
        bid=o.get('bid') if status=='领先' else o.get('cost')
        cells=(name,net,status) if personal else (name,amount(bid),net,status)
        if show_error:
            reduction=q.get('error_reduction')
            display='—' if reduction is None else f'{reduction/10000:.1f}万' if reduction>=10000 else amount(reduction)
            cells=(*cells[:-2],display,*cells[-2:])
        rows.append(cells)
    return headers,rows


class OfferComparison(tk.Frame):
    """Three short, aligned rows visible in both overlay views."""
    def __init__(self,parent):
        super().__init__(parent,bg=hud.BG)
        self.columnconfigure(0,weight=1)
        self.cells=[]
        self.data=None

    def update_data(self,data):
        if data==self.data:return
        self.data=data
        headers,rows=data
        for w in self.cells:w.grid_remove()
        for i,row in enumerate((headers,*rows)):
            primary=i==1 and row[-1] in ('首选','领先')
            bg=hud.BG if not i else hud.PANEL if i%2 else hud.ROW_ALT
            for j,value in enumerate(row):
                index=i*len(headers)+j
                if index==len(self.cells):self.cells.append(tk.Label(self,bd=0,padx=4,pady=1))
                cell=self.cells[index]
                num=0<j<len(row)-1 and i>0
                fg=hud.MUTED if i==0 else hud.LIME if primary else hud.TEXT
                cell.configure(text=value,bg=bg,fg=fg,anchor='e' if num else 'w',
                               font=(hud.NUM if num else hud.UI,9,'bold' if primary else 'normal'))
                cell.grid(row=i,column=j,sticky='nsew')


class RedCaseTable(tk.Frame):
    """A fixed row per red-count scenario, shared by the panel and the dock."""
    def __init__(self,parent):
        super().__init__(parent,bg=hud.PANEL)
        self.cells=[]
        for row in range(4):
            line=[]
            for col in range(3):
                numeric=row>0 and col>0
                cell=tk.Label(self,bg=hud.PANEL,fg=hud.MUTED if row==0 else hud.TEXT,
                              font=(hud.NUM if numeric else hud.UI,9),anchor='w' if col==0 else 'e',bd=0)
                cell.grid(row=row,column=col,sticky='ew',padx=4)
                line.append(cell)
            self.cells.append(line)
        self.columnconfigure(1,weight=1)
        self.columnconfigure(2,weight=1)

    def show(self,cases,settled):
        if not cases:
            self.pack_forget()
            return
        for j,title in enumerate(('红数','拍前期望' if settled else '预测期望','实价差')):
            self.cells[0][j].configure(text=title)
        for row,(n,value,kind,delta) in enumerate(cases,1):
            price=kind if value is None else f'{value:,}'
            if kind=='粗估' and value is not None:price+=' · 粗估'
            for j,text in enumerate((f'{n} 红',price,'—' if delta is None else f'{delta:+,}')):
                cell=self.cells[row][j]
                cell.configure(text=text,fg=hud.MUTED if value is None else hud.TEXT)
                cell.grid()
        for line in self.cells[len(cases)+1:]:
            for cell in line:cell.grid_remove()
        for line in self.cells[:len(cases)+1]:
            if settled:line[2].grid()
            else:line[2].grid_remove()
        self.columnconfigure(2,weight=int(settled))
        self.pack(fill='x',pady=2)


class LiveTables(tk.Frame):
    def __init__(self,parent,bg,titles=('品质','品类','均价','在售')):
        super().__init__(parent,bg=bg)
        self.data=None
        self.selected='品质'
        self.buttons={}
        self.collapsed=False
        tabs=tk.Frame(self,bg=bg)
        tabs.pack(fill='x',pady=(6,3))
        for title in titles:
            b=tk.Button(tabs,text=title,relief='flat',bd=0,padx=9,pady=2,
                        cursor='hand2',font=(hud.UI,9,'bold'),command=lambda t=title:self.open_tab(t))
            b.pack(side='left',padx=(0,3))
            self.buttons[title]=b
        self.fold=tk.Button(tabs,text='收起 ▴',bg=bg,fg=hud.MUTED,bd=0,relief='flat',font=(hud.UI,9),
                            activebackground=hud.PANEL,activeforeground=hud.TEXT,cursor='hand2',command=self.toggle)
        self.fold.pack(side='right')
        style=hud.table_style(self)
        self.face=font.Font(family=hud.NUM,size=10)
        self.heading_face=font.Font(family=hud.UI,size=9)
        style.configure('HUD.Treeview',rowheight=max(self.face.metrics('linespace'),self.heading_face.metrics('linespace'))+5)
        self.area=tk.Frame(self,bg=hud.EDGE,padx=1,pady=1)
        self.area.pack(fill='x')
        self.table=ttk.Treeview(self.area,columns=list('abcde'),show='headings',style='HUD.Treeview',height=5,selectmode='none')
        self.table.tag_configure('even',background=hud.PANEL)
        self.table.tag_configure('odd',background=hud.ROW_ALT)
        for rank,color in hud.CLUE_COLORS.items():
            self.table.tag_configure(rank,foreground=color)
        self.swatches={}
        for grade,color in hud.RARITY.items():
            side=max(7,round(self.face.metrics('linespace')*.42))
            icon=tk.PhotoImage(master=self,width=side+4,height=side)
            icon.put(color,to=(1,1,side,side-1))
            self.swatches[grade]=icon
        self.vertical=ttk.Scrollbar(self.area,orient='vertical',command=self.table.yview)
        self.table.configure(yscrollcommand=self.vertical.set)
        self.table.pack(side='left',fill='x',expand=True)
        self.scroll=ttk.Scrollbar(self,orient='horizontal',command=self.table.xview)
        self.table.configure(xscrollcommand=self.scrolled)

    def scrolled(self,start,end):
        self.scroll.set(start,end)
        if not self.collapsed and (float(start)>0 or float(end)<.999):self.scroll.pack(fill='x')
        else:self.scroll.pack_forget()

    def toggle(self):
        self.collapsed=not self.collapsed
        self.fold.configure(text='展开 ▾' if self.collapsed else '收起 ▴')
        if self.collapsed:
            self.area.pack_forget();self.scroll.pack_forget()
        else:
            self.area.pack(fill='x');self.scrolled(*self.table.xview())
        self.event_generate('<<LiveTableChanged>>',when='tail')

    def open_tab(self,title):
        if self.collapsed:self.toggle()
        self.select(title)

    def update_data(self,data):
        previous=self.data
        self.data=data
        if previous is None or previous[self.selected]!=data[self.selected]:
            self.select(self.selected)

    def select(self,title):
        same=title==self.selected
        x=self.table.xview()
        y=self.table.yview()
        self.selected=title
        for key,b in self.buttons.items():
            b.configure(bg=hud.LIME if key==title else hud.PANEL,fg=hud.INK if key==title else hud.MUTED,
                        activebackground=hud.EDGE,activeforeground=hud.TEXT)
        self.table.delete(*self.table.get_children())
        if not self.data:return
        headers,rows=self.data[title]
        if not rows:rows=[({'均价':'暂无均价','金红':'暂无已确认藏品'}.get(title,'暂无在售'),'','','','')]
        grades=title=='品质'
        cols=self.table['columns']
        self.table.configure(show='tree headings' if grades else 'headings',displaycolumns=cols[1:] if grades else cols[:len(headers)])
        for i,(key,name) in enumerate(zip(self.table['columns'],headers)):
            width=max(self.heading_face.measure(name),*(self.face.measure(str(r[i])) for r in rows))+18
            if grades and i==0:key='#0';width+=self.swatches['Z'].width()+12
            align='w' if i==0 or (title=='在售' and i==1) else 'e'
            self.table.heading(key,text=name,anchor=align)
            self.table.column(key,width=width,minwidth=width,anchor=align)
        for i,row in enumerate(rows):
            options={'image':self.swatches[row[0]]} if grades and row[0] in self.swatches else {}
            tags=['even' if i%2==0 else 'odd']
            if title=='在售' and headers[-1]=='推荐' and (rank:=hud.clue_priority(row[-1])):
                tags.append(rank)
            self.table.insert('','end',text=row[0],values=row,tags=tags,**options)
        self.table.configure(height=min(7,len(rows)))
        if len(rows)>7:self.vertical.pack(side='right',fill='y',before=self.table)
        else:self.vertical.pack_forget()
        self.table.xview_moveto(x[0] if same and x else 0)
        self.table.yview_moveto(y[0] if same and y else 0)
        if not same:self.event_generate('<<LiveTableChanged>>',when='tail')
