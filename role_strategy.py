from clue_rules import rule,novelty

def known_count(stats,scope):
    return next((int(s['value']) for s in stats if s['scope']==scope and s['kind']=='件数'),None)

def information(skill,turn,text,marks,stats):
    r=rule(text);value=novelty(text,marks,stats)
    count=known_count(stats,r.scope)
    if count==0:return 0.
    if count is not None and r.measure in ('总价','单件均价') and value:
        value=min(1.,value+.23)
    if skill==6 and '随机' in text and turn:return value
    if skill==2 and r.scope in list('CBA')[:min(turn,3)] and r.fields==('shape',):return 0.
    if skill==3 and r.scope=='收藏纪念' and turn>=2 and r.fields==('shape',):return 0.
    if skill==12 and r.scope in ('珠宝饰品','收藏纪念') and r.fields==('shape',):return 0.
    if skill==8 and turn>=4 and r.fields==('q',):return 0.
    return value

def role_tip(skill,turn,stats):
    if skill in (3,10):
        scope='收藏纪念' if skill==3 else 'Z'
        n=known_count(stats,scope)
        if n==0:return f'{scope} 已确认 0 件，跳过该组付费线索'
        if n:return f'{scope} 已知 {n} 件，优先用同组均价核出小计'
    return {
        1:'先利用已知品类与品质，第4回合自动补轮廓',
        2:'低品质会逐轮揭示，付费信息优先补 S/Z 价值',
        3:'先确认收藏件数，再看收藏均价或总值',
        4:'第2、3轮拿到窃取结果后，重估下一条线索',
        5:'三个不重复品类会自动揭示，优先差单价或小计的品类',
        6:'拍得线索会多揭两件完整信息，比较竞价和新增信息价值',
        7:'全局有三次额外免费购买，优先补齐件数与均价',
        8:'第4轮全场品质揭晓，留币补单价和高品质总值',
        9:'高星池里仍按能缩小多少估值误差选牌',
        10:'先读 Z 件数，再决定是否投入 Z 级线索',
        11:'首轮可多买一条，第二条也按实际价格比较收益',
        12:'珠宝和收藏轮廓已知，优先补品质、价格或小计',
    }.get(skill,'等待确认角色技能')
