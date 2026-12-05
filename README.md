# 拍卖价格计算

用于《绝区零》拍卖玩法的 Windows 悬浮计算器。它读取简体中文游戏窗口里的藏品轮廓、品质与已获得的线索，在出价前给出本局估值。

## 下载 Windows 版

从 [最新发行版](https://github.com/Nerou2/auction-price-solver/releases/latest) 下载 `auction-price-solver-windows-x64.zip`，解压并运行 `拍卖计算器.exe`。游戏进入拍卖界面后，悬浮窗会自动读取盘面。购买线索和出价由玩家操作。

## 估值方式

- 读到全箱每格均价时，直接按占格数和图鉴价格步长列出候选总价。
- 从第二回合开始，按当前盘面和本局线索组合藏品。先显示快速估值，再用已验证的组合更新结果。
- 后台推演预算为每个盘面 14 秒，给识图和界面刷新留出时间。组合不足时保留暂估或已算范围。
- 结算页可对照拍前估值与实际总价。实价差按「结算实价 − 拍前参考值」计算。

## 从源码运行

使用 Windows x64、Python 3.13 和 PowerShell。仓库自带运行所需的模型和图鉴。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe auction_calculator.py
```

## 构建 Windows 成品

```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm "拍卖计算器.spec"
```

成品位于 `dist/拍卖计算器.exe`。第三方组件说明和图鉴来源见 [notices](notices/)。
