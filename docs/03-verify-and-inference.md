# 03 · 验证与推理：环境体检、单图 demo、摄像头

> 本篇讲什么：用仓库自带的脚本确认 GPU 真的能跑内核，再用仓库自带的预训练权重跑通单图推理和摄像头，完成"装完就能用"的验收。

以下命令都在**仓库根目录**下执行（已 `conda activate yolox`）。

## 3.1 环境体检（必做）

```powershell
python yolox\scripts\check_env.py
```

它不只查 `is_available()`，而是**真跑一次卷积前向+反向和 fp16 矩阵乘**——
存在"能分配显存但 kernel 一启动就失败"的机器，只查可用性会漏。期望结尾：

```
arch_list             ...,sm_120
cuda available        True
kernel for sm_120     present
conv fwd+bwd          ok
fp16 matmul           ok
RESULT: PASS
```

退出码 0 = 通过，1 = 有问题（会打印 `RESULT: FAIL` 和具体哪项失败）。对应的排查见 [06-faq.md](06-faq.md) 的 6.1 节。

## 3.2 确认权重并跑单图

**权重已经在仓库里**：确认 `yolox\pretrained\yolox_s.pth` 存在即可（约 **68.7 MB**，随仓库自带，无需下载）。

```powershell
Get-Item yolox\pretrained\yolox_s.pth | Select-Object Length
```

万一文件丢了（比如只拷了源码），再按 GitHub Releases 下载：

```powershell
curl.exe -L -o yolox\pretrained\yolox_s.pth https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
```

跑单图：

```powershell
python yolox\tools\demo.py image -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth `
  --path yolox\assets\dog.jpg --conf 0.25 --nms 0.45 --device gpu --save_result
```

- ⚠️ `--device` 默认是 `cpu`，**必须显式写 `--device gpu`**，否则全程用 CPU。
- 结果图在 `YOLOX_outputs\yolox_s\vis_res\<时间戳>\dog.jpg`；终端会打印 `Params: 8.97M, Gflops: 26.93`。
- GitHub Releases 在国内很慢（实测 14 kB/s），下不动就用浏览器/代理下好放进 `yolox\pretrained\`，文件应约 68.7 MB。

## 3.3 摄像头

```powershell
python yolox\tools\demo.py webcam -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth --device gpu --camid 0
```

窗口里按 `q` 退出。窗口必须在你自己的桌面会话里跑（IDE 里按运行键最省事）。

---

**下一步**：[04-train-custom-dataset.md](04-train-custom-dataset.md) 在自己的数据集上训练。

← 返回 [README](../README.md)
