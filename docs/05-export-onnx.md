# 05 · 导出 ONNX

> 本篇讲什么：把 YOLOX 权重导出成 ONNX，并用仓库自带的 ONNXRuntime 推理脚本验证导出结果；顺带说明 Windows 上 TensorRT 的现实情况。

以下命令都在**仓库根目录**下执行（已 `conda activate yolox`）。

```powershell
python yolox\tools\export_onnx.py -f yolox\exps\default\yolox_s.py -c yolox\pretrained\yolox_s.pth `
  --output-name yolox_s.onnx --no-onnxsim

python yolox\demo\ONNXRuntime\onnx_inference.py -m yolox_s.onnx -i yolox\assets\dog.jpg -o demo_output -s 0.3
```

- 导出的 `yolox_s.onnx` 落在仓库根目录，推理结果图在 `demo_output\` 下。
- `--no-onnxsim` 表示跳过 onnx-simplifier（本项目没装那个老版本包）；要简化就 `pip install onnxsim` 后去掉此参数。
- 换自己的模型就换 `-f` / `-c`：例如四类抓取模型用 `-f pick\training\yolox_s_multiclass.py -c pick\models\best_ckpt.pth`。
  本仓库的权重里带 numpy 标量，`torch.load` 已统一加 `weights_only=False`，能正常导出；
  导出四类模型约 34 MB。

> ⚠️ `demo\ONNXRuntime\onnx_inference.py` 画图时用的是 **COCO 的 80 个类名**（写死的），
> 跑自己训练的模型时**标签名会显示成 COCO 的类名，但框的位置是对的**。
> 想显示正确类名，改这个脚本里的 `COCO_CLASSES` 或换成 `yolox_s_multiclass.py` 的 `classes_names`。

TensorRT 不建议在 Windows 上折腾（`yolox\tools\trt.py` 依赖 `torch2trt`，`yolox\demo\TensorRT\` 是 TRT 7/8 的老代码）。
要做加速：ONNX → NVIDIA 官方 `trtexec`。

---

**下一步**：遇到报错先查 [06-faq.md](06-faq.md)。

← 返回 [README](../README.md)
