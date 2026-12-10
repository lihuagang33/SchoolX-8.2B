#!/bin/bash
# 环境自检脚本 — SchoolX1.1-flash
echo "======================================"
echo "  SchoolX1.1-flash Environment Check"
echo "======================================"
echo ""

# Python
echo -n "Python: "
python3 --version 2>/dev/null || { echo " 未找到 python3"; exit 1; }

# PyTorch
python3 -c "import torch; print(f'torch {torch.__version__}')" 2>/dev/null || echo " torch 未安装"

# CUDA?
if python3 -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo -n "CUDA:  "; python3 -c "import torch; print(torch.cuda.get_device_name(0))"
else
    echo "CUDA:  (无 NVIDIA GPU)"
fi

# NPU (昇腾)?
if python3 -c "import torch_npu" 2>/dev/null; then
    echo "NPU :  昇腾 torch_npu 可用"
else
    echo "NPU :  (非昇腾环境)"
fi

# PEFT / Transformers
python3 -c "import peft, transformers; print(f'peft {peft.__version__}, transformers {transformers.__version__}')" 2>/dev/null || echo " peft/transformers 未安装"

# RAM
echo -n "RAM : "; free -h | awk '/Mem:/ {print $2}'

# Disk
echo -n "Disk: "; df -h / | awk 'NR==2 {print $4 " available"}'

echo ""
echo " 检查完毕"
