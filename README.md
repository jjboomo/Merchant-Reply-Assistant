```
🏪 本地生活商家评论自动回复助手 (Merchant-Reply-Assistant)

基于 `Qwen-0.6b` 模型微调的本地生活服务商家自动回复助手。本项目通过低
秩自适应（LoRA）技术进行轻量化微调，旨在帮助餐饮、咖啡店、奶茶店等本
地生活商家自动化处理用户评论，生成得体、多风格的回复。

 ✨ 功能特性

- 多维评论分析：自动判断评论类型（好评、差评、价格质疑等）、情绪倾向（positive/negative/neutral）以及风险等级。
- 智能策略判定：根据评论的风险等级，自动判断是否建议人工客服介入处理。
- 风格化回复生成：支持根据商家设定的风格（如亲切自然、幽默轻松、正式礼貌等）生成定制化的回复话术。

 📁 项目结构

```text
Merchant-Reply-Assistant/
├── dataset/
│   └── merchant_train_300.json    # 300条由 Minimax 2.7 API 生成的高质量合成数据集
├── lora_adapter/                  # LoRA 微调后的权重文件 (Adapter)
│   ├── adapter_config.json
│   └── adapter_model.safetensors
├── scripts/
│   ├── train_lora.sh              # 训练脚本及环境配置记录
│   └── predict.py                 # 推理脚本
├── requirements.txt               # 运行依赖
└── README.md                      # 项目说明文档
```

## 📊 数据集 (Dataset)

本项目的数据集 `merchant_train_300.json` 包含 300 条标准 Alpaca 格式的指令数据。全部数据由 `Minimax 2.7 API` 精心构造，模拟了真实的本地生活场景。

**数据样例：**

JSON

```
{ 
  "instruction": "你是本地生活商家评论自动回复助手。请根据用户评论判断评论类型、情绪倾向、风险等级、是否建议人工处理，并生成合适的商家回复。",
  "input": "店铺类型：咖啡店\n回复风格：正式礼貌\n用户评论：这杯美式要38块？外面便利店才卖几块钱，感觉有点贵了。",
  "output": "评论类型：价格质疑\n情绪倾向：neutral\n风险等级：low\n是否建议人工处理：否\n商家回复：感谢您的反馈，我们咖啡豆精选自优质产地，制作流程也较为复杂，定价综合考虑了原材料和运营成本。若您有其他建议，欢迎随时告知，我们会认真参考您的意见。"
}
```

## 🛠️ 训练细节 (Training Details)

本项目使用 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 框架进行微调，仅训练了 LoRA 权重，未破坏底座模型参数。

- **基础模型 (Base Model)**: Qwen-0.6b
- **微调框架 (Framework)**: LLaMA-Factory
- **微调方法 (Method)**: LoRA

**核心超参数 (Hyperparameters):**

- `learning_rate`: 0.0001
- `num_epochs`: 10.0
- `train_batch_size`: 3
- `eval_batch_size`: 8
- `gradient_accumulation_steps`: 2
- `total_train_batch_size`: 6
- `optimizer`: ADAMW_TORCH_FUSED (betas=(0.9,0.999), epsilon=1e-08)
- `lr_scheduler_type`: cosine
- `lr_scheduler_warmup_steps`: 0.1
- `seed`: 42

## 🚀 快速开始 (Quick Start)

### 1. 环境准备

确保您的环境中安装了必要的依赖库：

Bash

```
pip install -r requirements.txt
# 核心依赖包括 transformers, peft, torch 等
```

### 2. 使用代码加载并推理

由于本项目未合并权重，您需要同时加载基础模型和本仓库中的 LoRA 适配器：

Python

```
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. 设置模型路径
base_model_path = "Qwen/Qwen-0.6b" # 替换为您的本地路径或 HuggingFace ID
lora_adapter_path = "./lora_adapter"

# 2. 加载 Tokenizer 和基础模型
tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_path, 
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16
)

# 3. 加载 LoRA 权重
model = PeftModel.from_pretrained(base_model, lora_adapter_path)
model.eval()

# 4. 构建测试 Prompt
instruction = "你是本地生活商家评论自动回复助手。请根据用户评论判断评论类型、情绪倾向、风险等级、是否建议人工处理，并生成合适的商家回复。"
input_text = "店铺类型：奶茶店\n回复风格：亲切自然\n用户评论：昨天买的杨枝甘露，吸管戳了半天都戳不进去，最后只能倒杯子里喝，太影响体验了。"

prompt = f"Instruction: {instruction}\nInput: {input_text}\nOutput: "
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# 5. 生成回复
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
print(response)
```

### 3. 通过 LLaMA-Factory 界面加载

如果您也是 LLaMA-Factory 的用户，可以直接在 WebUI 的 `Chat` 界面中，选择您的 Qwen-0.6b 底座模型，并在 `Adapter Path` 中指向克隆到本地的 `lora_adapter` 文件夹，即可直接进行对话测试或合并模型。
