import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

def load_model():
    # 路径配置 (假设脚本在项目根目录下运行)
    base_model_path = "Qwen/Qwen-0.6b" # 如果你在本地，填绝对路径
    lora_path = "./lora_adapter"
    
    print(f"⏳ 正在加载基础模型: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    
    # 建议使用 fp16 加载以节省显存
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    
    print(f"🧩 正在挂载 LoRA 适配器: {lora_path}")
    if os.path.exists(lora_path):
        model = PeftModel.from_pretrained(base_model, lora_path)
        print("✅ 模型加载成功！")
    else:
        print("⚠️ 未找到 LoRA 权重，将使用基础模型进行推理。")
        model = base_model
        
    model.eval()
    return tokenizer, model

def generate_reply(tokenizer, model, shop_type, style, user_review):
    # 构造与训练时完全一致的 Prompt
    instruction = "你是本地生活商家评论自动回复助手。请根据用户评论判断评论类型、情绪倾向、风险等级、是否建议人工处理，并生成合适的商家回复。"
    input_text = f"店铺类型：{shop_type}\n回复风格：{style}\n用户评论：{user_review}"
    
    prompt = f"Instruction: {instruction}\nInput: {input_text}\nOutput: "
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=256, 
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05
        )
        
    # 截取新生成的部分
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response

if __name__ == "__main__":
    tokenizer, model = load_model()
    
    print("\n" + "="*50)
    print("🏪 欢迎使用商家评论回复助手 (输入 'quit' 退出)")
    print("="*50)
    
    while True:
        print("\n📝 请输入测试信息：")
        shop_type = input("店铺类型 (如 奶茶店/餐馆): ")
        if shop_type.lower() == 'quit': break
        
        style = input("回复风格 (如 亲切/幽默/正式): ")
        if style.lower() == 'quit': break
            
        review = input("用户评论: ")
        if review.lower() == 'quit': break
        
        print("\n🤖 正在思考中...")
        reply = generate_reply(tokenizer, model, shop_type, style, review)
        
        print("\n✨ 模型输出:")
        print("-" * 30)
        print(reply)
        print("-" * 30)