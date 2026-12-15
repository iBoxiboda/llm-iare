import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

# ===========================
# 简化版 T5 拆分与保存脚本
# ===========================

# 1. 加载模型与分词器
MODEL_NAME = "t5-base"
print(f"🔹 正在加载预训练模型：{MODEL_NAME}")
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model.eval()

# 2. 拆分 encoder 与 decoder
print("🔹 拆分 encoder 与 decoder ...")
encoder = model.encoder
decoder = model.decoder
lm_head = model.lm_head
config = model.config

# 3. 封装 decoder + lm_head
class DecoderWithLMHead(torch.nn.Module):
    def __init__(self, decoder, lm_head, config):
        super().__init__()
        self.decoder = decoder
        self.lm_head = lm_head
        self.config = config

    def forward(self, input_ids, encoder_hidden_states, attention_mask=None):
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
        )
        sequence_output = decoder_outputs[0]
        logits = self.lm_head(sequence_output)
        return logits

decoder_with_head = DecoderWithLMHead(decoder, lm_head, config)

# 4. 保存为两个可独立加载的 PyTorch 模型
print("🔹 保存为独立模块文件 ...")
torch.save(encoder, "t5_encoder.pt")
torch.save(decoder_with_head, "t5_decoder.pt")

print("✅ 模型已成功拆分并保存：")
print("   ├── t5_encoder.pt")
print("   └── t5_decoder.pt")

# 5. 可选验证（简单推理）
print("🔹 验证加载和推理 ...")
enc = torch.load("t5_encoder.pt", map_location="cpu", weights_only=False)
dec = torch.load("t5_decoder.pt", map_location="cpu", weights_only=False)
enc.eval()
dec.eval()

text = "translate English to German: The house is wonderful."
inputs = tokenizer(text, return_tensors="pt")
with torch.no_grad():
    encoder_hidden = enc(**inputs).last_hidden_state
    decoder_input_ids = torch.tensor([[tokenizer.pad_token_id]])
    logits = dec(decoder_input_ids, encoder_hidden_states=encoder_hidden)
    print("✅ 推理验证成功，logits shape:", logits.shape)