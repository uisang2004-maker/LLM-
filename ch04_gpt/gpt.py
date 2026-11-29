"""4장 GPT 모델: LayerNorm, GELU, FeedForward, TransformerBlock, GPTModel, generate_text_simple

노트("다시 짜기 체크")의 코드를 실행되도록 고친 버전.
고친 곳마다 `# [수정]` 주석으로 무엇을 왜 바꿨는지 적어 둠.
`generate_text_simple`은 노트에서 아직 다시 짜지 않아 책의 흐름대로 채워 둠 (`# [추가]`).
맨 아래 `if __name__ == "__main__":` 부분은 노트의 "텐서 모양 따라가기" 표와 파라미터 수를 확인하는 테스트.

실행: 저장소 맨 위 폴더에서 `python ch04_gpt/gpt.py` (tiktoken 필요)
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

# 3장에서 다시 짠 MultiHeadAttention을 가져오기 위해 ch03_attention 폴더를 import 경로에 추가
# (Colab 노트북처럼 attention.py를 현재 폴더에 받아 둔 경우에도 그대로 동작)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ch03_attention"))
from attention import MultiHeadAttention  # noqa: E402


GPT_CONFIG_124M = {
    "vocab_size": 50257,     # 어휘 사전 크기 (tiktoken GPT-2 토크나이저의 토큰 수)
    "context_length": 1024,  # 한 번에 볼 수 있는 최대 토큰 수
    "emb_dim": 768,          # 토큰 하나를 나타내는 벡터의 길이
    "n_heads": 12,           # 어텐션 헤드 수
    "n_layers": 12,          # 트랜스포머 블록 수
    "drop_rate": 0.1,        # 드롭아웃 비율
    "qkv_bias": False,       # 쿼리·키·밸류 Linear 층의 편향 사용 여부
}


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5                                    # 0으로 나누는 것을 막는 작은 수
        self.scale = nn.Parameter(torch.ones(emb_dim))     # 정규화 결과에 곱하는 학습 파라미터 (처음엔 1)
        self.shift = nn.Parameter(torch.zeros(emb_dim))    # 정규화 결과에 더하는 학습 파라미터 (처음엔 0)

    def forward(self, x):
        # [수정] x.mean(dim-1, keepdim=True, unbiased=False) → x.mean(dim=-1, keepdim=True)
        #   - dim-1 은 "dim 변수에서 1을 뺀 값"으로 읽혀 에러. 키워드 인자는 dim=-1
        #   - mean에는 unbiased 인자가 없음 (unbiased는 var에만 있음)
        mean = x.mean(dim=-1, keepdim=True)
        # [수정] dim-1 → dim=-1
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # n으로 나눔 (원래 GPT-2와 같게)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        # [수정] retrun → return
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # tanh 근사식: 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()  # [수정] super().__init__(): → 끝의 콜론(:) 삭제
        # [수정] 층 사이에 쉼표(,)를 넣고, 빠진 닫는 괄호를 추가
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),   # 768 → 3072로 넓히기
            GELU(),                                          # 넓은 공간에서 비선형 처리
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),   # 3072 → 768로 되돌리기
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # [수정] MultiheadAttention → MultiHeadAttention (3장 attention.py의 클래스 이름. 대소문자 주의:
        #   PyTorch에는 nn.MultiheadAttention이라는 다른 클래스가 있음)
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],                 # 입력과 같게 해야 숏컷으로 더할 수 있음
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # 어텐션 부분: 정규화 → 어텐션 → 드롭아웃 → 숏컷 (Pre-LayerNorm)
        short_cut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        # [수정] x += short_cut → x = x + short_cut
        #   += 는 텐서를 제자리에서 고침. 고쳐진 텐서가 역전파에 필요하면 에러가 날 수 있어 새 텐서를 만듦
        x = x + short_cut

        # 피드 포워드 부분: 정규화 → 피드 포워드 → 드롭아웃 → 숏컷
        short_cut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + short_cut  # [수정] += → = x +
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # [수정] Embedding → nn.Embedding (두 곳)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])      # 토큰 ID → 벡터 (50257줄 표)
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])  # 위치 → 벡터 (1024줄 표)
        # [수정] cfg["droprate"] → cfg["drop_rate"] (설정 딕셔너리의 키 이름)
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        # [수정] self.trfblocks → self.trf_blocks (forward에서 부르는 이름과 통일)
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        # [수정] cfg["vocab_size] → cfg["vocab_size"] (닫는 따옴표), Fasle → False
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape                                  # (b, seq_len)
        tok_embeds = self.tok_emb(in_idx)                                   # (b, seq_len, emb_dim)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))  # (seq_len, emb_dim)
        x = tok_embeds + pos_embeds                                         # 브로드캐스팅 → (b, seq_len, emb_dim)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)                                              # 모양 그대로
        # [수정] self.final.norm(x) → self.final_norm(x)
        x = self.final_norm(x)
        logits = self.out_head(x)                                           # (b, seq_len, vocab_size)
        # [수정] return logit → return logits
        return logits


# [추가] 노트에서 아직 다시 짜지 않은 부분. 책의 흐름대로 작성
def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx: (b, 현재 토큰 수)의 토큰 ID
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]          # 너무 길면 뒤쪽 context_size개만 (위치 임베딩 표 크기)
        with torch.no_grad():                      # 예측만 하므로 기울기 기록 끔
            logits = model(idx_cond)               # (b, 토큰 수, vocab_size)
        logits = logits[:, -1, :]                  # 마지막 자리의 점수만 → (b, vocab_size)
        probas = torch.softmax(logits, dim=-1)     # 확률로 (argmax 결과는 로짓과 같음)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)  # 가장 큰 확률의 토큰 ID → (b, 1)
        idx = torch.cat((idx, idx_next), dim=1)    # 입력 뒤에 붙이기 → (b, 토큰 수 + 1)
    return idx


if __name__ == "__main__":
    import tiktoken

    tokenizer = tiktoken.get_encoding("gpt2")

    # 4.1과 같은 입력: (2, 4)
    batch = torch.stack([
        torch.tensor(tokenizer.encode("Every effort moves you")),
        torch.tensor(tokenizer.encode("Every day holds a")),
    ], dim=0)
    print("batch:", batch.tolist())

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    out = model(batch)
    print("출력 모양:", tuple(out.shape))                       # (2, 4, 50257)
    assert tuple(out.shape) == (2, 4, 50257)

    # 4.6: 파라미터 수
    total_params = sum(p.numel() for p in model.parameters())
    total_params_gpt2 = total_params - sum(p.numel() for p in model.out_head.parameters())
    total_size_mb = total_params * 4 / (1024 * 1024)
    print(f"전체 파라미터: {total_params:,}")                   # 163,009,536
    print(f"가중치 묶기 고려: {total_params_gpt2:,}")            # 124,412,160
    print(f"모델 크기: {total_size_mb:.2f} MB")                  # 621.83
    assert total_params == 163_009_536
    assert total_params_gpt2 == 124_412_160

    # 블록 하나의 모양과 파라미터 수
    block = model.trf_blocks[0]
    x = torch.rand(2, 4, 768)
    assert tuple(block(x).shape) == (2, 4, 768)
    print(f"블록 하나의 파라미터: {sum(p.numel() for p in block.parameters()):,}")  # 7,085,568

    # 4.7: 텍스트 생성 (학습 전이라 뜻 없는 문장이 정상)
    model.eval()                                                 # 드롭아웃 끄기
    encoded = torch.tensor(tokenizer.encode("Hello, I am")).unsqueeze(0)  # (1, 4)
    generated = generate_text_simple(model, encoded, max_new_tokens=6,
                                     context_size=GPT_CONFIG_124M["context_length"])
    print("생성된 토큰:", generated.tolist())                   # (1, 10)
    print("생성된 문장:", tokenizer.decode(generated.squeeze(0).tolist()))
    assert tuple(generated.shape) == (1, 10)
    print("모든 확인 통과")
