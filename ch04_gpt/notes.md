# 4장 밑바닥부터 GPT 모델 구현하기: 정리

> 책 문장을 옮기지 말고 내 말로 적기. 다 적은 뒤 "이걸 처음 보는 친구에게 설명할 수 있나?"로 점검하기

## 한 줄 요약

- 4장에서 배운 것: GPT의 트랜스포머 블록과 문장 생성

## 전체 흐름

```
GPT 모델

⇒ 토크나이즈                                                  (모델 밖)
   텍스트를 토큰으로 나누고 ⇒ 토큰 ID로 바꾸기

⇒ 임베딩
   토큰 임베딩: 토큰 ID마다 emb_dim 크기 벡터 꺼내기 (vocab_size줄 표)
   위치 임베딩: 0 ~ seq_len-1번 위치마다 emb_dim 크기 벡터 꺼내기 (context_length줄 표)
   토큰 임베딩 + 위치 임베딩
   드롭아웃

⇒ 트랜스포머 블록 × n_layers (12번 반복)
   [shortcut = x]
   정규화 → 마스크드 멀티 헤드 어텐션 (문맥 벡터 만들기) → 드롭아웃 → + shortcut
   [shortcut = x]
   정규화 → 피드 포워드 (Linear → GELU → Linear) → 드롭아웃 → + shortcut

⇒ 최종 정규화 (블록을 다 지난 뒤 한 번)

⇒ 출력층 (out_head)
   자리마다 vocab_size개의 "다음 토큰 점수"(로짓)로 바꾸기

⇒ (생성할 때) softmax → 확률 → argmax → 토큰 ID → 디코딩해서 텍스트   (모델 밖)
   새 토큰을 입력 뒤에 붙여 다시 모델에 넣기를 반복
```

모양: `(2, 4)` → 임베딩 → `(2, 4, 768)` → 블록 ×12 → `(2, 4, 768)` → 최종 정규화 → `out_head` → `(2, 4, 50257)`

처음 정리에서 고친 점

- 블록 안의 정규화는 어텐션 앞, 피드 포워드 앞에 하나씩 2개뿐 (Pre-LayerNorm). 블록 끝에는 정규화가 없고, 최종 정규화는 블록 12개를 다 지난 뒤 한 번
- 빠졌던 것: 임베딩 뒤 드롭아웃, 블록 12번 반복, 확률 → 텍스트로 바꾸는 생성 단계
- 위치 임베딩은 문장 길이(seq_len) **개수**만큼 꺼냄. 벡터의 차원은 emb_dim
- `out_head`의 출력은 확률이 아니라 점수(로짓). 확률은 softmax가 만듦
- 각 자리의 점수는 그 자리 단어가 아니라 **다음에 올 토큰**에 대한 것

## 핵심 개념

| 개념 | 내 말로 설명 |
|---|---|
| GPT 모델의 전체 구조 (4.1) | 위 "전체 흐름" 참고 |
| 로짓 | 다음에 올 수 있는지에 대한, 단어 사전 토큰별 점수 벡터 |
| 층 정규화 (LayerNorm) | 분산을 1, 평균을 0으로 만드는 작업 = 수렴 속도를 높인다 |
| `scale`, `shift` | scale: 정규화 함수에서 정규화된 x(평균 0, 분산 1)에 곱하는 벡터 (처음에는 1로 이루어짐)<br>shift: 정규화 함수에서 더하는 벡터 (처음에는 0으로 이루어짐) |
| GELU (ReLU와 비교) | ReLU는 0 이하를 전부 0으로 처리해서 매우 급격하게 꺾이는 것에 비해, GELU는 0 이하의 값도 조금씩 반영해서 활성화 함수 그래프를 더 부드럽게 만든다 ⇒ 모델의 최적화를 향상시킨다 |
| 피드 포워드 네트워크 | 임베딩 차원을 4배로 늘린 뒤 활성화 함수 적용 ⇒ 다시 원래 차원으로 되돌림 (더 많은 특징을 정확히 탐지 가능) |
| 숏컷(잔차) 연결 | 그레이디언트 소실 문제를 막기 위해 앞의 입력값을 저장했다가 뒤의 출력에 더하는 것 ⇒ 그레이디언트가 커짐 (앞쪽 층 훈련에 용이) |
| 트랜스포머 블록 | 정규화, 멀티 헤드 어텐션, 드롭아웃, 잔차 연결 등을 포함하는 LLM의 핵심 구조 |
| 가중치 묶기 | 토큰 임베딩 층의 가중치를 출력층에 재사용 (즉, 출력층의 가중치를 전체 가중치에서 빼야 진짜 훈련 가능한 파라미터 개수가 나옴) |
| 텍스트 생성 (탐욕적 디코딩) | 가장 가능성 있는 토큰을 샘플링함 |

> 검토 메모 (핵심 개념)
> - **층 정규화**: "어느 방향으로" 정규화하는지 넣으면 좋음. 토큰 하나의 벡터(emb_dim 768칸) 안에서 평균·분산을 구함 (`dim=-1`). 배치 전체가 아님
> - **탐욕적 디코딩**: "샘플링"보다 "**고른다**"가 정확함. 탐욕적 디코딩은 확률이 가장 큰 토큰을 `argmax`로 **항상 똑같이** 고름. 샘플링은 확률대로 무작위로 뽑는 것으로, 5장에서 나옴 (`torch.multinomial`, temperature, top-k)
> - **가중치 묶기**: 정확함. 덧붙이면 책의 `GPTModel`은 실제로는 묶지 않고 두 층을 따로 둠. 그래서 1억 6,300만 개가 나오고, 원래 GPT-2처럼 묶으면 1억 2,400만 개

## 텐서 모양 따라가기

`GPTModel`에서 `batch`(2, 4)가 줄마다 어떤 모양이 되는지 적어 보기 (`GPT_CONFIG_124M`: `emb_dim=768`, `vocab_size=50257`)

| 단계 | 모양 |
|---|---|
| 입력 `in_idx` | (2, 4) # 배치 크기, 실제 토큰 길이 |
| `tok_embeds = self.tok_emb(in_idx)` | (2, 4, 768) # 토큰별 임베딩 벡터 추가 |
| `pos_embeds = self.pos_emb(torch.arange(seq_len))` | (4, 768) # 문장 길이에 맞추어 위치당 벡터 하나씩 |
| `x = tok_embeds + pos_embeds` | (2, 4, 768) # 합치기 |
| `self.trf_blocks(x)` 뒤 | (2, 4, 768) # 트랜스포머 연산 중엔 입출력 형태가 바뀌지 않음 |
| `self.final_norm(x)` 뒤 | (2, 4, 768) # 정규화 연산 중엔 입출력 형태가 바뀌지 않음 |
| `logits = self.out_head(x)` | (2, 4, 50257) # 벡터들을 받아 각 다음에 올 토큰의 확률 점수(어휘 사전 토큰 각각)로 변환 |
| 생성: `logits[:, -1, :]` | 모든 문장 전부, 마지막 토큰 하나만, 점수 전부 꺼내라 ⇒ (2, 1, 50257) # 중간 1은 생략 가능 |
| 생성: `torch.argmax(..., keepdim=True)` | 가장 큰 확률의 토큰 ID 꺼내기 (2, 1, 1) # 중간 1은 생략 가능 |
| 생성: `torch.cat((idx, idx_next), dim=1)` | 현재 시퀀스의 마지막 차원에 구한 예상 토큰 ID 추가 |

> 검토 메모 (텐서 모양)
> - `logits[:, -1, :]` → **(2, 50257)**. "중간 1은 생략 가능"이 아니라, `-1`처럼 숫자 하나로 고르면 그 차원이 **사라짐**. `-1:`처럼 범위로 고르면 (2, 1, 50257)로 남음
> - `torch.argmax(..., dim=-1, keepdim=True)` → **(2, 1)**. 입력이 (2, 50257)이고, `keepdim=True`라 마지막 차원이 크기 1로 남음
> - `torch.cat((idx, idx_next), dim=1)` → **(2, 5)**. (2, 4)와 (2, 1)을 토큰 차원(`dim=1`)으로 이어 붙여 토큰이 하나 늘어남. "마지막 차원"이라고 써도 되지만, 2차원이라 `dim=1`이 마지막인 것

## Do it! 공부 노트와 비교

| | Do it! 노트에서 정리한 것 | 4장에서 직접 만들어 보니 |
|---|---|---|
| Add & Norm | 잔차 연결을 더한 뒤 층 정규화 | 잔차 연결의 이유는 그레이디언트 소실 방지를 위한 것이고, 정규화 작업은 수렴 속도 증가를 위한 것이다 |
| 피드 포워드 | 위치마다 같은 2층 신경망 | 벡터들을 4배 늘려서 활성화 함수를 적용하고 다시 줄이는 작업 |
| 위치 정보 | 사인·코사인 위치 인코딩 | 위치별로 위치 벡터를 생성하여 임베딩 벡터에 더한다 |
| 디코더 블록 | 마스크드 셀프 어텐션 + 피드 포워드 | 트랜스포머 블록을 거쳐 나온 최종 벡터들을 정규화 후 단어 사전 토큰별 다음에 올 단어 확률로 변환한 뒤, 소프트맥스 + 어그맥스를 적용해 다음 단어 ID를 뽑아 적용한다 |
| GPT 구조 | 트랜스포머의 디코더만 쌓음 | 문장 생성을 특화적으로 하기 위해 인코더를 제외하고 디코더만 사용 (앞의 내용을 보고 뒤의 단어를 맞추는 것에 특화된다) |

> 검토 메모 (Do it! 비교)
> - **Add & Norm**: 순서 차이도 적어 두면 좋음. Do it!(원래 트랜스포머, BERT)은 잔차를 **더한 뒤** 정규화(Post-LN), GPT-2는 어텐션·피드 포워드 **앞에서** 정규화(Pre-LN). Pre-LN이 깊은 모델에서 학습이 더 안정적
> - **위치 정보**: 차이를 한 줄 더 쓰면 좋음. 사인·코사인은 공식으로 정해진 **고정** 값, GPT-2의 위치 임베딩은 `nn.Embedding`이라 **학습되는** 값
> - **디코더 블록**: `out_head`가 내는 건 확률이 아니라 점수(로짓)이고, 확률은 그다음 softmax가 만듦 (위 "전체 흐름" 참고). 그리고 오른쪽 칸 내용은 블록 하나가 아니라 GPT 모델 전체 흐름임. 블록 하나는 "정규화 → 마스크드 멀티 헤드 어텐션 → 드롭아웃 → 숏컷, 정규화 → 피드 포워드 → 드롭아웃 → 숏컷". 원래 트랜스포머 디코더에 있던 **크로스 어텐션**(인코더 결과를 보는 어텐션)은 GPT에 없음

## 다시 짜기 체크

> 노션에서 옮기면서 들여쓰기가 사라져 들여쓰기를 다시 넣고, 노션이 바꾼 굽은 따옴표(`”`)와 `__init __`의 공백은 곧은 따옴표·`__init__`으로 정리함. 그 밖의 코드는 쓴 그대로 둠

- [x] `LayerNorm`을 보지 않고 다시 짜기

```python
class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim-1, keepdim=True, unbiased=False)
        var = x.var(dim-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        retrun self.scale * norm_x + self.shift
```

- [x] `GELU`, `FeedForward`를 보지 않고 다시 짜기

```python
class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__():
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"])
            GELU()
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])

    def forward(self, x):
        return self.layers(x)
```

- [x] `TransformerBlock`을 보지 않고 다시 짜기 (3장의 `MultiHeadAttention`을 `import`해서)

```python
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiheadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
            dropout=cfg["drop_rate"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        short_cut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x += short_cut

        short_cut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x += short_cut
        return x
```

- [x] `GPTModel`, `generate_text_simple`을 보지 않고 다시 짜기 (`gpt.py`로 저장)

```python
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["droprate"])
        self.trfblocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size], bias=Fasle)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final.norm(x)
        logits = self.out_head(x)
        return logit
```

- 막혔던 곳: GPT와 트랜스포머 블록을 초기화할 때 불러와야 하는 것들의 종류
  - 트랜스포머 블록: 어텐션, 피드 포워드, 정규화 1·2, 드롭아웃
  - GPT: 토큰 임베딩, 위치 임베딩, 드롭아웃, 트랜스포머 블록, 마지막 정규화, 출력층

> 다시 짠 코드 리뷰 (다음에 다시 짤 때 확인할 점)
> - **구조는 네 클래스 모두 맞음.** 블록의 Pre-LN 순서(정규화 → 어텐션 → 드롭아웃 → 숏컷)와 `GPTModel`의 층 순서, `torch.arange(seq_len, device=in_idx.device)`까지 책과 같음
> - `LayerNorm`
>   - `dim-1` → `dim=-1` (`=` 빠짐. 지금은 `dim`이라는 변수에서 1을 빼는 식이 되어 에러)
>   - `x.mean(...)`에는 `unbiased`가 없음 → `x.mean(dim=-1, keepdim=True)`. `unbiased`는 `var`에만
>   - `retrun` → `return`
> - `FeedForward`
>   - `super().__init__():` 끝의 `:` 삭제
>   - `nn.Sequential(...)` 안의 층 사이에 쉼표 `,`가 빠졌고, 닫는 괄호 `)`도 빠짐
> - `TransformerBlock`
>   - `MultiheadAttention` → `MultiHeadAttention` (대소문자. PyTorch에 `nn.MultiheadAttention`이라는 다른 클래스가 있어서 헷갈리기 쉬움)
>   - `x += short_cut`: 지금 코드에서는 동작하지만, 책처럼 `x = x + short_cut`이 안전함. `+=`는 텐서를 제자리에서 고쳐서, 고쳐진 텐서가 역전파에 필요하면 에러가 날 수 있음
> - `GPTModel`
>   - `Embedding` → `nn.Embedding` (두 곳)
>   - `cfg["droprate"]` → `cfg["drop_rate"]` (설정 딕셔너리의 키 이름과 같아야 함)
>   - `self.trfblocks`로 만들고 `self.trf_blocks`로 부름 → 이름 통일 (3장 `self.layer`/`self.layers`와 같은 종류의 버그)
>   - `cfg["vocab_size]` → 닫는 따옴표 빠짐, `Fasle` → `False`
>   - `self.final.norm(x)` → `self.final_norm(x)`
>   - `return logit` → `return logits`
> - `generate_text_simple`은 아직 다시 짜지 않음
> - 위 코드를 실행되도록 고친 버전은 같은 폴더의 [`gpt.py`](gpt.py)에 있음 (고친 줄마다 `# [수정]` 주석, `generate_text_simple`은 책의 흐름대로 `# [추가]`). `python ch04_gpt/gpt.py`로 모양·파라미터 수·생성을 확인

## 이해 확인 질문

1. 층 정규화를 하는 이유는? 정규화한 뒤 `scale`과 `shift`를 왜 다시 곱하고 더할까?
   - 정규화를 하면 가중치들이 수렴하는 속도를 높일 수 있다. scale과 shift는 훈련 가능한 파라미터로써 정규화의 질을 최적화시킬 수 있다
2. 층 정규화에서 분산을 구할 때 `unbiased=False`를 쓰는 이유는?
   - 편향을 적용하지 않기 위해서이다
3. 숏컷 연결이 없으면 앞쪽 층의 그레디언트가 왜 작아질까? 숏컷이 있으면 왜 살아날까?
   - 앞쪽의 값이 점점 계산에 묻혀 없어지기 때문이다. 숏컷 연결은 앞의 결과를 직접적으로 더함으로써 앞의 그레이디언트가 사라지지 않도록 한다
4. 트랜스포머 블록의 입력과 출력 모양이 같아야 하는 이유는?
   - 트랜스포머 블록은 하나만 실행되는 것이 아니라 여러 개가 연결되어 실행될 수 있어야 하므로 입력과 출력 모양이 같아야 한다
5. 파라미터가 1억 6,300만 개인데 왜 "GPT-2 124M"이라고 부를까?
   - GPT는 입력과 출력 임베딩을 묶어서 쓰기 때문에 실제 있는 파라미터보다 입력 임베딩만큼의 파라미터가 더해져 124M로 보인다 (원래 노트의 "2124M"은 오타로 보고 고침)
6. `generate_text_simple`에서 softmax를 빼고 로짓에 바로 `argmax`를 해도 결과가 같은 이유는? 그리고 생성된 문장이 이상한 이유는?
   - 문장은 훈련을 하지 않아서 이상한 것이고, argmax는 결국 가장 큰 확률의 토큰 ID 값을 빼내는 것이라 결과는 같다

> 검토 메모 (이해 확인 질문)
> - **1번** ✅ 덧붙이면: scale·shift가 있어서 모델이 "정규화를 얼마나 할지"를 학습으로 되돌릴 수 있음. 평균 0, 분산 1이 항상 최선은 아니기 때문
> - **2번** ⚠️ "편향"은 신경망의 편향(bias)과 다른 뜻이라 헷갈리기 쉬움. `unbiased=True`는 분산을 n-1로, `False`는 n으로 나눔. 표본으로 전체 분산을 **추정**할 때 쓰는 보정(베셀 보정)을 하지 않는다는 뜻. 이유는 ① 원래 GPT-2(텐서플로)가 n으로 나눠서, 5장에서 GPT-2 가중치를 불러올 때 맞춰야 하고 ② emb_dim이 768이라 n과 n-1의 차이가 거의 없기 때문
> - **3번** ✅ 조금 더 정확히: 역전파에서 기울기는 층마다 **곱해지며** 앞으로 전해지는데, 1보다 작은 값이 계속 곱해지면 0에 가까워짐. 숏컷의 `x + f(x)`는 기울기가 `1 + f'(x)`라서, 곱해지는 값에 항상 1이 더해져 기울기가 끊기지 않고 앞까지 전해짐
> - **4번** ✅ 숏컷 연결(`x + 출력`)을 하려면 모양이 같아야 한다는 이유도 있음
> - **5번** ❌ 방향이 반대. 1억 6,300만 개에는 출력층(`out_head`, 3,860만 개)이 **따로 들어 있음**. 원래 GPT-2는 출력층이 토큰 임베딩과 가중치를 **공유**하므로, 출력층을 빼고 센 1억 2,400만 개가 진짜 파라미터 수. 그래서 이름이 124M
> - **6번** ⚠️ 문장이 이상한 이유는 맞음 (학습 전이라 가중치가 무작위). argmax 쪽은 이유가 빠짐. softmax는 **크기 순서를 바꾸지 않는** 함수라서(로짓이 크면 확률도 큼), 로짓에서 가장 큰 자리와 확률에서 가장 큰 자리가 항상 같음

## 궁금한 점·더 알아볼 것

- argmax의 구조

> 메모: `argmax`는 가장 큰 **값**이 아니라 가장 큰 값의 **위치(번호)**를 돌려줌. 로짓 50,257칸 중 가장 큰 칸의 번호가 곧 토큰 ID라서, 그대로 `tokenizer.decode`에 넣을 수 있음
>
> ```python
> torch.tensor([0.1, 2.5, 0.7]).argmax()        # tensor(1): 2.5가 있는 1번 자리
> torch.tensor([0.1, 2.5, 0.7]).max()           # tensor(2.5000): 값 자체
> ```
>
> `dim=-1`이면 마지막 차원(어휘 사전 방향)에서 고르고, `keepdim=True`면 그 차원을 크기 1로 남겨 `torch.cat`으로 바로 이어 붙일 수 있음
