# baseline 的模型适配

加模型分三样东西，和 CrossPool 的分法一样（它一族一个适配文件，每个模型单独验证）：

| 东西 | 多久写一次 | 在哪 |
|---|---|---|
| 族代码：这类模型的权重怎么拆到各卡、怎么拼成 SGLang 的参数、SGLang 模型里各部分在哪 | 一族一次 | `muxserve/models/<族>.py`，在 `muxserve/models/__init__.py` 的 `FAMILIES` 里登记；不用 GPU 的检查在 `tests/suites/integration/models/<族>/test_adapter.py`，一族一个文件夹 |
| 部署文件：放哪几个模型、几张卡 | 每个模型一个（单独跑、验证用）；要一起跑的，每组再一个 | `benchmark/xbench/deployments/<名字>.yaml`；要测性能再在 `benchmark/xbench/models.toml` 加用例 |
| 验证：和原生 SGLang 逐 token 比 | 每个模型一个文件夹，各跑一次 | `tests/suites/models/<模型 ID>/test_model_qualification.py`（和 CrossPool 一样，按"组织/模型"分文件夹），它调用共用的 `benchmark/models/check_tokens.py`；结果填下表 |

按 config.json 的 `architectures` 选族文件：

| 族文件 | architectures | 和 LLaMA 不同的地方 |
|---|---|---|
| `llama.py` | `LlamaForCausalLM` | 原版代码原样搬来 |
| `qwen3.py` | `Qwen3ForCausalLM` | q/k 各有一个按头的 RMSNorm；头维度读 config（0.6B 是 128，不是 1024/16） |
| `opt.py` | `OPTForCausalLM` | 学出来的位置编码、LayerNorm、每层都有 bias、fc1/fc2；词表 50272 要补到 50304 |

后两个共用 `muxserve/models/common.py`（q/k/v、gate/up 怎么按卡拼）。

## 支持表

同一族不算数，每个模型 ID 要自己的验证结果（CrossPool `docs/supported-models.md` 的规则）。
下表的模型都在 2026-11-30 用 4 张 A100-40GB 验证过（3 个问题，每个 128 个 token，和原生 SGLang 逐 token 比）；
"和同族一起跑"一列是 2026-12-02 同时发（`--concurrent`）的结果（见表下面）。
"打平"：不一样的位置上，原生 SGLang 自己的前两个候选分数只差一两个精度刻度或完全相同，算通过
（拿不到原始分数，刻度按分数大小推，所以写一两个）。

| 模型 ID | 部署 | 和原生 SGLang 逐 token | 和同族一起跑 | xbench 用例 | 说明 |
|---|---|---|---|---|---|
| huggyllama/llama-7b | llama-7b | 3/3 一样 | `llama-7b-13b-30b`：1 处打平 | Figure 5 的 20 个（`benches.toml`） | FP16，MHA |
| huggyllama/llama-13b | llama-13b | 2/3 一样，1 处打平 | 同上：一样 | 同上 | FP16，MHA |
| huggyllama/llama-30b | llama-30b | 3/3 一样 | 同上：一样 | 同上 | FP16，MHA |
| meta-llama/Llama-2-7b-hf | llama2-7b | 3/3 一样 | `llama2-7b-13b`：一样 | 没有，会被长度挡住 | FP16，MHA，上下文 4096 |
| meta-llama/Llama-2-13b-hf | llama2-13b | 3/3 一样 | 同上：一样 | 同上 | FP16，MHA。原生 SGLang 要 `--tokenizer-path` 指向 Llama-2-7b-hf（验证时加 `--reference-arg=--tokenizer-path --reference-arg=<Llama-2-7b-hf 的路径>`；13B 没有 tokenizer.json，服务器的 protobuf 转不了；另外 4 个分词器文件和 7B 的相同） |
| LLM-Research/Meta-Llama-3.1-8B | llama3.1-8b | 2/3 一样，1 处打平 | — | 同上 | BF16，GQA，上下文 131072。11-30 是 3/3 一样；12-01 重跑两次（改动前、改动后的代码）都在第 3 题第 35 个 token 打平，原生 SGLang 那里前两个候选分数完全相同 |
| LLM-Research/Llama-3.2-1B | llama3.2-1b | 1/3 一样，2 处打平 | — | 同上 | BF16，GQA，头 64 维 |
| Qwen/Qwen3-0.6B | qwen3-0.6b | 3/3 一样 | `qwen3-0.6b-14b`：一样 | 同上 | BF16，GQA 16/8，输出层和词嵌入共用 |
| Qwen/Qwen3-14B | qwen3-14b | 2/3 一样，1 处打平 | 同上：1 处打平 | 同上 | BF16，GQA 40/8 |
| facebook/opt-125m | opt-125m | 3/3 一样 | `opt-125m-350m-1.3b`：一样 | `a997a5c0`，已跑 | FP16，MHA，头 64 维 |
| facebook/opt-350m | opt-350m | 3/3 一样 | 同上：一样 | 同上 | 同上；嵌入 512 宽，层 1024 宽，先算后归一化 |
| facebook/opt-1.3b | opt-1.3b | 3/3 一样 | 同上：一样 | 同上 | FP16，MHA，头 64 维 |
| facebook/opt-6.7b | opt-6.7b | 3/3 一样 | `opt-6.7b-13b-30b`：一样 | `f3ffdd03`，已跑 | FP16，MHA，头 128 维 |
| facebook/opt-13b | opt-13b | 3/3 一样 | 同上：一样 | 同上 | 同上 |
| facebook/opt-30b | opt-30b | 3/3 一样 | 同上：一样 | 同上 | 同上 |

同时发（`--concurrent`，2026-12-02，同样 4 张卡）：baseline 同时收到所有问题，
每个模型的日志里 127 步解码每一步都是 3 个请求一批。

- 单模型部署：llama-7b、Qwen3-0.6B、Meta-Llama-3.1-8B 3/3 一样；
  Llama-3.2-1B（第 1 题第 104 个 token）和 Qwen3-14B（第 3 题第 57 个 token）2/3 一样，1 处打平。
- 组合部署（上表"和同族一起跑"一列，5 组，一组 6 或 9 个请求一起发，几个模型同时在生成）：13 个模型里 11 个 3/3 一样；
  llama-7b 第 3 题第 108 个 token 打平（原生 SGLang 两个候选分数完全相同），Qwen3-14B 和单模型部署时同一处打平。

表里 15 个模型都同时发过。

"会被长度挡住"：xbench 按模型自己的上下文长度生成随机请求，服务端一个请求最多收 2048 个 token
（`muxserve/muxsched/http_scheduler.py` 的 `MAX_CONTEXT_TOKENS`），xbench 发请求前检查到超长就整个用例退出。
所以只给上下文 2048 的模型（LLaMA 1、OPT）加了用例。逐 token 验证不受影响：它的请求都在 2048 以内。
Qwen3 按 config.json 原样跑（40960），没开 YaRN。

## 验证一个模型

每个模型一个文件夹，和 CrossPool 的 `tests/suites/models/` 一样按模型 ID（组织/模型）分：
`tests/suites/models/<模型 ID>/test_model_qualification.py`，例如 `tests/suites/models/Qwen/Qwen3-0.6B/`。
文件里只写这个模型的 ID 和它自己的部署（只放这一个模型，和 CrossPool 一样）；比较本身是共用的 `benchmark/models/check_tokens.py`。
在本仓库根目录，GPU 空着的时候（先跑原生 SGLang，再跑 baseline，各自跑完就停掉）：

```bash
uv run tests/suites/models/Qwen/Qwen3-0.6B/test_model_qualification.py --gpus 0,1,2,3 --dry-run   # 只打印命令
uv run tests/suites/models/Qwen/Qwen3-0.6B/test_model_qualification.py --gpus 0,1,2,3
uv run tests/suites/models/Qwen/Qwen3-0.6B/test_model_qualification.py --gpus 0,1,2,3 --concurrent   # baseline 同时收 3 个请求
uv run benchmark/models/check_tokens.py --deployment qwen3-0.6b-14b --gpus 0,1,2,3               # 一个部署的模型一起验
```

- 3 个固定问题（`check_tokens.py` 里的 `PROMPTS`），贪心、不在 EOS 停、每个生成 128 个 token，一次只发一个请求；
- `--concurrent`：baseline 这边把所有问题同时发出去，解码时一批里有多个请求（原生 SGLang 仍然一次一个）。
  要求每个请求都出了第一个 token 以后才有请求结束，也就是确实在一起生成，否则算出错（退出码 2）；
  结果文件夹名带 `-concurrent`；
- 原生 SGLang：只为这个模型启动，同一个环境、同一个 SGLang 分支、同样的 TP，其余全用 SGLang 默认；
- baseline：`server.py start --deployment ...`，启动部署里的模型，只问这个模型。验证脚本用单模型部署，只启动它；
  用组合部署（上面最后一条命令）就是几个一起启动，和做实验时一样；
- 结果在 `log/models/<部署>-<模型名>-<时间>/`（一个部署一起验时是 `log/models/<部署>-<时间>/`）：
  `summary.txt` 每个模型一行，`results.json` 有全部 token。全部一致退出码 0，有不一致 1，出错 2。
- 不一致不一定是 bug：两个候选概率几乎一样时，不同内核的舍入可能让它们换位，后面就全不同了。
  先看第一个不同出现在第几个 token，再在原生 SGLang 上看那个位置前两个候选的分数（baseline 不返回概率）。

不用 GPU 的检查（权重按卡拆得对不对），一族一个文件夹 `tests/suites/integration/models/<族>/test_adapter.py`，
加上各族共用的 `tests/suites/integration/models/test_registry.py`（按 `architectures` 选族、每卡几个 KV 头）。
全部跑一遍，应该看到 8 行 `ok`，没有 `FAILED`：

```bash
set -a; . benchmark/xbench/.env; set +a
for f in tests/suites/integration/models/test_registry.py tests/suites/integration/models/*/test_adapter.py; do echo "== $f"; CUDA_VISIBLE_DEVICES= PYTHONPATH=. "$MUXSERVE_ENV/bin/python" "$f" || echo "FAILED: $f"; done
```

## 加一个模型

- **同族**（族文件已有）：在 `benchmark/xbench/deployments/` 加一个只放它的 yaml（要和别的模型一起跑，再加组合的 yaml）；
  在 `tests/suites/models/` 下建 `<组织>/<模型>/`，复制同族一个模型的 `test_model_qualification.py`，改 `MODEL_ID`、
  `DEPLOYMENT`（它自己的 yaml）两行和说明；跑它，通过了再填上表；要测性能再加用例。
- **新族**：加 `muxserve/models/<族>.py`，写 `ARCHITECTURES`、四个拆分列表、`reshape_weights`、
  `decoder` / `attention_layers` / `lm_head_weight`，登记到 `FAMILIES`；加 `tests/suites/integration/models/<族>/test_adapter.py`；
  再按同族的步骤走。结构和 LLaMA 像的（q/k/v、gate/up），`reshape_weights` 直接用 `common.fuse`，
  照 `qwen3.py` 和 `tests/suites/integration/models/qwen3/` 写。

## 限制

- **一个部署里的模型共用一个 KV 池**，所以头维度和精度必须相同（FlexStore 启动时检查，不同就报错）。
  所以 OPT 按头维度分组（64、128 维），BF16 的 Qwen3、Llama 3 不和 FP16 的 LLaMA / OPT 放一起。
- **每个模型的头数和 KV 头数都要能被卡数整除**（不然启动时报错）。
- **GQA 模型要用修过的 SGLang fork**：fork 56f2754 的 head-wise 解码内核算块表位置时乘的是查询头数，
  可块表是按 KV 头排的（MuxServe-vLLM 原版就这样，它只跑 MHA）。GQA 模型一批里有 2 个以上请求时，
  会读到别的请求的 KV。修复是 fork 里 `attention_headwise_kernels.cu` 的一行，要重新编译。
  GPU 上的检查：`tests/suites/unit/headwise/test_decode_attention.py`，修之前 MHA 过、GQA 不过，修之后全过。
  逐 token 验证默认一次只发一个请求，查不出这个问题；`--concurrent` 每一步解码 3 个请求一批，4 个 GQA 模型都过了（见支持表下面）。
- **解码 CUDA graph 按 2048 个 token 录**（`sglang_worker.py` 的 `MAX_REQUEST_TOKENS`，MuxServe 一个请求的上限），
  不按模型自己的上下文长度。原因：head-wise 解码内核每个上下文 token 要 4 字节共享内存，Llama 3.x 的 131072 要 512 KB，
  A100 一个 block 最多 163 KB，录 graph 时就会出错。上下文超过 2048 的批（现在的入口发不出来）不走 graph，直接算。
