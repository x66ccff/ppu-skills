---
name: ppu-qwen-inference-skill
description: 阿里云 PPU-ZW810E（16 卡 PPU）上部署与加速 Qwen3.5 Dense 及 MoE（Hybrid GDN/Mamba + Full Attention）大模型 vLLM 推理的工程实战手册。涵盖 PPU CUDA Graph（VLLM_COMPILE + FULL_AND_PIECEWISE）10x 解码提速、混合架构 Prefix Caching + Mamba 状态对齐（95%+ 命中率）、旧版 vLLM 0.18 MoE 图模式乱码防护、共享存储预编译图与 Triton 缓存秒级恢复、/dev/shm 零拷贝权重预加载、PPU 必备环境变量与 NVML 拦截以及零污染上线抽检规范。
---

# PPU-ZW810E 上 Qwen3.5 的 vLLM 推理部署与加速手册

面向 16 卡 **PPU-ZW810E**（单机双实例 `TP=8`、`163,840` 长上下文、多轮 Agent 工具调用负载）部署 **Qwen3.5 Dense**（如 27B）与 **Qwen3.5 MoE**（如 35B-A3B，Hybrid GDN/Mamba + Full Attention）的实测工程规范。

---

## 1. 驱动 / SDK 与 vLLM 加速选型矩阵

PPU 内核驱动位于宿主机内核层，无法在容器内直接升级。启动 vLLM 前必须按宿主机 PPU SDK 与 vLLM 版本选择编译和图模式参数：

| 宿主机 PPU SDK / 驱动 | vLLM 版本 | 模型家族 | 推荐参数组合 | 实测提速与数值一致性 |
| :--- | :--- | :--- | :--- | :--- |
| **PPU SDK 2.1.1+**（`Driver 1.6.x+`） | `vLLM >= 0.32` | Qwen3.5 Dense（如 27B） | 关闭 `--enforce-eager`（启用 `VLLM_COMPILE` + `FULL_AND_PIECEWISE`），开启 `--enable-prefix-caching --mamba-cache-mode align`，启动前恢复预编译图缓存 | **~10.0x 解码提速**（单流 `11.2 -> 112 tok/s`；双 TP=8 每端口 8 并发合计 `~475 tok/s`，Prefix Cache 命中率 `91%~93%`，贪婪解码 Turn-1 前缀逐 token 对齐） |
| **PPU SDK 2.0.0**（`Driver 1.3.x`） | `vLLM 0.18.x` | Qwen3.5 MoE（如 35B-A3B） | **保留 `--enforce-eager`**，同时开启 `--enable-prefix-caching --mamba-cache-mode align` | **~2.8x~3.2x 实际提速**（Prefix Cache 命中率 `0.0% -> 95%~97.8%`，单 TP=8 端口 `60~78 -> 190~236 tok/s`，零乱码） |

### 关键版本避坑指南
1. **旧版 `vLLM 0.18.x` + MoE 关闭 `--enforce-eager` 会输出乱码**：
   - 在 `PPU SDK 2.0.0` + `vLLM 0.18.x` 上对 Hybrid MoE 模型取消 `--enforce-eager`，`FULL_AND_PIECEWISE` 图回放会破坏 GDN/MoE 状态缓冲，导致输出连续重复标点（如 `"!!!!!!!!"`）。
   - 推荐按版本和模型结构做显式门控：
     ```python
     use_ppu_graph = not (vllm_ver_tag.startswith("vllm018") and is_moe_model)
     ```
2. **禁止跨 SDK 拷贝原生扩展二进制**：
   - 针对 `PPU SDK 2.1.1+` 编译的 PyTorch / vLLM 原生扩展包含新版 fatbin，拷贝到 `Driver 1.3.x` 宿主机运行会触发 `hggcErrorInvalidKernelImage` 或 `_initDeviceInfo` 栈校验中止。
   - 若在旧版 `SDK 2.0.0` 容器上桥接新版纯 Python 层 vLLM，必须保留容器原生的 `torch`、`_C.abi3.so`、`_moe_C.abi3.so` 与 `_vllm_fa2_C.abi3.so`。
3. **FA2 `varlen_fwd` 参数签名不匹配（22 参 vs 24 参）**：
   - 新版 vLLM 调用 `torch.ops._vllm_fa2_C.varlen_fwd` 传入 22 个参数（末尾为 `num_splits, None`），而旧版 `PPU SDK 2.0.0` 的 `_vllm_fa2_C` 需要 24 个参数（末尾为 `gen: Optional[Generator], num_prefill: int, max_seqlen_k_decode: int, max_seqlen_k_prefill: int`）。
   - **严禁**将末尾 4 个参数硬编码为 `(None, 0, 0, 0)`：虽然服务能启动且吞吐看似正常，但将 `max_seqlen_k_decode/prefill` 置零会静默破坏 Attention 对 prompt 的注意力，导致模型忽略提示词并输出重复幻觉。

---

## 2. Hybrid GDN/Mamba 前缀缓存（95%+ 命中率）

多轮 Agent 轨迹（30 到 50 轮工具调用）在相邻轮次之间共享 90% 以上的相同 prompt 前缀。

1. **`vLLM 0.18 ~ 0.32` 必须成对传递 `--enable-prefix-caching` 与 `--mamba-cache-mode align`**：
   - Hybrid GDN/Mamba 模型在 `vLLM 0.18` 中默认 `mamba_cache_mode="none"`，会静默关闭前缀缓存（日志显示 `Prefix cache hit rate: 0.0%`）。
2. **新版 `vLLM >= 0.35` 已移除 `--mamba-cache-mode` CLI 参数**：
   - 新版 vLLM 会在内部自动对齐 Attention 与 Mamba 页大小（`Setting attention block size to 512 tokens ... Padding mamba page size`），继续传入 `--mamba-cache-mode` 会报 `unrecognized arguments`。
3. **毫秒级、无超时的参数能力探测**：
   - 不要用子进程跑 `vllm serve --help` 来探测参数（PPU 上 import `torch` + `vllm` 经常超过 20 秒导致误判）。直接读取 `vllm/config/cache.py`（耗时 `< 1ms`）：
     ```python
     def vllm_supports_mamba_cache_mode(venv_root: str) -> bool:
         for p in Path(venv_root).glob("lib/python*/site-packages/vllm/config/cache.py"):
             if "mamba_cache_mode" in p.read_text(encoding="utf-8", errors="ignore"):
                 return True
         return False
     ```

---

## 3. 共享存储预编译 PPU Graph 与 Triton 缓存

新容器冷启动执行 `VLLM_COMPILE` + Triton 自动调优需要 **4 到 5 分钟**。将编译产物归档到共享存储（OSS / NFS）后，后续节点可在秒级完成恢复：

- **缓存键严格隔离**：按模型架构、尺寸、TP 数与 vLLM 主次版本命名归档文件：
  `<cache_root>/<model_arch>_tp<TP>_vllm<major><minor>.tar`（例如 `qwen35_27b_tp8_vllm032.tar`，约 1.1 GB，打包 `/root/.cache/vllm` 与 `/root/.triton/cache`）。
  切勿混用不同 `max_model_len` 或不同参数量模型的历史缓存（例如 4B/9B 缓存无法命中 27B/35B `163,840` 配置）。
- **启动前秒级恢复**：在拉起 vLLM 前解压到 `/root`（单容器生命周期内用本地标记 `/tmp/.ppu_graph_cache_restored_<key>` 去重）：
  ```bash
  tar -xf "<cache_root>/<cache_key>.tar" -C /root
  ```
  实测 1.1 GB 缓存包解压恢复仅需 **1.4 到 1.5 秒**。
- **就绪后后台原子归档**：待 `/v1/models` 返回 `200 OK` 且共享存储尚无对应 `<cache_key>.tar` 时，在后台线程打包 `.cache/vllm` 与 `.triton/cache` 到 `<cache_key>.tar.part.<pid>`，再用 `os.replace` 原子落盘，避免多节点并发写坏归档。

---

## 4. `/dev/shm` 零拷贝权重预加载

云容器系统盘（如 `virtiofs`）在 16 个 TP 进程并发冷读 100+ GB safetensors 权重时，加载耗时可达 ~400 秒。

1. **内存余量充足时优先预加载到 `/dev/shm`**：
   - 在大内存 16-PPU 机型（约 1.8 TB 内存）上，先检查 `shutil.disk_usage("/dev/shm").free >= 260 GiB` 且 `MemAvailable >= 320 GiB`。
   - 启动 vLLM 前用多线程将权重目录拷贝至 `/dev/shm/serve_cache/<slug>`，冷加载耗时可从 **~400 秒降至 4.5~12 秒**（基于内存盘零拷贝 `mmap`）。
2. **内存盘加载时关闭冗余 Prefetch**：
   - 从 `/dev/shm/` 启动时不要传 `--safetensors-load-strategy prefetch`。
3. **训练前及时清理**：
   - 启动 FSDP2 分布式训练前清空 `/dev/shm/serve_cache/`，将共享内存完整归还给 NCCL / ACCL-P 通信。

---

## 5. PPU 必备环境变量、运行时补丁与显存配置

### 必备环境变量（非交互式 SSH 尤其需要显式导出）
```bash
export VLLM_USE_FLASHINFER_SAMPLER=0          # 避免 PPU 环境报 ModuleNotFoundError: flashinfer
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PPU_SDK=/usr/local/PPU_SDK
export CUDA_PATH=/usr/local/PPU_SDK/CUDA_SDK  # Triton get_ptxas_version() 必需
export CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export SAILSHMEM_DIR=/usr/local/PPU_SDK/sailSHMEM
export LD_LIBRARY_PATH=/opt/accl-p:/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:/usr/local/PPU_SDK/sailSHMEM/lib:/usr/local/PPU_SDK/targets/x86_64-linux/lib:${LD_LIBRARY_PATH}
```
- 始终传入 `--disable-custom-all-reduce`，确保 TP 集合通信走原生 ACCL-P。
- 在 `PPU SDK 2.0.0` 上，若新版 vLLM / PyTorch 调用未实现的 NVML 符号（如 `nvmlDeviceGetNumaNodeId`、`nvmlDeviceGetGpuFabricInfoV`）且底层 stub 会直接执行 C `exit(1)`，需通过轻量 `LD_PRELOAD` 拦截并返回 `NVML_ERROR_NOT_SUPPORTED (3)`。

### 运行时兼容性补丁
- **多轮推理保留思维链（`vLLM 0.18.0`）**：在 `vllm/entrypoints/chat_utils.py` 中兼容 `message.get("reasoning_content")` 与 `message.get("reasoning")`，否则历史轮次的思维链会被静默丢弃。
- **PPU 禁用 Cooperative-Grid Triton Top-K/Top-P 采样**：检测到 `/usr/local/PPU_SDK` 时让 `topk_topp_triton._supported_device()` 返回 `False`，回退到精确 PyTorch 实现，避免跨 CTA grid barrier 死锁。
- **跳过仅限 NVIDIA 的 CuTe-DSL 与 Kernel Warmup**：在 PPU 节点禁用 NVIDIA 专用 `cute_dsl` 小矩阵 kernel 与 `kernel_warmup`。

### 分场景显存与并发配置参考（`TP=8`，`163,840` 上下文）

| 负载类型 | `--gpu-memory-utilization` | `--max-num-batched-tokens` | `--max-num-seqs` | `--enforce-eager` | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **多轮解码（Dense 27B）** | `0.52` | `4096` | `16` | 关闭（`vLLM >= 0.32`） | 为 CUDA Graph 捕获与长上下文 KV Cache 预留显存 |
| **多轮解码（MoE 35B-A3B）** | `0.72` | `8192` | 默认 | `v0.18` 开启，`>= 0.32` 关闭 | 若使用 VLM 包装配置，附加 `--limit-mm-per-prompt '{"image":0,"video":0}'` |
| **纯 Prefill 打分（`max_tokens=0, prompt_logprobs=0`）** | `0.32`（Dense 27B）/ `0.72`（MoE） | `8192` / `16384` | `1`（Dense 27B） | 开启 | 64k 长度下 `prompt_logprobs=0` 会物化 `[64k, vocab]` FP32 `log_softmax`（峰值 ~47 GiB），需使用独立标签与解码服务隔离 |

### 模型包装目录与守护进程标签一致性
- **VLM 外壳配置 vs 纯文本 Checkpoint**：若 MoE 权重仅以纯文本配置（`Qwen3_5MoeTextConfig`）保存，喂给 `vllm serve` 前务必合并到完整的 `Qwen3_5MoeConfig` 包装目录。
- **守护进程健康标签单一真源**：若调度守护进程在 `ensure_vllm()` 与主循环看门狗两处比对服务标签（如 `want_tag = f"v2_{mode}_pc|{model_dir}|{fingerprint}"`），必须在模块级统一定义 `WANT_VLLM_TAG`。两处字符串一旦不一致，看门狗会在每个轮询周期反复误杀健康的推理工作进程。

---

## 6. 启动前硬检查门禁与零污染上线抽检

1. **自动化启动预检门禁**：
   - 在消耗算力前自动拦截三类低效配置：在非 `v0.18` MoE 场景下无条件硬编码 `--enforce-eager`、漏传 `--enable-prefix-caching`，或在 Hybrid GDN/Mamba 模型上漏传 `--mamba-cache-mode align`。
2. **放量前强制执行 10 秒贪婪解码抽检**：
   - 每次切换 vLLM 版本、图模式开关或 FA2 桥接补丁后，在放开批量任务前必须先跑一次 `temperature=0.0` 的 `/v1/chat/completions` 探针并肉眼核验返回文本：
     ```bash
     curl -sS -m 15 http://127.0.0.1:8001/v1/chat/completions \
       -H 'Content-Type: application/json' \
       -d '{"model":"qwen35","messages":[{"role":"user","content":"请用两句简洁的话解释二分查找。"}],"max_tokens":64,"temperature":0}'
     ```
   - 若出现重复 token 乱码（如 `"!!!!!!!!"`）、忽略 prompt 的幻觉输出或异常空回，立即熔断；批量放量后核对前 10 到 30 条已完成样本的质量、提交率与错误率，确认与基线一致后再全量扩机。
