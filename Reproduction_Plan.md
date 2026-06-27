# AgentHarness 项目复现计划

> 基于 8卡4090 (24GB显存/卡，共192GB) 的完整复现方案

---

## 一、硬件资源评估

### 1.1 硬件配置

| 资源 | 规格 | 说明 |
|------|------|------|
| GPU | 8x NVIDIA RTX 4090 | 每卡24GB显存，共192GB |
| 显存带宽 | 1 TB/s (每卡) | GDDR6X |
| FP16算力 | 165 TFLOPS (每卡) | 适合推理 |
| 系统内存 | 建议 ≥128GB | 用于数据加载和预处理 |
| 存储 | 建议 ≥1TB SSD | 用于模型和数据集 |

### 1.2 模型显存需求分析

| 模型 | 总参数 | 激活参数 | FP16显存 | INT8显存 | INT4显存 | 4090可行性 |
|------|--------|----------|----------|----------|----------|------------|
| Apodex-1.0-35B-A3B | 35B | 3B (MoE) | ~70GB | ~35GB | ~17.5GB | ✅ tp=8 |
| Apodex-1.0-4B-SFT | 4B | 4B | ~8GB | ~4GB | ~2GB | ✅ 单卡 |
| Apodex-1.0-2B-SFT | 2B | 2B | ~4GB | ~2GB | ~1GB | ✅ 单卡 |
| Apodex-1.0-0.8B-SFT | 0.8B | 0.8B | ~1.6GB | ~0.8GB | ~0.4GB | ✅ 单卡 |

### 1.3 关键限制

1. **4090不支持NVLink**：卡间通信走PCIe，带宽约64GB/s（PCIe 4.0 x16）
2. **MoE模型通信开销**：35B-A3B需要频繁的卡间通信，tp=8时性能会受影响
3. **上下文长度限制**：262,144 tokens的上下文需要大量显存，可能需要降低并发

---

## 二、复现策略选择

### 2.1 推荐方案：分级复现

```
Phase 1: 基础验证 (0.8B/2B模型，单卡)
    ↓
Phase 2: 性能测试 (4B模型，单卡/多卡)
    ↓
Phase 3: 完整复现 (35B-A3B模型，8卡tp=8)
    ↓
Phase 4: 优化与扩展
```

### 2.2 为什么选择分级复现？

1. **快速验证框架**：小模型可以快速验证框架功能
2. **降低调试成本**：小模型更容易调试和定位问题
3. **渐进式学习**：从简单到复杂，逐步理解系统
4. **资源优化**：避免大模型的长时间等待

---

## 三、详细复现计划

### Phase 1: 环境搭建与基础验证 (1-2天)

#### 1.1 环境准备

```bash
# 1. 克隆项目
cd /data/home/yizhou
git clone https://github.com/ApodexAI/AgentHarness.git
cd AgentHarness

# 2. 安装依赖
uv sync --python 3.12

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 文件，填入必要的API密钥
```

#### 1.2 必要的API密钥

| API | 用途 | 获取方式 |
|-----|------|----------|
| SERPER_API_KEY | Web搜索 | https://serper.dev |
| JINA_API_KEY | 网页抓取 | https://jina.ai |
| E2B_API_KEY | 代码沙箱 | https://e2b.dev |
| OPENAI_API_KEY | Judge模型 | https://platform.openai.com |

#### 1.3 下载数据集

```bash
# 下载基准测试数据集
wget https://huggingface.co/datasets/apodex/Deep-Research-Benchmarks/resolve/main/deep_research_benchmarks_260607.zip
unzip -P 'apodex*()_2026' deep_research_benchmarks_260607.zip
rm deep_research_benchmarks_260607.zip

# 下载HLE数据集（需要接受License）
# 访问 https://huggingface.co/datasets/cais/hle 接受License
# 然后下载 standardized_data.jsonl 到 benchmarks/datasets/HLE-text/
```

#### 1.4 验证框架功能（无模型）

```bash
# 使用OpenAI API进行smoke test
export OPENAI_API_KEY="your-openai-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"

# 运行1个问题的smoke test
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile default \
  --limit 1 \
  --concurrency 1 \
  --out ./tmp/smoke
```

**学习点记录：**
- [ ] 理解框架的整体架构
- [ ] 理解数据流：问题 → Agent → 工具调用 → 答案 → 评估
- [ ] 理解配置系统：profile.yaml的作用

---

### Phase 2: 小模型验证 (2-3天)

#### 2.1 下载小模型

```bash
# 方案A：使用0.8B模型（最快验证）
huggingface-cli download apodex/Apodex-1.0-0.8B-SFT --local-dir ./models/Apodex-1.0-0.8B-SFT

# 方案B：使用2B模型（更好的性能）
huggingface-cli download apodex/Apodex-1.0-2B-SFT --local-dir ./models/Apodex-1.0-2B-SFT
```

#### 2.2 启动SGLang服务（单卡）

```bash
# 0.8B模型 - 单卡即可
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-0.8B-SFT \
  --tp 1 \
  --host 0.0.0.0 \
  --port 1234 \
  --context-length 32768 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3

# 2B模型 - 单卡即可
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-2B-SFT \
  --tp 1 \
  --host 0.0.0.0 \
  --port 1234 \
  --context-length 65536 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

#### 2.3 配置环境变量

```bash
# .env 文件
OPENAI_API_KEY="empty"
OPENAI_BASE_URL="http://localhost:1234/v1"
OPENAI_MODEL="Apodex-1.0-0.8B-SFT"

# 其他API密钥
SERPER_API_KEY="your-serper-key"
JINA_API_KEY="your-jina-key"
E2B_API_KEY="your-e2b-key"
```

#### 2.4 运行评估

```bash
# Smoke test (1个问题)
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile default \
  --limit 1 \
  --concurrency 1 \
  --out ./tmp/phase2-smoke

# 小规模测试 (10个问题)
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile default \
  --limit 10 \
  --concurrency 2 \
  --out ./tmp/phase2-test
```

**学习点记录：**
- [ ] 理解SGLang的启动参数
- [ ] 理解张量并行(tp)的工作原理
- [ ] 理解上下文长度对显存的影响
- [ ] 观察模型的工具调用格式

---

### Phase 3: 中等模型测试 (3-5天)

#### 3.1 下载4B模型

```bash
huggingface-cli download apodex/Apodex-1.0-4B-SFT --local-dir ./models/Apodex-1.0-4B-SFT
```

#### 3.2 启动SGLang服务（单卡或双卡）

```bash
# 方案A：单卡（INT8量化）
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-4B-SFT \
  --tp 1 \
  --host 0.0.0.0 \
  --port 1234 \
  --context-length 65536 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --quantization fp8

# 方案B：双卡（FP16，更稳定）
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-4B-SFT \
  --tp 2 \
  --host 0.0.0.0 \
  --port 1234 \
  --context-length 131072 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

#### 3.3 运行完整基准测试

```bash
# BrowseComp完整测试
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile keep5 \
  --runs 3 \
  --concurrency 5 \
  --out ./results/phase3-browsecomp

# 查看进度
uv run python -m benchmarks.runner.check_progress ./results/phase3-browsecomp
```

**学习点记录：**
- [ ] 理解量化对性能的影响
- [ ] 理解keep5 vs default profile的区别
- [ ] 分析模型在不同基准测试上的表现
- [ ] 理解多轮评估的意义

---

### Phase 4: 完整复现 - 35B-A3B模型 (5-7天)

#### 4.1 下载35B模型

```bash
huggingface-cli download apodex/Apodex-1.0-35B-A3B --local-dir ./models/Apodex-1.0-35B-A3B
```

#### 4.2 启动SGLang服务（8卡tp=8）

```bash
# 8卡张量并行
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-35B-A3B \
  --tp 8 \
  --host 0.0.0.0 \
  --port 1234 \
  --context-length 262144 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

#### 4.3 运行完整评估

```bash
# 所有基准测试
for benchmark in browsecomp browsecomp_zh deepsearchqa; do
  uv run python -m benchmarks.runner.run_subprocess \
    --benchmark $benchmark \
    --pipeline react_base \
    --profile keep5 \
    --runs 5 \
    --concurrency 30 \
    --out ./results/phase4-$benchmark &
done

# 等待所有任务完成
wait

# 汇总结果
for benchmark in browsecomp browsecomp_zh deepsearchqa; do
  echo "=== $benchmark ==="
  uv run python -m benchmarks.runner.check_progress ./results/phase4-$benchmark
done
```

**学习点记录：**
- [ ] 理解MoE架构的工作原理
- [ ] 理解tp=8时的通信开销
- [ ] 分析35B模型与小模型的性能差距
- [ ] 理解深度研究任务的特点

---

### Phase 5: 优化与扩展 (持续)

#### 5.1 性能优化

```bash
# 1. 使用FP8量化减少显存占用
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-35B-A3B \
  --tp 8 \
  --quantization fp8 \
  --host 0.0.0.0 \
  --port 1234 \
  --context-length 262144 \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3

# 2. 调整并发数
# 根据显存使用情况调整 --concurrency 参数
```

#### 5.2 自定义基准测试

```bash
# 1. 创建自定义数据集
mkdir -p benchmarks/datasets/my_benchmark
# 将数据转换为标准JSONL格式

# 2. 注册数据集
# 在 benchmarks/families/ 目录下添加配置

# 3. 运行评估
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark my_benchmark \
  --pipeline react_base \
  --profile default \
  --limit 100 \
  --concurrency 10 \
  --out ./results/my_benchmark
```

#### 5.3 代码级优化

1. **工具调用优化**
   - 调整 `tool_result_max_chars` 参数
   - 优化工具执行超时时间
   - 实现工具结果缓存

2. **上下文管理优化**
   - 调整 `keep_tool_result` 参数
   - 实现更智能的消息压缩策略
   - 优化token估算算法

3. **观察者模式扩展**
   - 实现自定义观察者
   - 添加性能监控
   - 实现自动重试机制

---

## 四、关键配置参数说明

### 4.1 SGLang启动参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--tp` | 张量并行度 | 35B: 8, 4B: 1-2, 2B/0.8B: 1 |
| `--context-length` | 最大上下文长度 | 35B: 262144, 其他: 32768-131072 |
| `--quantization` | 量化方式 | fp8 (推荐) 或无 |
| `--tool-call-parser` | 工具调用解析器 | qwen3_coder |
| `--reasoning-parser` | 推理解析器 | qwen3 |

### 4.2 评估配置参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--profile` | 配置文件 | keep5 (推荐) 或 default |
| `--runs` | 评估轮数 | 3-5 (统计意义) |
| `--concurrency` | 并发数 | 根据显存调整 |
| `--limit` | 问题数量 | smoke: 1, 测试: 10, 完整: None |

### 4.3 Profile配置说明

```yaml
# keep5.yaml 关键配置
llm:
  temperature: 1.0          # 采样温度
  top_p: 0.95              # 核采样
  max_tokens: 32768        # 最大输出token

agent:
  main_max_turns: 600      # 最大轮次
  keep_tool_result: 5      # 保留最近5个工具结果
  tool_result_max_chars: 100000  # 工具结果最大字符数
  max_input_tokens: 262144 # 最大输入token
```

---

## 五、监控与调试

### 5.1 监控脚本

```bash
#!/bin/bash
# monitor_gpu.sh - 监控GPU使用情况

while true; do
    echo "=== $(date) ==="
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
               --format=csv,noheader,nounits
    sleep 5
done
```

### 5.2 日志分析

```bash
# 查看评估进度
uv run python -m benchmarks.runner.check_progress ./results/browsecomp

# 分析错误日志
grep -i "error\|timeout\|failed" ./results/browsecomp/trials/*/agent.log | head -50

# 统计工具调用成功率
grep "tool_call" ./results/browsecomp/trials/*/agent.log | wc -l
grep "tool_call_error" ./results/browsecomp/trials/*/agent.log | wc -l
```

### 5.3 性能分析

```python
# analyze_results.py
import json
from pathlib import Path

def analyze_results(results_dir):
    results_path = Path(results_dir) / "results.json"
    with open(results_path) as f:
        data = json.load(f)
    
    print(f"总问题数: {data['total']}")
    print(f"正确数: {data['correct']}")
    print(f"准确率: {data['accuracy']:.2%}")
    print(f"总耗时: {data['duration_seconds']:.1f}s")
    
    # 分析每个问题的耗时
    durations = [r['duration_seconds'] for r in data['results']]
    print(f"平均耗时: {sum(durations)/len(durations):.1f}s")
    print(f"最大耗时: {max(durations):.1f}s")
    print(f"最小耗时: {min(durations):.1f}s")
```

---

## 六、预期结果与评估

### 6.1 预期性能基准

| 模型 | BrowseComp | BrowseComp-ZH | HLE-Text | DeepSearchQA |
|------|------------|---------------|----------|--------------|
| Apodex-1.0-0.8B-SFT | ~14% | ~11% | ~11% | ~26% |
| Apodex-1.0-2B-SFT | ~28% | ~35% | ~18% | ~50% |
| Apodex-1.0-4B-SFT | ~49% | ~64% | ~33% | ~70% |
| Apodex-1.0-35B-A3B | ~72% | ~81% | ~47% | ~82% |

### 6.2 性能优化目标

1. **准确率**：达到或超过官方基准
2. **效率**：单问题平均耗时 < 5分钟
3. **稳定性**：成功率 > 95%
4. **可扩展性**：支持并发评估

### 6.3 复现验证清单

- [ ] 框架功能验证：所有工具正常工作
- [ ] 模型推理验证：输出格式正确
- [ ] 评估结果验证：准确率接近官方基准
- [ ] 性能指标验证：耗时和资源使用合理
- [ ] 可重复性验证：多次运行结果一致

---

## 七、常见问题与解决方案

### 7.1 显存不足

**问题**：模型加载或推理时显存不足

**解决方案**：
```bash
# 1. 使用量化
--quantization fp8

# 2. 增加张量并行度
--tp 8  # 从tp=4改为tp=8

# 3. 减少上下文长度
--context-length 131072  # 从262144减少

# 4. 减少并发数
--concurrency 10  # 从30减少
```

### 7.2 工具调用失败

**问题**：web_search或web_fetch调用失败

**解决方案**：
1. 检查API密钥是否正确
2. 检查网络连接
3. 调整超时时间
4. 实现重试机制

### 7.3 评估超时

**问题**：单个问题评估超时

**解决方案**：
```bash
# 1. 增加超时时间
# 在profile.yaml中调整
agent:
  tool_timeout_s: 1800  # 从900增加到1800
  llm_timeout_s: 1200   # 从600增加到1200

# 2. 减少最大轮次
agent:
  main_max_turns: 300   # 从600减少
```

### 7.4 结果不一致

**问题**：多次运行结果差异较大

**解决方案**：
1. 使用固定随机种子
2. 增加评估轮数
3. 分析方差来源
4. 检查模型稳定性

---

## 八、学习路径建议

### 8.1 第一周：基础理解

- [ ] 阅读项目README和文档
- [ ] 理解ReAct架构
- [ ] 完成Phase 1环境搭建
- [ ] 运行smoke test

### 8.2 第二周：深入实践

- [ ] 完成Phase 2小模型验证
- [ ] 分析工具调用流程
- [ ] 理解观察者模式
- [ ] 学习调试技巧

### 8.3 第三周：性能优化

- [ ] 完成Phase 3中等模型测试
- [ ] 分析性能瓶颈
- [ ] 学习量化技术
- [ ] 优化配置参数

### 8.4 第四周：完整复现

- [ ] 完成Phase 4完整复现
- [ ] 对比官方结果
- [ ] 总结学习成果
- [ ] 探索扩展方向

---

## 九、参考资源

### 9.1 官方资源

- **GitHub仓库**: https://github.com/ApodexAI/AgentHarness
- **HuggingFace模型**: https://huggingface.co/collections/apodex
- **技术报告**: http://www.apodex.com/pdf/20260608

### 9.2 相关技术

- **SGLang**: https://github.com/sgl-project/sglang
- **ReAct论文**: https://arxiv.org/abs/2210.03629
- **Toolformer**: https://arxiv.org/abs/2302.04761

### 9.3 工具文档

- **OpenAI API**: https://platform.openai.com/docs
- **Serper API**: https://serper.dev/documentation
- **Jina API**: https://jina.ai/documentation

---

*计划生成时间：2026-06-28*
*硬件配置：8x NVIDIA RTX 4090 (24GB/卡)*