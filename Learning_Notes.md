# AgentHarness 项目学习记录

> 基于 8卡4090 复现过程中的学习点记录

---

## 一、项目架构理解

### 1.1 核心架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    AgentHarness 架构                         │
├─────────────────────────────────────────────────────────────┤
│  用户请求                                                    │
│      ↓                                                      │
│  ┌──────────────┐                                           │
│  │ Benchmarks   │ ← 基准测试数据集                           │
│  └──────┬───────┘                                           │
│         ↓                                                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │   Runner     │───→│   Pipeline   │───→│   Agent      │   │
│  │  (子进程)     │    │  (react_base)│    │   Loop       │   │
│  └──────────────┘    └──────────────┘    └──────┬───────┘   │
│                                                  ↓         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │   Judge      │←──│   Tools      │←──│   LLM        │   │
│  │  (评估器)     │    │  (工具集)     │    │  (模型推理)   │   │
│  └──────────────┘    └──────────────┘    └──────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 关键组件理解

**学习点1：子进程隔离设计**

```python
# 每个问题在独立子进程中运行
async def run_task_subprocess(qid, out_dir, benchmark, sem):
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(_WORKER_SCRIPT),
        qid, str(out_dir), benchmark,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
```

**为什么这样设计？**
1. **隔离性**：单个问题崩溃不影响其他问题
2. **可控性**：可以SIGKILL超时的子进程
3. **可调试性**：每个问题有独立的日志
4. **可恢复性**：失败的问题可以单独重跑

**学习点2：ReAct循环的核心逻辑**

```python
# 简化的ReAct循环
while turn < max_turns:
    # 1. LLM推理
    response = await call_llm(llm, messages)
    
    # 2. 解析工具调用
    tool_calls = parse_tool_calls(response)
    
    # 3. 如果没有工具调用，循环结束
    if not tool_calls:
        break
    
    # 4. 执行工具
    tool_results = await execute_tools(tool_calls)
    
    # 5. 更新消息历史
    messages.append(response)
    messages.extend(tool_results)
    
    turn += 1
```

**关键理解：**
- ReAct = Reasoning + Acting
- 每一步都是"思考→行动→观察"的循环
- 循环终止条件：无工具调用 或 达到最大轮次

---

## 二、工具系统学习

### 2.1 工具定义与注册

```python
# 工具定义示例
@tool(name="web_search")
async def web_search(
    q: str | list[str],
    gl: str = "us",
    hl: str = "en",
    num: int | None = None,
) -> str:
    """Perform web searches and retrieve rich results.
    
    Args:
        q: Search query string, or a list of query strings
        gl: Region code (ISO 3166-1 alpha-2)
        hl: Language code (ISO 639-1)
        num: Number of results to return
    
    Returns:
        Numbered plain-text list of search results
    """
    # 实现细节...
```

**学习点3：工具装饰器的作用**

```python
def tool(fn=None, *, name=None, description=None, parameters=None):
    """装饰器，将async函数包装为Tool对象"""
    def _wrap(f):
        summary, arg_docs = _parse_docstring(f.__doc__ or "")
        return Tool(
            name=name or f.__name__,
            description=description or summary or "",
            parameters=parameters or _infer_parameters(f, arg_docs),
            func=f,
        )
    return _wrap(fn) if fn is not None else _wrap
```

**关键理解：**
1. **自动推断参数**：从类型注解和docstring推断JSON Schema
2. **OpenAI兼容**：生成的schema符合OpenAI function calling格式
3. **可扩展性**：可以轻松添加新工具

### 2.2 工具调用解析

**学习点4：多格式工具调用解析**

```python
# 解析优先级
STRATEGIES = [
    "native",           # 1. OpenAI原生function calling
    "tool_call_json",   # 2. <tool_call>{"tool": …}</tool_call>
    "seed_fc",          # 3. <|FunctionCallBegin|>[…]<|FunctionCallEnd|>
    "qwen_xml",         # 4. <tool_call><function=name>…</function></tool_call>
    "seed_xml",         # 5. <function name="name">…</function>
    "mcp_tool",         # 6. <use_mcp_tool>…</use_mcp_tool>
]
```

**为什么需要多格式支持？**
1. **模型差异**：不同模型使用不同的工具调用格式
2. **兼容性**：支持开源和闭源模型
3. **灵活性**：可以根据需要添加新格式

**学习点5：泄露的推理内容处理**

```python
# 某些模型会在thinking中泄露工具调用
_LEAKED_TAG_RE = re.compile(
    r"<(?:think|thinking|reasoning|seed:think|seed:reasoning)>"
    r"(.*?)"
    r"</(?:think|thinking|reasoning|seed:think|seed:reasoning)>",
    re.DOTALL | re.IGNORECASE,
)
```

**关键理解：**
- 某些模型（如Qwen）会在thinking标签中输出工具调用
- 需要特殊处理，将泄露的工具调用恢复
- 这是实际部署中的常见问题

---

## 三、消息压缩学习

### 3.1 Keep-Last-N策略

**学习点6：消息压缩的核心逻辑**

```python
def _compact_messages(messages, keep_recent):
    """压缩消息历史，保留最近的keep_recent条消息"""
    
    # 1. 分离system消息
    system_msgs = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    
    # 2. 如果消息数量不足，直接返回
    if len(rest) <= keep_recent:
        return messages
    
    # 3. 找到分割点（确保不在tool消息中间）
    split_idx = len(rest) - keep_recent
    while split_idx < len(rest) - 1 and rest[split_idx].get("role") == "tool":
        split_idx += 1
    
    # 4. 压缩中间部分
    middle = rest[:split_idx]
    summary = f"[Compacted {len(middle)} earlier messages]"
    
    # 5. 保留最近的消息
    recent = rest[split_idx:]
    
    return system_msgs + [{"role": "user", "content": summary}] + recent
```

**关键理解：**
1. **分割点选择**：不能在tool消息中间，否则会产生孤立的tool_call_id
2. **信息保留**：保留最近的工具结果，因为它们最可能有用
3. **确定性**：压缩是确定性操作，不需要额外LLM调用

### 3.2 上下文溢出保护

**学习点7：主动上下文溢出保护**

```python
if cfg.context_overflow_guard and messages:
    # 估算token数
    trailing_tool_tokens = sum(estimate_message_tokens(m) * 1.5 for m in trailing_tools)
    summary_tokens = estimate_text_tokens(cfg.summary_prompt) * 1.5
    
    # 计算总token数
    estimated_total = (
        last_input_tokens + last_output_tokens + 
        trailing_tool_tokens + summary_tokens + 
        cfg.max_completion_tokens + 1000
    )
    
    # 如果超过限制，触发保护
    if estimated_total >= cfg.max_context_length:
        # 移除尾部工具消息
        while messages and is_tool_msg(messages[-1]):
            messages.pop()
        if messages and is_assistant_msg(messages[-1]):
            messages.pop()
        
        stop_reason = "context_limit_reached"
```

**为什么需要主动保护？**
1. **避免400错误**：被动处理会导致API返回错误
2. **为总结预留空间**：确保总结调用有足够token
3. **更好的用户体验**：提前干预比事后处理更好

---

## 四、观察者模式学习

### 4.1 观察者接口

**学习点8：观察者模式的设计**

```python
class LoopObserver(Protocol):
    """循环观察者协议"""
    
    async def on_loop_start(self, config: LoopConfig) -> None: ...
    async def on_llm_response(self, ctx: TurnContext) -> Intervention | None: ...
    async def on_tool_call(self, ctx: TurnContext, tc: dict) -> ToolCallIntervention: ...
    async def on_tool_result(self, ctx: TurnContext, result: ToolResult) -> None: ...
    async def on_turn_end(self, ctx: TurnContext) -> Intervention | None: ...
    async def on_loop_end(self, result: AgentLoopResult) -> None: ...
```

**关键理解：**
1. **关注点分离**：每个观察者负责一个特定功能
2. **可插拔**：可以动态添加/移除观察者
3. **可组合**：多个观察者可以组合使用

### 4.2 关键观察者实现

**学习点9：BudgetObserver的实现**

```python
class BudgetObserver:
    """跟踪token使用，预算耗尽时停止循环"""
    
    def __init__(self, max_tokens=500_000, warn_ratio=0.8):
        self.max_tokens = max_tokens
        self.warn_ratio = warn_ratio
        self.tokens_used = 0
    
    async def on_turn_end(self, ctx: TurnContext) -> Intervention | None:
        ratio = self.tokens_used / self.max_tokens
        
        # 预算耗尽，停止循环
        if ratio >= 1.0:
            return Intervention(stop_reason="budget_exhausted")
        
        # 接近预算，发出警告
        if ratio >= self.warn_ratio and not self._warned:
            self._warned = True
            return Intervention(inject_messages=["Warning: 80% budget used"])
        
        return None
```

**学习点10：DuplicateQueryRollbackObserver的实现**

```python
class DuplicateQueryRollbackObserver:
    """检测重复的web_search查询并回滚"""
    
    async def on_llm_response(self, ctx: TurnContext) -> Intervention | None:
        # 构建去重键
        turn_keys = []
        for tc in ctx.tool_calls:
            if tc.get("name") == "web_search":
                q = tc.get("args", {}).get("q", "")
                turn_keys.append(f"web_search_{q}")
        
        # 检测重复
        for key in turn_keys:
            if key in self._seen_queries:
                # 回滚：移除最后一条消息，重新生成
                return Intervention(
                    pop_last_message=True,
                    continue_to_next_turn=True,
                    inject_messages=["Please try a different search query."]
                )
        
        # 记录已见查询
        for key in turn_keys:
            self._seen_queries[key] = self._seen_queries.get(key, 0) + 1
        
        return None
```

**关键理解：**
1. **回滚机制**：通过pop_last_message + continue_to_next_turn实现
2. **去重策略**：按tool_name + query构建去重键
3. **连续回滚限制**：避免无限回滚循环

---

## 五、评估系统学习

### 5.1 基准测试架构

**学习点11：数据集注册机制**

```python
@dataclass(frozen=True)
class DatasetConfig:
    """数据集配置"""
    name: str               # 人类可读名称
    key: str                # 目录名
    jsonl: str = "standardized_data.jsonl"
    default_pipeline: str = "react_base"
    id_field: str = "id"
    question_field: str = "question"
    answer_field: str = "answer"
```

**关键理解：**
1. **声明式配置**：通过配置文件定义数据集
2. **自动发现**：families目录下的模块自动注册
3. **可扩展**：可以轻松添加新数据集

### 5.2 LLM-as-Judge

**学习点12：LLM评估器的设计**

```python
JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

extracted_final_answer: The final exact answer extracted from the [response].

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer], otherwise 'no'.
"""

async def verify_browsecomp(question, target, predicted):
    """10次重试，处理NOT_ATTEMPTED"""
    prompt = JUDGE_PROMPT.format(
        question=question, correct_answer=target, response=predicted
    )
    
    for attempt in range(10):
        verdict = await call_judge(prompt)
        if verdict != "NOT_ATTEMPTED":
            return verdict
        await asyncio.sleep(5.0)
    
    return "NOT_ATTEMPTED"
```

**关键理解：**
1. **结构化提示**：明确的评估标准和输出格式
2. **重试机制**：处理LLM输出不稳定的情况
3. **容错设计**：NOT_ATTEMPTED表示无法判断

---

## 六、工程实践学习

### 6.1 环境配置

**学习点13：环境变量管理**

```bash
# .env 文件结构
# Agent模型配置
OPENAI_API_KEY="empty"           # 本地部署时可以为空
OPENAI_BASE_URL="http://localhost:1234/v1"  # SGLang服务地址
OPENAI_MODEL="Apodex-1.0-0.8B-SFT"         # 模型名称

# Judge模型配置
JUDGE_API_KEY="your-openai-key"  # 用于评估的LLM
JUDGE_BASE_URL="https://api.openai.com/v1"

# 工具API配置
SERPER_API_KEY="your-serper-key"  # Web搜索
JINA_API_KEY="your-jina-key"      # 网页抓取
E2B_API_KEY="your-e2b-key"        # 代码沙箱
```

**关键理解：**
1. **分离配置**：Agent模型和Judge模型可以使用不同的LLM
2. **本地部署**：SGLang服务可以使用空API密钥
3. **安全性**：敏感信息不提交到代码仓库

### 6.2 SGLang服务部署

**学习点14：SGLang启动参数**

```bash
python3 -m sglang.launch_server \
  --model-path ./models/Apodex-1.0-0.8B-SFT \
  --tp 1 \                    # 张量并行度
  --host 0.0.0.0 \            # 监听地址
  --port 1234 \               # 监听端口
  --context-length 32768 \    # 最大上下文长度
  --tool-call-parser qwen3_coder \  # 工具调用解析器
  --reasoning-parser qwen3    # 推理解析器
```

**关键理解：**
1. **张量并行(tp)**：将模型分布到多张GPU上
2. **上下文长度**：影响显存使用和性能
3. **解析器选择**：需要与模型的输出格式匹配

### 6.3 评估流程

**学习点15：完整评估流程**

```bash
# 1. Smoke test (验证环境)
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile default \
  --limit 1 \
  --concurrency 1 \
  --out ./tmp/smoke

# 2. 小规模测试 (验证功能)
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile default \
  --limit 10 \
  --concurrency 2 \
  --out ./tmp/test

# 3. 完整评估 (获取结果)
uv run python -m benchmarks.runner.run_subprocess \
  --benchmark browsecomp \
  --pipeline react_base \
  --profile keep5 \
  --runs 5 \
  --concurrency 30 \
  --out ./results/browsecomp

# 4. 查看进度
uv run python -m benchmarks.runner.check_progress ./results/browsecomp
```

**关键理解：**
1. **渐进式验证**：从小规模开始，逐步扩大
2. **多次运行**：评估结果的稳定性
3. **并发控制**：平衡速度和资源使用

---

## 七、性能优化学习

### 7.1 显存优化

**学习点16：显存优化策略**

```bash
# 1. 使用量化
--quantization fp8  # 将FP16量化为FP8，显存减半

# 2. 增加张量并行度
--tp 8  # 将模型分布到8张GPU

# 3. 减少上下文长度
--context-length 131072  # 从262144减少到131072

# 4. 使用keep5 profile
# keep_tool_result: 5  # 只保留最近5个工具结果
```

**关键理解：**
1. **量化权衡**：FP8会略微降低精度，但显著减少显存
2. **张量并行**：tp=8时每卡显存约为模型大小的1/8
3. **上下文长度**：更长的上下文需要更多显存

### 7.2 推理优化

**学习点17：推理优化策略**

```python
# 1. 批处理工具调用
# 多个工具调用并行执行
tool_results = await asyncio.gather(*[
    execute_tool(tc) for tc in tool_calls
])

# 2. 流式输出
# 使用stream减少首token延迟
async for delta in llm.stream(messages):
    process_delta(delta)

# 3. 缓存常见查询
# 缓存web_search结果
if query in cache:
    return cache[query]
```

**关键理解：**
1. **并行执行**：工具调用可以并行，减少等待时间
2. **流式输出**：减少用户感知的延迟
3. **缓存策略**：避免重复的API调用

### 7.3 评估优化

**学习点18：评估优化策略**

```bash
# 1. 增加并发数
--concurrency 30  # 根据GPU显存调整

# 2. 使用多个runs
--runs 5  # 并行运行5次，获取统计意义

# 3. 跳过已完成的问题
# 框架自动跳过已有result.json的问题

# 4. 使用keep5 profile
--profile keep5  # 减少token使用，加快评估
```

**关键理解：**
1. **并发权衡**：更高的并发需要更多显存
2. **多次运行**：提高结果的统计意义
3. **断点续传**：失败的问题可以单独重跑

---

## 八、调试技巧学习

### 8.1 日志分析

**学习点19：日志分析技巧**

```bash
# 1. 查看评估进度
uv run python -m benchmarks.runner.check_progress ./results/browsecomp

# 2. 分析错误日志
grep -i "error\|timeout\|failed" ./results/browsecomp/trials/*/agent.log

# 3. 统计工具调用
grep "tool_call" ./results/browsecomp/trials/*/agent.log | wc -l

# 4. 分析特定问题
cat ./results/browsecomp/trials/Q001/agent.log
```

**关键理解：**
1. **进度监控**：定期检查评估进度
2. **错误定位**：通过日志定位问题
3. **性能分析**：统计工具调用成功率

### 8.2 结果分析

**学习点20：结果分析技巧**

```python
import json
from pathlib import Path

def analyze_results(results_dir):
    """分析评估结果"""
    results_path = Path(results_dir) / "results.json"
    with open(results_path) as f:
        data = json.load(f)
    
    # 基本统计
    print(f"总问题数: {data['total']}")
    print(f"正确数: {data['correct']}")
    print(f"准确率: {data['accuracy']:.2%}")
    
    # 耗时分析
    durations = [r['duration_seconds'] for r in data['results']]
    print(f"平均耗时: {sum(durations)/len(durations):.1f}s")
    print(f"最大耗时: {max(durations):.1f}s")
    
    # 错误分析
    errors = [r for r in data['results'] if r.get('error')]
    print(f"错误数: {len(errors)}")
    for error in errors[:5]:  # 显示前5个错误
        print(f"  - {error['question_id']}: {error['error']}")
```

**关键理解：**
1. **准确率分析**：评估模型的整体性能
2. **耗时分析**：识别性能瓶颈
3. **错误分析**：定位和解决问题

---

## 九、常见问题与解决方案

### 9.1 显存不足

**问题**：模型加载或推理时显存不足

**解决方案**：
```bash
# 1. 使用量化
--quantization fp8

# 2. 增加张量并行度
--tp 8

# 3. 减少上下文长度
--context-length 131072

# 4. 减少并发数
--concurrency 10
```

### 9.2 工具调用失败

**问题**：web_search或web_fetch调用失败

**解决方案**：
1. 检查API密钥是否正确
2. 检查网络连接
3. 调整超时时间
4. 实现重试机制

### 9.3 评估超时

**问题**：单个问题评估超时

**解决方案**：
```yaml
# 调整profile配置
agent:
  tool_timeout_s: 1800  # 增加工具超时
  llm_timeout_s: 1200   # 增加LLM超时
  main_max_turns: 300   # 减少最大轮次
```

### 9.4 结果不一致

**问题**：多次运行结果差异较大

**解决方案**：
1. 使用固定随机种子
2. 增加评估轮数
3. 分析方差来源
4. 检查模型稳定性

---

## 十、学习资源

### 10.1 官方资源

- **GitHub仓库**: https://github.com/ApodexAI/AgentHarness
- **HuggingFace模型**: https://huggingface.co/collections/apodex
- **技术报告**: http://www.apodex.com/pdf/20260608

### 10.2 相关技术

- **SGLang**: https://github.com/sgl-project/sglang
- **ReAct论文**: https://arxiv.org/abs/2210.03629
- **Toolformer**: https://arxiv.org/abs/2302.04761

### 10.3 工具文档

- **OpenAI API**: https://platform.openai.com/docs
- **Serper API**: https://serper.dev/documentation
- **Jina API**: https://jina.ai/documentation

---

## 十一、总结与反思

### 11.1 关键学习点

1. **架构设计**：子进程隔离、观察者模式、声明式配置
2. **工具系统**：多格式解析、自动推断、可扩展设计
3. **消息压缩**：Keep-Last-N策略、上下文溢出保护
4. **评估系统**：LLM-as-Judge、多次运行、断点续传
5. **性能优化**：量化、张量并行、批处理

### 11.2 实践建议

1. **渐进式验证**：从小模型开始，逐步扩大
2. **日志驱动**：通过日志定位和解决问题
3. **配置优先**：通过配置调整行为，而不是修改代码
4. **社区支持**：利用开源社区的资源和经验

### 11.3 未来方向

1. **自定义工具**：添加领域特定的工具
2. **自定义评估**：设计新的评估指标
3. **性能优化**：进一步优化推理速度
4. **多Agent系统**：扩展到多Agent协作

---

*学习记录时间：2026-06-28*
*硬件配置：8x NVIDIA RTX 4090 (24GB/卡)*