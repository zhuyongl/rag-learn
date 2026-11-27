# 星云智算 API 网关（NebulaGateway）技术指南 v3.2

> 适用范围：星云智算平台（NebulaCloud）所有接入推理服务与模型托管 API 的开发者。
> 最后更新：2026-04-15

## 1. 架构概述

星云智算 API 网关（NebulaGateway）负责统一承接外部 HTTPS/gRPC 流量，提供鉴权、动态限流、灰度路由、熔断降级与全链路追踪能力。所有进入推理集群的请求必须携带有效的 `Authorization: Bearer <NEBULA_API_KEY>` 请求头，并在网关层完成租户配额核验。

网关采用双层限流架构：边缘节点执行令牌桶（Token Bucket）毫秒级突发控制，中心控制面基于分布式滑动窗口执行分钟级配额统计。当租户同时触发边缘突发限制与中心窗口限制时，网关优先返回中心窗口的 `Retry-After` 建议等待秒数。

## 2. 套餐配额与超时规格

不同订阅等级的租户在并发连接数、每分钟请求数（RPM）、每分钟 Token 吞吐（TPM）与默认超时配置上存在显著差异，具体规格见下表：

| 订阅套餐 | 最大并发连接 | RPM 限额 | TPM 限额 | 默认同步超时 | 流式首字超时 (TTFT) | 冷却窗口 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 体验版（Free） | 5 | 30 | 60,000 | 30 秒 | 15 秒 | 60 秒 |
| 标准版（Standard） | 50 | 600 | 1,200,000 | 60 秒 | 20 秒 | 30 秒 |
| 企业版（Enterprise） | 500 | 4,800 | 15,000,000 | 120 秒 | 25 秒 | 15 秒 |
| 专属独享版（Dedicated） | 自定义（最高 5,000） | 无硬上限 | 物理卡上限 | 300 秒 | 30 秒 | 5 秒 |

**特别例外说明**：
1. 上述“默认同步超时”仅适用于普通 HTTP REST 请求。对于开启了 **WebSocket 双向实时语音流** 或 **Batch 异步批量推理** 的接口，默认连接保活上限自动放宽至 **900 秒**，不受表中 30~300 秒同步超时限制。
2. 企业版租户如果开启了“弹性突发包（Burst-Pack）”插件，在业务高峰期允许在 3 分钟内临时超额使用 **1.5 倍 RPM**，但超额部分按标准单价的 1.3 倍计费。

## 3. 灰度发布与流量染色配置

为了在不中断线上业务的情况下切换底层模型版本，NebulaGateway 支持基于自定义请求头进行按权重或按用户标签的灰度分流。

核心控制请求头如下：
- `X-Nebula-Canary-Weight`：取值 `0` 到 `100` 的整数，指定路由至灰度模型版本（Canary Pool）的流量百分比。
- `X-Nebula-Tenant-Group`：指定白名单租户分组（如 `beta-vip`），命中白名单时忽略权重参数直接路由至新版本。
- `X-Nebula-Trace-Mode`：设为 `verbose` 时，响应头将附带 `X-Nebula-Matched-Node` 和 `X-Nebula-Queue-Ms` 诊断耗时信息。

### 3.1 YAML 路由策略示例

```yaml
apiVersion: gateway.nebulacloud.io/v3
kind: CanaryRoutePolicy
metadata:
  name: llm-inference-canary
  namespace: prod-inference
spec:
  service: nebula-chat-v4
  baselinePool:
    modelVersion: "4.1.0-stable"
    weight: 85
  canaryPool:
    modelVersion: "4.2.0-rc1"
    weight: 15
    overrideHeader: "X-Nebula-Tenant-Group"
    overrideValues:
      - "internal-qa"
      - "beta-vip"
  circuitBreaker:
    consecutive5xxErrors: 12
    ejectDurationSeconds: 45
    fallbackToBaseline: true
```

### 3.2 Python SDK 鉴权与重试最佳实践

在客户端调用时，强烈建议对 `429` 和 `503` 错误实施带随机抖动（Jitter）的指数退避重试，避免瞬时重放风暴压垮租户剩余配额：

```python
import random
import time
import httpx

def call_nebula_api(url: str, api_key: str, payload: dict, max_retries: int = 3) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Nebula-Trace-Mode": "verbose",
    }
    for attempt in range(max_retries):
        resp = httpx.post(url, json=payload, headers=headers, timeout=60.0)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 503):
            retry_after = float(resp.headers.get("Retry-After", 2 ** attempt))
            jitter = random.uniform(0.1, 0.5)
            time.sleep(retry_after + jitter)
            continue
        resp.raise_for_status()
    raise RuntimeError("Exceeded max retries for NebulaGateway")
```

## 4. 常见错误码排查手册

当网关拦截请求或后端推理引擎异常时，响应体中的 `error.code` 字段会返回标准错误码：

- **`ERR_AUTH_3104`（密钥范围越界）**：API Key 本身有效且未过期，但该密钥绑定了 IP 白名单或限定了仅可调用 Embedding 接口，而当前请求尝试访问 Chat 或 Fine-Tune 接口。排查方法：前往控制台“访问控制 → 密钥作用域”勾选对应权限，无需重新生成密钥。
- **`ERR_GW_4209`（滑动窗口配额耗尽）**：租户在最近 60 秒内的 RPM 或 TPM 超出套餐阈值，网关触发硬限流并返回 HTTP 429。请注意：若在冷却窗口内持续高频重试，惩罚计时器不会重置，但连续 5 分钟触发 `ERR_GW_4209` 超过 200 次将自动进入 10 分钟的“静默降级队列”。
- **`ERR_ROUTE_5081`（灰度池熔断回退失败）**：灰度池连续出现 5xx 异常触发熔断，且策略中 `fallbackToBaseline` 被显式设为 `false`，导致网关无法自动切回稳定池。建议生产环境始终保持 `fallbackToBaseline: true`。
- **`ERR_CTX_4138`（上下文超长拦截）**：请求携带的 Prompt 与历史消息总 Token 数超过了目标模型的最大上下文窗口（例如标准对话模型上限为 128K）。网关会在请求进入 GPU 队列前直接拒绝，不计入 TPM 扣费。
