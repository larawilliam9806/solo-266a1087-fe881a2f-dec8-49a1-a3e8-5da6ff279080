# 分布式梯度聚合 API（单训练任务）

多卡混合精度训练的单任务聚合服务。各卡把**平均梯度分片**和**本卡样本数**按训练步上报；
收齐所有卡的所有分片后，按样本数加权做一次 SGD 更新。任一卡上报当前步梯度溢出，
整步在所有卡上跳过，权重不变。

为减少大分片的上行流量，`/submit` 支持可选的 **int8 上报**：分片以 Base64 有符号字节
加缩放系数传输，服务端解码为 `scale × int8` 后照常按样本数加权聚合；同一步内浮点与
int8 分片可以混用。

纯 Python 实现：FastAPI + NumPy，无外部数据库，状态全部在进程内存中。

## 语义约定

| 主题 | 行为 |
| --- | --- |
| 乱序 | 上报可任意乱序，按 `(step, card_id, shard_id)` 归位 |
| 重传 | 同一卡同一片只计一次；重复上报返回 `duplicate`，先到的内容生效（first-wins），与浮点/int8 编码无关 |
| 溢出 | 任一卡对当前步上报 `overflow=true`：清空本步缓冲、权重不变、立即推进到下一步 |
| 迟到旧步 | 属于旧步的普通分片一律拒绝（`409 stale_step`）；被跳过步的溢出通知保持幂等 |
| 未来步 | 上报步号大于当前步，拒绝（`409 future_step`），不影响当前状态 |
| 内存上限 | 内存只保留当前步的分片，最多 `num_cards × num_shards` 条；步进时整批释放 |
| 权重发布 | 每次 SGD 更新构造不可变新版本并原子切换；跳过步不发布新版本 |
| 下载快照 | `/weights` 在请求开始时拷贝当前最新整版权重，之后更新立即发布，无须等下载结束 |
| int8 上报 | `gradient_int8`（Base64 有符号字节，每元素一字节）+ 正 `scale`；解码为 `scale × int8` 后与浮点分片走同一条聚合路径，同一步可混用 |
| int8 残差 | 训练端量化前先叠加同卡同一片的旧残差，量化输入减去解码值作为本次残差；权重发布后才结转，溢出跳步保留旧残差，同一步最多结转一次 |

加权聚合（每个分片独立计算）：

```
agg[shard] = Σ_card gradient[card,shard] * sample_count[card] / Σ_card sample_count[card]
w_new      = w_published - learning_rate * agg
```

## 本地配置

配置文件路径由环境变量 `AGG_CONFIG_PATH` 指定，默认 `config/task.json`：

```json
{
  "num_cards": 4,
  "shard_size": 2,
  "learning_rate": 0.1,
  "initial_weights": { "values": [1.0, 2.0, 3.0, 4.0] }
}
```

- `num_cards`：卡数（正整数）
- `shard_size`：每个分片长度（正整数；权重总长度必须能被它整除）
- `learning_rate`：学习率（正数）
- `initial_weights`：初始权重，三种写法
  - `{"values": [...]}`：直接给一维数组
  - `{"shape": 100, "fill": 0.0}`：按形状和填充值生成
  - `{"file": "weights.npy"}`：从相对/绝对路径的 `.npy` 文件加载（相对配置文件目录）

## 启动

### Docker Compose

```bash
docker compose up --build
```

配置目录以只读卷挂载进容器，改卡数/权重/分片/学习率后重启即可，无需重新构建镜像。
单 uvicorn worker 是有意为之：任务状态在进程内存中，多 worker 会各自持有独立状态。

### 本地运行

```bash
pip install -r requirements.txt
AGG_CONFIG_PATH=config/task.json uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动后交互文档在 `http://localhost:8000/docs`。

## API

### `POST /submit`

上报一个梯度分片或一次溢出通知。

普通分片（浮点，向后兼容）：

```json
{
  "step": 0,
  "card_id": 2,
  "shard_id": 0,
  "sample_count": 128,
  "gradient": [0.13, -0.07]
}
```

int8 分片（可选，省上行流量）：

```json
{
  "step": 0,
  "card_id": 2,
  "shard_id": 0,
  "sample_count": 128,
  "gradient_int8": "gfw=",
  "scale": 0.001023622
}
```

- `gradient_int8`：标准 Base64 编码的**有符号 int8 原始字节**，每元素一个字节（补码），
  解码后长度必须等于 `shard_size`
- `scale`：正的有限浮点数；服务端重建 `gradient = scale × int8_bytes`（float64）
- 两种编码二选一：同时给 `gradient` 和 `gradient_int8` 返回 `422 ambiguous_gradient`；
  int8 缺 `scale` 返回 `422 missing_scale`；`scale ≤ 0` 或非有限返回 `422 bad_scale`；
  浮点分片带 `scale` 返回 `422 unexpected_scale`；Base64 非法返回 `422 bad_int8_encoding`；
  解码长度不符返回 `422 bad_gradient_length`
- 解码后的分片与浮点分片共用同一缓冲与加权逻辑，**同一步可混用**，first-wins 规则不变

溢出通知（`gradient` / `gradient_int8` / `sample_count` 可省略）：

```json
{ "step": 0, "card_id": 2, "shard_id": 0, "overflow": true }
```

响应 `200`，`status` 取值：

- `accepted`：分片已收，本步尚未齐
- `duplicate`：重复上报，原内容保留
- `updated`：本卡本片收齐了全步，已完成一次加权 SGD 并发布新权重版本
- `skipped`：溢出导致整步跳过，已推进到下一步

错误：`409 stale_step` / `409 future_step` / `422` 各类参数与数值校验错误。

### `GET /status`

训练端查询当前步进度与上一步结果：

```json
{
  "current_step": 1,
  "received_shards": 3,
  "expected_shards": 8,
  "overflow_cards": [],
  "weights_version": 1,
  "num_cards": 4,
  "num_shards": 2,
  "last_result": {
    "step": 0,
    "skipped": false,
    "num_cards": 4,
    "total_samples": 512,
    "old_version": 0,
    "new_version": 1
  }
}
```

跳过步的 `last_result.skipped` 为 `true`，其余可空字段为 `null`。

### `GET /weights`

返回请求开始时最新的**整版**权重（JSON 数组 + 版本号）。响应载荷是独立拷贝，
下载进行中发布的下一次更新不会改变本响应，也不会被下载阻塞。

### `GET /weights.npy`

同样的快照语义，返回 NumPy `.npy` 二进制，版本号在响应头 `X-Weights-Version`。

### `GET /health`

存活探针，附带当前步与版本摘要。

## 训练端 int8 残差协议

`examples/training_client.py` 全部用 int8 上报，并在训练侧维护每卡每片的残差：

1. 量化前，把同卡同一片从上一步结转的**旧残差**叠加到本步梯度上，作为量化输入；
2. 按无符号对称刻度 `scale = max|x| / 127` 量化到 `[-127, 127]` 的有符号字节，
   **量化输入减去服务端解码值**（`scale × int8`）作为本次残差暂存；
3. 通过 `/submit` 或 `/status` 确认本步**已发布**（出现新的权重版本）后，才把暂存残差
   结转到下一步；若本步因溢出**跳过**，则丢弃暂存残差、保留旧残差；
4. 同一卡同一片每步只量化一次，因此残差**同一步最多结转一次**；
5. 上报超时需要重试时，**沿用原报文逐字重传**——客户端不为重传重新量化，也不缓存
   全精度梯度；重传命中 first-wins（`duplicate`）或步进后的 `stale_step` 都视为已确认；
6. 客户端必须通过 `/submit` 的终态响应（`updated` / `skipped`）或轮询 `/status`
   确认本步发布或跳过后，才发送下一步的任何分片。

客户端依赖（服务镜像不需要）：

```bash
pip install -r examples/requirements-client.txt
python examples/training_client.py http://localhost:8000
```

## 测试

```bash
pip install pytest httpx
python3 -m pytest tests/ -v
```

覆盖：完整加权更新、乱序、重传幂等/first-wins、并发重传、溢出全卡跳过、
溢出通知竞态、迟到旧步无效、未来步拒绝、参数校验、权重快照隔离、npy 下载、
配置加载与校验，以及 int8 解码、纯 int8/浮点混聚、int8 重传 first-wins、
int8 校验错误码、客户端残差结转/溢出保留/同步一次/超时原文重传。

## 目录结构

```
app/
  config.py       本地配置加载与校验
  schemas.py      请求模型与 int8 Base64 解码
  aggregator.py   聚合核心（内存状态、加权 SGD、溢出/跳步、int8/浮点混用）
  main.py         FastAPI 路由与异常处理
config/task.json  单任务配置
examples/
  training_client.py        int8 上报 + 残差结转的示例训练客户端
  requirements-client.txt   客户端依赖（requests/numpy）
tests/            pytest 测试（含 int8 服务端与客户端残差协议用例）
Dockerfile
docker-compose.yml
```
