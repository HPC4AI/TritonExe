# Triton Puzzles 分析报告

## 1. tl函数分类整理

### Point-wise 函数（逐元素操作）

| 函数 | 应用场景 | Puzzle | 说明 |
|------|----------|--------|------|
| `+`（加法） | 基础计算 | P1,P2,P3,P4 | 标量/向量加法 |
| `*`（乘法） | 基础计算 | P5,P6,FlashAtt | Hadamard乘 |
| `tl.where(cond,x,y)` | 条件赋值 | P5,P6,P9 | if-else数值选择 |
| `tl.maximum(a,b)` | 最大值 | Softmax2路合并 | P8 |
| `tl.arange(start,end)` | 索引生成 | 所有Puzzle | 生成[0,B)范围索引 |
| `tl.zeros(shape,dtype)` | 初始化0 | P7,P9,P11 | 累加器/输出初始化为0 |
| `tl.full(shape,val,dtype)` | 初始化常量 | P9 | 初始化数组为指定值（如-inf） |
| `tl.exp2(x)` | 2^x指数运算 | P8,P9 | 替代exp，Triton推荐 |

### 规约函数（Reduction）

| 函数 | 应用场景 | Puzzle | 说明 |
|------|----------|--------|------|
| `tl.sum(x,axis=-1)` | 求和 | P7,P8,P9 | 归约指定轴，axis=-1表示axis=1 |
| `tl.max(x,axis=-1)` | 最大值 | P8,P9 | 实时规约找最大值 |

### 矩阵计算函数

| 函数 | 应用场景 | Puzzle | 说明 |
|------|----------|--------|------|
| `tl.dot(x,y)` | 矩阵乘法 | P11 | GEMM分块计算，(M,K) @ (K,N) -> (M,N) |

### 内存操作函数

| 函数 | 应用场景 | Puzzle | 说明 |
|------|----------|--------|------|
| `tl.load(ptr,mask=None,other=0)` | 内存加载 | 所有Puzzle | `other`必须指定，否则默认行为可能不符合预期 |
| `tl.store(ptr,value,mask=None)` | 内存存储 | 所有Puzzle | 无条件mask全量存储 |

### 程序控制函数

| 函数 | 应用场景 | Puzzle | Block分布 |
|------|----------|--------|-----------|
| `tl.program_id(0)` | 获取程序块ID轴0 | D4,P2,P7,P8,P9 | 1D分布 |
| `tl.program_id(1)` | 获取程序块ID轴1 | P4,P5,P6,P11 | 2D分布 |
| `tl.program_id(2)` | 获取程序块ID轴2 | P11 | 3D分布 |

### 特殊常量&编译时参数

| 名称 | 类型 | 值 | 用途 |
|------|------|-----|------|
| `B0: tl.constexpr` | 编译时常量 | 通常为16/32/64等2^n | Block大小 |
| `log2_e` | 浮点常数 | 1.44269504 | exp(x) = 2^(log2_e*x) |
| `float('inf')` | 特殊值 | float('inf') | 数值稳定性（掩码-∞） |
| `N0,N1,N2,MID` | 参数 | 由spec指定 | Tensor各轴尺寸 |

## 2. 已完成的Tritron Kernel分析

### 基础操作（单Block, 1D分布）

| Kernel | 公式 | 并行思想 | tl函数 | 可能出错点 |
|--------|------|----------|--------|------------|
| **D1 - demo1** | `x = load(ptr+range, mask=range<5)` | Single Block单Block加载 | `tl.arange(0,8)`生成索引<br>`tl.load(ptr+range,mask)` | 忘记`range<5`的mask条件 |
| **D3 - demo3** | `store(ptr+range,10,mask=range<5)` | Single Block单Block存储 | 同上 | 忘记mask导致写入越界 |
|
| **P1 - add_kernel** | `z_i = x_i + 10`<br>`i ∈ [0,B0)` | Single Block全处理 | `tl.arange(0,B0)`<br>`tl.load(ptr+off_x)` | 缺少mask（B0=N0时可不写） |

### Block分布（1D, 多Block并行）

| Kernel | 公式 | 并行思想 | tl函数 | 可能出错点 |
|--------|------|----------|--------|------------|
| **D4 - demo4** | `x = load(ptr+ Range)`<br>`Range = [0,8)+pid*8` | Block分区处理数据块 | `pid = program_id(0)`<br>`range = arange(0,8)+pid*8`<br>`load(ptr+range,mask=range<20)` | 忘记mask边界检查导致越界 |
| **P2 - add_mask2_kernel** | `z_i = x_i + 10`<br>`i ∈ [0,199)` | Block分区+mask边界检查 | `pid = prog_id(0)`<br>`offset = pid*B0 + arange(0,B0)`<br>`mask = offset < N0` | 忘记边界mask导致最后一块访问越界 |

### 2D Block（Broadcast）

| Kernel | 公式 | 并行思想 | tl函数 | 可能出错点 |
|--------|------|----------|--------|------------|
| **P3 - add_vec_kernel** | `z_{j,i} = x_i + y_j`<br>`i ∈ [0,31], j ∈ [0,31]` | 广播Broadcast<br>`z = y[:None]+x[None,:]` | `off_x = arange(0,B0)`<br>`off_y = arange(0,B1)`<br>`off_z = off_y[:,None]*B0 + off_x[None,:]` | 1) 忘记维度扩张None<br>2) z_indx公式错误 |
| **P4 - add_vec_block_kernel** | `同上 N0=100,N1=90` | 2D Block分布<br>`pid_x,y = prog_id(0,1)` | `pid_x,y = prog_id(0,1)`<br>`offset_x = pid_x*B0+arange(0,B0)`<br>`mask_x = offset_x<N0`<br>`offset_z = offset_y[:,None]*N0 + offset_x[None,:]`<br>`mask_z = mask_y[:,None] & mask_x[None,:]` | 1) mask_z广播&<br>2) offset_z使用N0而非B0<br>3) 忘记mask_x或mask_y |

### 激活与反向传播

| Kernel | 公式 | 并行思想 | tl函数 | 可能出错点 |
|--------|------|----------|--------|------------|
| **P5 - mul_relu_block_kernel** | `z = relu(x * y)`<br>`relu(t) = max(0,t)` | Block双轴分布+where选择<br>`where(z>0,z,0)` | `z = y[:,None]*x[None,:]`<br>`z = where(z>0,z,0)` | 忘记where实现relu<br>条件应为`z>0`而非`z<0` |
| **P6 - mul_relu_block_back_kernel** | `f = relu(x_{j,i} * y_j)`<br>`df/dx = dout * f'(x)`<br>`where(f>0, dout*y, 0)` | 2D Block+链式法则<br>`df/dx = dout * df/df * df/dx` | `x_tile = load(x_ptr+offset_ij,mask)`<br>`y = load(y_ptr+offset_j,mask)`<br>`f = x_tile * y[:,None]`<br>`out = where(f>0, z_tile*y[:,None], 0)` | z_tile是dout |

### 规约（Loop累加）

| Kernel | 公式 | 并行思想 | tl函数 | 可能出错点 |
|--------|------|----------|--------|------------|
| **P7 - sum_kernel** | `z_i = Σ_{j=0}^{T-1} x_{i,j}`<br>`i ∈ [0,N0), T=200` | Block分布+分段累加 | `accumulator = zeros([B1],f32)`<br>`for block_j in [0,T,B1]`:<br>`cols = block_j + arange(0,B1)`<br>`mask = cols<T`<br>`accumulator += load(x_ptr+i*T+cols,mask)`<br>`sum = tl.sum(accumulator,axis=0)` | 忘记初始化accumulator<br>循环用+=而非累加<br>忘记mask |
| **P8 - softmax_kernel** | `z_{i,j} = exp(x_{i,j}-m)/Σexp(x_{i,k}-m)` | Online Softmax优化 | 1) Loop1: 找max+exp_sum<br>`new_x_max = maximum(x_max, tl.max(x))`<br>`new_x_exp = exp2(log2e*(x-new_max))`<br>`factor = exp2(log2e*(old_max-new_max))`<br>`x_exp_sum = sum(new_x_exp) + x_exp_sum * factor`<br>2) Loop2: 归一化<br>`x_norm = x_exp / x_exp_sum` | 1) factor错误写成乘法<br>2) 忘记先算max再算exp<br>3) Loop2漏掉mask |
| **P9 - flashatt_kernel** | `z_i = Σ softmax(q_i*k)_j * v_j` | Online Attention | 维护状态: max,sum,outsum<br>Loop: k,v分块处理<br>- `qk_max_new = maximum(tl.max(s_ij,axis=1),qk_max)`<br>- `s_exp_ij = exp2(log2e*(s_ij-qk_max_new))`<br>- `factor = exp2(log2e*(qk_max-qk_max_new))`<br>更新:<br>- `exp_sum = exp_sum*factor + sum(s_exp_ij,axis=1)`<br>- `out_sum = out_sum*factor + sum(s_exp_ij*v_j,axis=1)`<br>最终:<br>- `out_sum = out_sum/exp_sum` | 1) diff_max=qk_max-qk_max_new<br>2) 忘记factor旧值递归<br>3) v_j也要mask<br>4) exp_sum/out_sum初始值错误 |

### 高级计算（3D分布）

| Kernel | 公式 | 并行思想 | tl函数 | 可能出错点 |
|--------|------|----------|--------|------------|
| **P11 - dot_kernel** | `z_{i,j,k} = Σ_{l} x_{i,j,l} * y_{i,l,k}`<br>`i ∈ [0,N2), j ∈ [0,N0), k ∈ [0,N1), l ∈ [0,MID)` | 3D Block+分块GEMM | 1) `pid_m,n,b = prog_id(0,1,2)`<br>2) batch偏移:<br>`off_batch_x = pid_b * N0 * MID` 等<br>3) 块内偏移:<br>`offs_m = pid_m*B0 + arange(0,B0)` 等<br>4) 初始化:<br>`z = zeros((B0,B1),f32)`<br>5) Loop l: `for l in [0,MID,B_MID]`:<br>`offs_k = l + arange(0,B_MID)`<br>`mask_k,m,n`<br>`off_x_2d = off_batch_x + offs_m[:,None]*MID + offs_k[None,:]`<br>`x = load(x_ptr+off_x_2d,mask_m&mask_k)`<br>`y = load(y_ptr+off_y_2d,mask_k&mask_n)  `<br>`z += dot(x,y)`<br>6) 存储z | 1) batch偏移写错乘积因子<br>2) `off_x_2d`公式忘记2D展开<br>3) `mask`广播写错维度<br>4) `dot`输入x,y顺序错误<br>5) B_MID循环一次处理不全<br>6) 存储时mask忘记写 |

### 未完成

| Kernel | 公式 | 问题 | 难点 |
|--------|------|------|------|
| **P10 - conv2d_kernel** | `z_{i,j,l} = Σ_{oj,ol} k_{oj,ol}*x_{i,j+oj,l+ol}` | 已加框架但空实现 | 需实现padding访问和2D滑动窗循环 |
| **P12 - quant_dot_kernel** | `z = Σ scale*(weight-offset) * act` | 空实现 | 需解压4bit数据<br>按group算scale-offset |

---

---

## 2. 题目与并行优化思想

### 概览

| Puzzle | 公式 | 并行思想 | 实现方式 |
|-------|------|----------|----------|
| D1-Demo1 | `load(mask=[0..7] < 5)` | 单Block连续访问 | `arange+mask` |
| D2-Demo2 | `range = i*4 + j`<br>`mask = (i<4) & (j<3)` | 2D Block级 | 二维索引 |
| D3-Demo3 | `store(10, range<5)` | 单Block存储 | mask写保护 |
| D4-Demo4 | `range = [0..7] + pid*8`<br>`mask = range < 20` | Block并行 | PID分布 |

### 题目1-3: 基础

| Puzzle | 公式 | 并行思想 |
|--------|------|----------|
| **P1**<br>逐元素加 | `z_i = 10 + x_i`<br>`i ∈ [0..31]` | 单Block全量处理<br>`arange(0,32)` |
| **P2**<br>分块加法 | `z_i = 10 + x_i`<br>`i ∈ [0..199]` | Block级并行<br>`pid = prog_id(0)`<br>`mask = pid*B0+[0,B0) < N` |
| **P3**<br>外积加法 | `z_{j,i} = x_i + y_j`<br>`i ∈ [0..31], j ∈ [0..31]` | 广播+Broadcast<br>`z = y[:None] + x[None,:]`<br>`zidx = i*B1 + j` |

### 题目4-6: 广播与激活

| Puzzle | 公式 | 并行优化 |
|--------|------|----------|
| **P4**<br>二维分块外积 | `z_{j,i} = x_i + y_j`<br>`i ∈ [0..99], j ∈ [0..89]` | 双Block并行<br>`pid_x,y = prog_id(0,1)`<br>`mask = (offset_x<N0) & (offset_y<N1)` |
| **P5**<br>ReLU外积 | `z_{j,i} = relu(x_i * y_j)` | Block双并行+激活<br>`z = where(z>0, z, 0)` |
| **P6**<br>反向传播 | `f = relu(x_{j,i} * y_j)`<br>`df/dx = f' * dz` | Block双并行+链式法则<br>`out = where(pos_mask, dz*y, 0)` |

### 题目7-9: 规约和Attention

| Puzzle | 公式 | 并行优化 |
|--------|------|----------|
| **P7**<br>长向量求和 | `z_i = Σ_{j=0}^{T} x_{i,j}`<br>`i ∈ Batches` | Block并行累加<br>`pid = prog_id(0)`<br>`for seg in [0,T,B1]`<br>`accum += load(seg)` |
| **P8**<br>Softmax | `z_{i,j} = exp(x_{i,j}-m)/Σexp(x_{i,k}-m)` | Online Softmax优化<br>`Loop1: 求max+sum`<br>`Loop2: 归一化`<br>`factor = exp2(old_max-new_max)`递归 |
| **P9**<br>FlashAttention | `z_i = Σ softmax(q_i*K)_j * v_j` | Online算法+Block<br>`Loop: k,v分块`<br>`维护online max,sum,outsum`<br>`factor = exp2(diff_max)`递归 |

### 题目10-12: 高级操作

| Puzzle | 公式 | 并行优化 |
|--------|------|----------|
| **P10**<br>2D卷积 | `z_{i,j,l} = Σ_{oj,ol} k_{oj,ol}*x_{i,j+oj,l+ol}` | 未完整实现<br>预期：Batch块化+Kernel滑动窗 |
| **P11**<br>矩阵乘法 | `z_{i,j,k} = Σ_l x_{i,j,l} * y_{i,l,k}` | 3D Block并行<br>`pid[m,n,b] = prog_id(0,1,2)`<br>`Loop k: tl.dot(X_blk,Y_blk)` |
| **P12**<br>量化矩阵乘 | `z_{j,k} = Σ scale*(w-offset) * y` | 量化计算<br>`Group分组scale/offset`<br>`4bit unpack` |

---

## 3. 核心并行思想演进

### Block分布演进

| Stage | Block级别 | 特点 | 代表题目 |
|-------|-----------|------|----------|
| Stage 1 | Single Block(1D) | 简单连续处理 | D1, P1 |
| Stage 2 | Multi Block(1D) | PID线性分割 | D4, P2 |
| Stage 3 | 2D Block | X,Y轴双PID | P4, P5, P6 |
| Stage 4 | 3D Block | M,N,K三维分块 | P11 |

### 内存优化策略

| 策略 | 应用场景 | 优势 |
|------|----------|------|
| **Tiling分块** | P2,P4,P5,P6,P11 | 将大数据切割成小块|
| **Streaming流式** | P7,P8,P9 | 分段处理超大向量 |
| **Register累加** | P7求和 | 减少访存次数 |
| **Broadcast广播** | P3,P4 | 避免重复数据 |

### 数值优化技术

| 优化 | 场景 | 实现 |
|------|------|------|
| **Mask边界** | 所有mask操作 | `idx < N`, `&`连接 |
| **Online算法** | Softmax,FlashAtt | 第一步算max/sum,第二步归一化 |
| **Memory Coalescing** | 2D索引 | `i*W + j`线性化 |
| **循环展开** | P7求和 | `accumulator += val` |

### Block分布图解

```
P2: 1D Block分布 (N0=200, B0=64)
      Block0    Block1    Block2
   [0      63][64    127][128   191][192   199 -> 结束]
   |----------||----------||----------|| 剩余 |
   PID = 0     PID = 1     PID = 2     (未开始)

P4: 2D Block分布 (N0=100, N1=90, B0=32, B1=32)
   j ↑
     |  blk(0,0)    blk(0,1)    blk(0,2)  
     |  [0-31,0-31] [0-31,32-63] [0-31,64-89]
     |
     |  blk(1,0)    blk(1,1)    blk(1,2)
     |  [32-63,0-31][32-63,32-64][32-63,64-89]
     |
     |  blk(2,0)    blk(2,1)    blk(2,2)
     |  [64-95,0-31][64-95,32-64][64-95,64-89]
     |  [96-99,0-31]...
     +-------------------------------------------> i

P11: 3D Block分布 (N0=32, N1=32, MID=32, B0=16, B1=16, B_MID=16)
   Batch0  Batch1  Batch2  Batch3   N0(N)
     ■       ■       ■       ■     ↑
     ■       ■       ■       ■      |
     ■       ■       ■       ■      | 块尺寸
     ■       ■       ■       ■      | 16x16
     +-------+-------+-------+      |
      Block   Block   Block   Block
     (0,0,0) (0,0,1) (0,0,2) (0,0,3) N1(M)
      
   ■ = tl.dot(X_{m,k}, Y_{k,n}) 形状(16,16)
   循环k=0..31: 累加 z += dot(x,y)
```

### 设计模式归类

| 模式 | 题目 | 描述 |
|------|------|------|
| Memory Map | D1,D2,D3 | 简单的指针映射 |
| Block Parallel | D4,P2,P4,P5,P6 | 任务分块并行 |
| Reduce Pattern | P7 | 局部累加+全局合并|
| Stream Process | P8,P9 | 分批处理数据流|
| Tiled MatMul | P11 | 分块矩阵乘法 |
| Quantized Compute | P12 | 量化模型推理 |

---

## 4. 重要观察

### tl函数设计哲学
1. **显式内存** - 所有访问都是指针+偏移
2. **Mask边界** - 用条件而非分支处理不规整数据
3. **显式并行** - program_id明确指定分布
4. **类型安全与常量** - `tl.constexpr`编译期优化

### 性能优化原则
1. **Memory-Bound** - 大部分瓶颈在访存
2. **Compute-Bound** - compute-intensive如矩阵乘
3. **数值稳定** - softmax/attention必须online计算
4. **Data Locality** - 分块提升cache利用率

### Block设计经验
- **小Block**（<=128）更好控制边界
- **大Block**（>128）减少PID数量但增加每个Block负载
- **幂次大小** Triton对2^n有优化

这份文档总结了所有关键知识点和实现模式，是理解Triton编程的核心参考。
