# 万物纸生：多模态立体纸艺创作Agent

> 在单机 NVIDIA DGX Spark 上，把自然语言、参考图或视频转化为可打印、可裁切、可拼装的纸模产品。

## 项目概述

多数生成式设计工具以图片或三维预览为终点。纸模制作还需要部件关系、连接方式、二维展开、纸张排版和组装步骤，任何一环出错都会让结果无法制作。LowPoly 将这些环节合并为一个新的创意任务: `Intent-to-Manufacturable-Papercraft`。输入可以是自然语言、单图、多图或视频，输出包括 OBJ/GLB 模型、PDF/SVG/DXF 展开图、裁切与连接方案、组装说明、质量报告和产品包。

LowPoly 同时完成了系统和应用两部分工作。系统部分是自研 Agent 协作平面，连接多 Agent 规划、可信计划编译、可靠工具执行和产物证据。应用部分定义并跑通纸模创意任务，覆盖三维理解、结构设计、制造检查和前端交付。它可以用于文创打样、IP 周边设计、创客教育和建筑纸模设计，减少从概念到实体样件的反复试制。

![LowPoly Agentic Papercraft Blueprint](agent/docs/architecture/lowpoly-open-agent-blueprint-final.png)

## 1. 技术创新与痛点解决

### 新任务: 从开放创意到制造文件

LowPoly 需要同时处理语义、多视图一致性、三维几何、面级部件、结构抽象、连接关系和二维展开。不同对象需要不同的结构表达，因此系统实现了四条可替换的制造路线：

| 正式名称 | 解决的问题 | 核心方法 |
|---|---|---|
| **Template** | 水果、动物等通用物体 | 从多视图重建和语义分件生成参数化低多边形结构，再完成连接、裁切与展开 |
| **VSA Layer** | 需要控制面数并保留轮廓的物体 | 使用 VSA Layer 做受控几何逼近，在可识别性、结构复杂度和可制作性之间取舍 |
| **PartField-MC** | 积木化、部件化的组合结构 | 使用 NVIDIA PartField 获得面级部件，再由 PartField-MC 拟合方块与混合结构 |
| **House** | 房屋、建筑与立面纸模 | 使用独立的建筑分析、结构编译和质量复核链，处理屋顶、墙面、门窗与装配关系 |

四条路线共享 ArtifactRef、制造质量门、人工批准和交付契约，通过有界子图替换接入同一执行平面。增加算法时，前端、agentd 和产品交付模块可以保持不变。Cross-view 是从已有三维结果生成五视图概念图的可选交付分支，不计入制造路线。

### 新协作平面: Agent 负责判断，服务器负责执行

自由工具 Agent 难以处理长时间模型作业。重复调用可能产生副作用，进程中断后很难恢复，文件缺少来源证明，多个模型还会争用同一 GPU。为解决这些问题，我们设计并实现了 `agentd`。它接收经过校验的 `ExecutionPlan`，维护版本化 DAG，并将节点转化为幂等 `ToolJob`。Agent 可以建议重建精度、分段阈值、连接策略、装配间隙和展开参数，但不能改写拓扑、Provider、权限、文件路径或人工决定。

Plan Compiler 是 Agent 与 agentd 之间的边界。我们把它拆成通用可信编译内核与 LowPoly 领域插件：前者处理 Schema、权限、哈希、DAG revision 和参数来源，后者定义纸模节点、参数白名单与制造规则。Agent 提出的每项参数都会记录来源 Agent、目标节点和计划版本，再由 `lowpoly.plan-schema.v1` 校验并生成唯一的 plan hash。新算法只需替换有界子图或增加插件，不必重写 agentd、前端、审批与产物系统。

## 2. 多智能体融合与模型优化

### 分工来自任务实验

我们用相同的证据分析、结构化编译、失败诊断和外部模型调用任务比较不同 Agent harness。评估内容包括输出结构、隐私范围、流式稳定性和工具参数兼容性。生产分工如下:

| Agent | 实验中表现较好的任务 | 生产角色 |
|---|---|---|
| NemoHermes / Hermes | DAG 状态跟踪、fork/join、结果汇总 | 固定协调层，不直接调用领域工具 |
| Claude Code | 跨文件和长上下文证据归纳、失败模式推导 | 使用本地 NVIDIA Qwen 生成私有 `EvidenceSpec`、风险与验收条件 |
| Codex | 结构化输出、参数约束和实现方案编译 | 使用本地 NVIDIA Qwen 编译结构、连接、展开与交付参数 |
| OpenCode | Step 路由、流式输出和独立审核 | 使用 StepFun `step-3.7-flash` 分析净化后的重建歧义并做对抗评审 |

NemoHermes 将任务扇出给专业 Agent，三份报告在 `Evidence Synthesis` 中汇合。完整用户证据留在 DGX 上的本地 NVIDIA Qwen。StepFun 只接收去除路径、URL、凭据和哈希后的 EvidenceSpec，处理 ViewPoseGraph、复杂视角关系和报告冲突。Step 的结果还要经过本地汇总、Plan Compiler 和 agentd，不能直接控制工具。

同一组 Agent 也负责失败修复。ToolJob 或质量门失败后，本地 Agent 读取诊断和 ArtifactRef，Step 分析净化后的恢复歧义，Codex 编译绑定原计划哈希的 `PlanPatch`。agentd 重新校验补丁，只重算受影响节点及其后代，并复用输入、参数和工具版本均未变化的成功节点。修复最多尝试两轮；补丁过期、越权或无效时，任务转交用户。故障注入中，我们主动停止 Paint Provider，系统从失败的 revision 1 恢复到 revision 2，最后用 22 个可追踪 ToolJob 和 222 个经过字节校验的 ArtifactRef 通过质量门。

### 本地 NVIDIA Qwen 达到可用的配置

本地模型是 `nvidia/Qwen3.6-35B-A3B-NVFP4`，使用 vLLM 的 OpenAI-compatible 引擎。生产配置采用 `dtype=auto`、65,536 token 上下文、30% GPU 内存利用率和 eager 执行，并启用 prefix caching、async scheduling、自动工具选择与 `qwen3_xml` 工具解析。

NVFP4 与 30% GPU 内存上限降低常驻开销，为三维模型留出空间；长上下文、前缀缓存和异步调度支撑多 Agent 协作，eager 模式与 `qwen3_xml` 解析保证 GB10 上稳定生成结构化工具调用。P3-SAM 镜像还针对 SM 12.1 编译 FlashAttention 2.8.3、`torch-scatter` 等内核，并使用 expandable segments 缓解长作业的内存碎片。

## 3. 架构、可靠执行与安全

系统分为五层。Paperverse 前端和 Product BFF 管理项目、Run、实时进度、产物与批准。NemoHermes 组织规划团队。Plan Compiler 与 agentd 负责可信计划和执行状态。Domain 与独立 Provider 执行三维和纸模工具。Run DB 与 ArtifactRef 保存计划、状态、文件哈希和人工决定。

同一个 Run ID 贯穿用户请求、EvidenceSpec、Agent 参数、ExecutionPlan、ToolJob、Provider 与模型版本、ArtifactRef、质量报告和用户决定。Provider 只能写入各自隔离的状态目录；Domain 校验文件大小和 SHA-256 后，产物才能进入正式 Artifact 库并供下游消费。因此，界面中的进度、质量声明与用户最终下载的文件来自同一条证据链，而不是由模型文本推断。

一次运行依次经过 preflight、多 Agent 规划、计划编译、DAG 执行、质量门和人工批准。领域阶段使用可选外部图像生成服务、SAM 2 和 Step 3.7 Flash 增强的 ViewPoseGraph 准备多视图，Hunyuan3D-2mv 生成三维网格，P3-SAM/Sonata 或 NVIDIA PartField 生成部件证据，确定性算法完成抽象、连接、裁切和展开，Hunyuan Paint/Delight 生成纹理。质量门检查 watertight、边界边、非流形、连接几何、页面和来源证据，通过后才允许打包。

![LowPoly Evidence-bound Technical DAG](agent/docs/architecture/lowpoly-report-evidence-bound-technical-dag-final.png)

### agentd 与 DAG 的 12 类完成保障

| 保障范围 | 能力 |
|---|---|
| 计划一致性 | 1. 不可变 ExecutionPlan 与 plan hash; 2. DAG revision 与依赖闭包 |
| 作业生命周期 | 3. 幂等 ToolJob; 4. timeout; 5. cancel; 6. 有界 retry; 7. crash recovery; 8. 单调状态机 |
| 资源与证据 | 9. GPU ResourceLease; 10. 带 SHA-256 和 provenance 的 ArtifactRef |
| 修复与兜底 | 11. 失效后代计算与成功节点复用; 12. 绑定基础计划的 PlanPatch 与 HumanReview |

### NemoHermes 与 OpenShell 沙箱

NemoClaw 将 NemoHermes 托管在名为 `hermes-agentd` 的 NVIDIA OpenShell 协调沙箱中，NemoHermes 不直接在宿主机运行命令。它创建规划任务后，agentd 再为每个 coding-agent 节点建立独立的短生命周期 OpenShell 沙箱，节点结束后销毁。沙箱使用非特权用户，系统和 Agent 运行时只读，只有任务工作目录与临时目录可写。网络策略同时限制端点、端口、HTTP 方法和可执行文件。模型凭据由 Provider 在运行时注入，不写入 DAG 上下文。Step 节点必须声明 `privacy_scope=sanitized` 和 `external_payload=true`，否则 agentd 拒绝执行。Agent 因此无法直接读取宿主文件、其他 Provider 状态或绕过 agentd 调用领域工具。

## 4. DGX Spark 适配与部署

DGX Spark 的 128 GB 统一内存允许本地 NVIDIA Qwen、视觉模型、三维模型和控制面运行在同一节点，减少大型网格和多视图证据在多机之间传输。agentd 将这项硬件能力转化为资源策略：48 GB 留给本地 NVIDIA Qwen 与控制面，80 GB 作为 Provider 作业预算。每个 ToolJob 必须取得 ResourceLease，DAG 只并行调度满足预算的节点；Provider 按 Job 加载模型，单个模型节点可独立重启。修复时只执行失效子图，并复用未受影响的成功产物，避免重复推理和 GPU 争抢。

资源释放同样受 Run 状态约束。系统通过引用保护和延迟回收执行两阶段安全清理；活跃 Run、已批准、仍被引用或哈希异常的产物不会被删除，防止释放空间破坏执行中或已经交付的任务。

默认生产部署由一个 Compose 管理，共 16 个服务。14 个常驻服务包括 vLLM、OpenShell、NemoClaw、agentd、agentd-mcp、Paperverse、Domain 和 7 个独立 Provider，另有 2 个一次性服务负责模型资产初始化和安全清理。一个入口可以启动前端、智能体、控制面和全部模型节点。Provider 可单独重启，单个模型故障不会让其他服务退出。

vLLM 先启动本地 NVIDIA Qwen，NemoClaw 随后创建 `hermes-agentd` OpenShell 沙箱，将本地 Agent 接到 vLLM，并通过鉴权 MCP 接入 agentd。StepFun 路由只在净化节点中启用。

### 技术栈

| 类别 | 项目采用的技术 | 用途 |
|---|---|---|
| NVIDIA 平台 | DGX Spark / GB10，128 GB 统一内存 | 单节点承载本地大模型、三维模型和控制面 |
| NVIDIA Agent 技术 | OpenShell、NemoClaw、NemoHermes | 沙箱隔离、策略控制和多 Agent 协调 |
| NVIDIA 模型 | Qwen3.6-35B-A3B-NVFP4、PartField | 私有规划、工具调用和无类别网格分件 |
| StepFun 模型 | Step 3.7 Flash | 净化证据上的视角推理、歧义分析和对抗评审 |
| 三维与视觉模型 | Hunyuan3D-2mv、Hunyuan Paint/Delight、P3-SAM、Sonata、SAM 2、可选外部图像生成服务 | 多视图、重建、分割和纹理 |
| 推理与内核优化 | vLLM、FlashAttention 2.8.3、`spconv`、`torch-scatter` | NVFP4 推理、缓存、异步调度和 SM 12.1 优化 |
| 自研系统 | agentd、Plan Compiler、LowPoly Plan Schema、Domain DAG | 可信计划、ToolJob、资源租约、证据与修复 |

## 5. 项目完整性与演示闭环

Paperverse 直接连接生产后端。用户可以输入文本、上传单图或多图，也可以提供视频。这些输入会经过统一的多视图规范化、主体分割和姿态质量门，不合格视图可以在约束下重新生成。用户选择制造路线和 Cross-view 附加项后，前端创建真实的 DGX Run。系统包含 22 个版本化领域工具，覆盖视图准备、三维重建、分割、结构抽象、连接、裁切、展开、纹理、质检和打包。

用户不需要理解模型、参数或 DAG，就能从一句描述或参考素材得到可继续编辑和生产交接的 OBJ/GLB、PDF/SVG/DXF 及完整产品包。同一产品覆盖通用物体、受控低多边形、积木化分件和建筑纸模，既适合个人创作，也能接入文创打样、IP 周边、创客课程和建筑展示的设计流程。自研 agentd 通用协作平面还可复用于机器人、工业设计、视频制作等需要多模型协作、长时间执行和质量验收的任务。

前端通过 SSE 显示规划和 ToolJob 的细粒度进度，并提供三维模型、全部中间产物、展开图、质量证据和最终文件。用户可以连续完成创建、观察多 Agent 规划、跟踪 DAG、核对证据、查看成品和下载打印文件。系统不会在真实模型失败时用示例 GLB、占位纹理或伪造产物代替；只有必需节点和质量门通过，再经用户批准，作品才进入完成状态和作品纸箱。

LowPoly 自研的 agentd 协作平面把概率性的 Agent 建议转换为可恢复、可审计的工程执行。纸模应用则把这套机制放进一个真实的创意制造任务中，检验它能否处理多模型、长耗时和实体约束。

第三方模型与运行库不随项目源码再分发，构建时按锁定版本从官方来源获取并遵循各自许可。NVIDIA PartField 仅限非商业研究与教育用途。Hunyuan3D-2 与 Hunyuan3D-Part 由 Tencent 提供，其社区许可不适用于欧盟、英国和韩国；Tencent 与本项目不存在关联、赞助或背书关系。
