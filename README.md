# CMB Redpacket Pilot — Multimodal Android Automation Framework

> **English Overview** | [中文完整文档](#cmb-redpacket-pilot--招行红包助手--本地多模态手机自动执行框架)

An open-source, safety-first, low-token **Android UI automation framework** combining a standalone **Android 11+ `AccessibilityService` app** (zero-USB, cross-network multi-device isolation) with a **deterministic L0 zero-token finite-state machine**, **Vision-Language Model (VLM) fallback**, and **Apple Silicon MLX LoRA distillation**.

### Architecture Highlights
- **Standalone Android Client (No USB / No ADB required)**: Native `AccessibilityService` screenshot capture, view-hierarchy inspection, gesture injection, clipboard input, and floating emergency-stop overlay across 4G/5G/Wi-Fi.
- **L0 Deterministic FSM + VLM Fallback**: High-frequency UI flows run at millisecond latency with zero LLM token cost; unfamiliar screens fall back to multimodal VLM reasoning.
- **Multi-Device Isolation & Hot Config Sync**: Per-device deduplication and ledgering via `device_id`, managed through a FastAPI web console.
- **Hardcoded SafetyGate**: Enforces strict pre-action policies — never interacts with login, passwords, OTPs, payments, transfers, credit/loan pages, or `FLAG_SECURE` screens.

---

# CMB Redpacket Pilot · 招行红包助手 & 本地多模态手机自动执行框架

> **端云协同 / 零 API 费本地运行 · 支持独立 Android App（免数据线跨网多机并发）+ ADB 模式 + Apple Silicon MLX LoRA 蒸馏**

一套开源、安全、低 Token 消耗的 Android 手机日常活动辅助自动化框架，主打 **招商银行红包活动自动巡检与领取**（同时兼容雪球每日互动、快手极速版签到打卡）：

- 📱 **独立 Android App（免数据线 / 免 ADB / 支持 4G/5G 跨网）**：基于 Android 11+ 原生 `AccessibilityService`（无弹窗截屏 + 控件树 + 手势注入 + 剪贴板中文粘贴评论 + 悬浮窗一键急停），装在手机上点一下即可自动跑；
- ⚡ **L0 零 Token 确定性状态机 + 视觉大模型兜底**：把招行高频交互（待办直击、二选一折叠展开、基金加自选/取消重加、文章与短视频分享个人主页、中文发评论、文字抽奖钮、三金蛋砸蛋、中奖提额、膨胀规避、已参与/已抢光秒跳）沉淀为 **L0 零 Token 毫秒规则**，仅陌生/复杂帧调用视觉大模型；
- 🔀 **多手机独立隔离 & 全局链接热更新**：通过 Web 管理台一键更新招行 4 位短码或粘贴零散活动链接，所有已连接手机（短码设为 `auto`）自动同步全量未过期活动，每台手机按 `device_id` 独立去重、独立记账、互不干扰；
- 🛡️ **代码级硬安全红线（SafetyGate）**：在执行任何点击前强制校验——**绝不触碰登录、密码、验证码、购买、买入、转账、借贷/授信额度、膨胀红包、炫耀分享**；命中敏感页或 Android `FLAG_SECURE` 防截屏页自动停机交还机主人工操作。

---

## 系统架构

```text
┌──────────────────── 多台 Android 11+ 手机（无需连电脑） ────────────────────┐
│  招行红包助手 APK (android_app/)                                            │
│  • AccessibilityService: Intent 唤起活动页 + 无弹窗截屏 + 控件树 + 手势执行   │
│  • 顶部可拖动悬浮窗：实时进度 / 本轮现金 / 一键红色「急停」                   │
│  • 弱网抗抖动：3 次自动指数退避重试 + 单活动异常隔离                          │
└───────────────────────────────┬─────────────────────────────▲───────────────┘
                                │ 60KB 压缩图 + 控件树 (Token) │ 动作指令 & 像素坐标
┌───────────────────────────────▼─────────────────────────────┴───────────────┐
│                 中控 Hub 服务 (src/local_pilot/hub_server.py)               │
│  • 跨平台 OCR：macOS Apple Vision (ocrmac) / Linux RapidOCR (ONNX)          │
│  • 代码级安全闸 (SafetyGate)：登录/密码/支付/额度/FLAG_SECURE 自动硬停机     │
│  • L0 零 Token 引擎：60%~80% 步骤毫秒直出，零大模型消耗                      │
│  • 视觉大模型兜底（三选一）：                                                │
│    ① Apple Silicon Mac 本地 MLX (Qwen3.6-35B-A3B / 蒸馏 Qwen3.5-9B+LoRA)    │
│    ② OpenAI 兼容视觉 API (阿里云百炼 qwen-vl-flash / Gemini / vLLM / SGLang) │
│    ③ 纯 L0 规则模式 (--profile l0_only，0 显存 0 API 费)                    │
│  • Web 控制台 (/): 一键更新全局招行短码、查看多机独立进度与账本               │
│  • 亲友下载页 (/install): 极简 4 步安卓安装指南 + APK 下载                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 快速开始（3 种部署方式任选）

### 方式一：Docker 一键部署到任意 Linux VPS（推荐 · 2核 2GB 即可）

适合希望 **24 小时在线、不依赖家里电脑开机**，使用低价视觉 API（如阿里云百炼 `qwen-vl-flash`）仅兜底 L0 未命中步骤的场景（每台手机每天约几分钱）：

```bash
git clone https://github.com/wtjjacobj/cmb-redpacket-pilot.git
cd cmb-redpacket-pilot
cp .env.example .env
# 编辑 .env，填入 PILOT_HUB_TOKEN、PUBLIC_BASE_URL，以及 PILOT_OPENAI_URL / PILOT_OPENAI_MODEL / OPENAI_API_KEY
docker compose up -d --build
```

启动后访问 `http://<你的VPS_IP>:8765/` 即可打开多手机中控台，访问 `/install` 打开手机安装指南页。

### 方式二：Apple Silicon Mac 本地零 API 费运行（推荐 M 系列 24GB/48GB 内存）

```bash
python3 -m pip install -r requirements-mac-mlx.txt

# 1. 下载开源本地视觉模型（任选其一，或全下用于 LoRA 蒸馏）
python3 scripts/download_models.py --roles teacher   # Qwen3.6-35B-A3B-4bit (~20GB, ~3.7s/step)
# python3 scripts/download_models.py --roles student # Qwen3.5-9B-MLX-4bit (~6GB, 低内存模式)

# 2. 启动中控 Hub 服务（可配置 .env.local 保护 Token）
./start_hub.sh --profile fast_moe --host 0.0.0.0 --port 8765 --token "你的随机密钥"

# （可选）若想手机在 4G/5G 跨网访问家中 Mac，可搭配一台轻量 VPS 运行反向 SSH 隧道：
# 在 .env.local 填入 VPS_HOST=你的VPS公网IP 后运行：
./start_shanghai_tunnel.sh
```

### 方式三：USB/无线 ADB 桌面直连模式（含快手 + 雪球五连 + 招行）

```bash
# 先单帧只看不点（干跑安全演练）
./run_today.sh --tasks cmb_book --cmb-code bMCD --dry-run

# 真机实跑（退出自动恢复搜狗/讯飞输入法）
./run_today.sh --profile fast_moe --tasks kuaishou,xueqiu_suite,cmb_book --cmb-code bMCD --live
```

---

## 编译与安装 Android 独立 App（`android_app/`）

要求：**Android 11 (API 30) 及以上**。

- **免编译直接下载**：前往本仓库 [Releases 页面](https://github.com/wtjjacobj/cmb-redpacket-pilot/releases) 下载 `cmb-redpacket-pilot-v1.2.2-public.apk` 安装即可；
- **自行源码编译**（需 JDK 17/21 + Android SDK API 35 + Gradle 8.x）：

```bash
cd android_app
# 编译通用版 APK（输出至 runtime/dist/cmb-pilot-debug.apk）
PUBLIC_RELEASE=1 ./build_apk.sh

# 若想把你自己的服务器地址预填进安装包（方便发给家人免手输地址）：
./build_apk.sh -PdefaultServerUrl=http://your-server-ip:8765
```

### 手机端 4 步上手
1. 安装编译好的 APK（或通过中控服务的 `/install` 页面下载）；
2. 打开「招行红包助手」→ 点击 **「去开启无障碍服务」** 打开开关；
   - *Android 13~15 侧载若提示“受限设置”开关灰显：长按桌面 App 图标 → 应用信息 → 右上角 `···` → 点一次「允许受限设置」，再回去开启即可*；
3. 填入你的中控服务地址与 `Token`，短码保持 `auto`（自动跟随中控台最新目录），点 **「测试连接」** 确认绿灯，建议先点 **「① 5 秒探针测试」** 体检本机兼容性；
4. 手动登录招商银行 App 后，切回「招行红包助手」点 **「② 开始自动领最新招行红包」** 即可。

---

## 目录结构

```text
.
├── android_app/                # 独立 Android 11+ 无障碍 App (Kotlin, 零臃肿依赖)
├── config/
│   ├── safety_policy.yaml      # 硬安全红线配置（敏感 Activity / 禁点词 / 终态词）
│   ├── models.yaml             # 本地 VLM / LoRA 蒸馏配置模板
│   └── playbooks/              # 招行 / 雪球 / 快手任务规则
├── src/local_pilot/
│   ├── hub_server.py           # FastAPI 多手机中控 + 全局链接源 + Web 控制台
│   ├── runner.py               # 无状态单步执行器 & 招行 L0 零 Token 状态机
│   ├── safety.py               # 代码级硬安全闸 (SafetyGate)
│   ├── perception.py           # 跨平台 OCR (ocrmac / RapidOCR) + SoM 标注 + 灰化检测
│   ├── llm_client.py           # MLX 本地推理 & OpenAI 兼容视觉 API 客户端
│   ├── adb_device.py           # ADB 串行锁与输入法自动恢复（桌面模式）
│   └── distill/                # Teacher 标注 -> MLX LoRA 微调 -> Golden 基准评测流水线
├── scripts/                    # CLI 入口（run_hub.py / run_daily.py / download_models.py）
├── tests/                      # 离线自动化安全与接口单测 (pytest)
├── Dockerfile                  # Linux VPS 跨平台容器镜像
└── docker-compose.yml
```

---

## 运行单元测试

```bash
python3 -m pytest -q tests/test_core.py tests/test_hub.py
```

---

## 安全与免责声明

1. 本项目仅用于个人学习多模态 UI Agent、无障碍辅助自动化及本地模型蒸馏技术研究；
2. 内置代码级 `SafetyGate` 明确拒绝并拦截一切登录认证、密码输入、验证码识别、支付购买、转账、信贷授信及营销膨胀操作，**严禁用于绕过任何身份验证、反自动化或平台风控机制**；
3. 使用者应确保仅在本人拥有合法权限的设备上使用，并自行承担遵守相关 App 用户协议与法律法规的责任。

---

## 赞赏支持 · Buy Me a Coffee

如果这个开源项目帮你省下了不少时间、顺手多领了不少红包，欢迎微信扫码请作者喝杯咖啡 ☕，你的支持是我持续维护适配新活动模板的最大动力！

<p align="center">
  <img src="assets/sponsor_wechat.jpg" alt="微信赞赏码 - 薅羊毛活动" width="280" />
</p>
