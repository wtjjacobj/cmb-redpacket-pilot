package com.localpilot.cmb

import android.content.Context
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object PilotEngine {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val idFmt = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.CHINA)

    fun runCompatibilityProbe(
        context: Context,
        serverUrl: String,
        token: String,
        cmbCode: String,
        deviceId: String,
        deviceName: String,
    ) {
        if (!PilotState.isRunning.compareAndSet(false, true)) {
            PilotState.log("⚠️ 已有任务正在运行中")
            return
        }
        PilotState.stopRequested.set(false)
        PilotState.statusText = "正在执行 5 秒探针测试..."
        PilotState.notifyListeners()

        scope.launch {
            val svc = PilotAccessibilityService.instance
            if (svc == null) {
                PilotState.log("❌ 无障碍服务未开启，请先点击上方按钮开启「招行红包助手」无障碍服务")
                PilotState.isRunning.set(false)
                PilotState.statusText = "未开启无障碍"
                PilotState.notifyListeners()
                return@launch
            }

            PilotForegroundService.start(context, "正在执行招行兼容性探针测试...")
            svc.showOverlay("探针测试中...")
            try {
                val api = PilotApiClient(serverUrl, token, deviceId = deviceId, deviceName = deviceName)
                PilotState.log("🔎 [探针 1/4] 连接中控服务: $serverUrl (设备=$deviceName)")
                val h = api.health()
                PilotState.log(
                    "✅ 服务在线: profile=${h.optString("profile")}, 全局目录=${h.optString("active_code")}(${h.optInt("active_total_links")}条), 本机账本 ¥${String.format("%.2f", h.optDouble("ledger_total", 0.0))}"
                )

                val q = api.fetchQueue(cmbCode, limit = 5, refresh = false)
                val sampleUrl = q.items.firstOrNull()?.url
                    ?: "https://cmbt.cn/a/htREAc?activityId=AGP202611201023020PfnixXe"
                PilotState.log("🔎 [探针 2/4] 使用无障碍 Intent 拉起招行活动页...")
                val launched = svc.openCmbActivity(sampleUrl)
                if (!launched) {
                    PilotState.log("❌ 唤起招行失败，请确认手机已安装招商银行 App")
                    return@launch
                }
                delay(5500)
                if (PilotState.stopRequested.get()) return@launch

                PilotState.log("🔎 [探针 3/4] 测试 takeScreenshot() 截屏 + 控件树读取...")
                val (sw, sh) = svc.getRealScreenSize()
                val cap = svc.captureScreenJpegBase64(maxWidth = 720, quality = 74)
                val nodes = svc.collectUiNodes()
                val act = svc.currentActivityName
                PilotState.log("  画面信息: screen=${sw}x${sh}, cap.ok=${cap.ok}, secure=${cap.secureWindow}, err=${cap.errorCode}, nodes=${nodes.length()}, act=$act")

                val probeRes = api.probe(sw, sh, act, cap.imageB64, cap.secureWindow || !cap.ok, nodes)
                if (probeRes.optBoolean("ok", false)) {
                    PilotState.log("✅ 截屏与 OCR 绿灯: ${probeRes.optString("message")}")
                    val preview = probeRes.optJSONArray("ocr_preview")
                    if (preview != null && preview.length() > 0) {
                        val sampleTxt = (0 until minOf(6, preview.length())).joinToString(" | ") { preview.getString(it) }
                        PilotState.log("  识别样例: $sampleTxt")
                    }
                } else {
                    PilotState.log("❌ 截屏未通过: ${probeRes.optString("message")}")
                }

                PilotState.log("🔎 [探针 4/4] 测试 dispatchGesture() 安全轻滑...")
                val swiped = svc.performSwipe("down")
                PilotState.log(if (swiped) "✅ 手势注入绿灯: dispatchGesture 返回成功" else "❌ 手势注入失败")

                PilotState.log("🏁 探针完成！若以上 4 项均为 ✅，说明本机招行 App 100% 支持纯手机端自动领红包！")
                delay(800)
                svc.returnToMainApp()
            } catch (t: Throwable) {
                PilotState.log("❌ 探针异常: ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                svc.hideOverlay()
                PilotForegroundService.stop(context)
                PilotState.isRunning.set(false)
                PilotState.statusText = "探针测试结束"
                PilotState.notifyListeners()
            }
        }
    }

    fun runCmbBatch(
        context: Context,
        serverUrl: String,
        token: String,
        cmbCode: String,
        limit: Int,
        deviceId: String,
        deviceName: String,
        refreshQueue: Boolean = false,
    ) {
        if (!PilotState.isRunning.compareAndSet(false, true)) {
            PilotState.log("⚠️ 已有任务正在运行中")
            return
        }
        PilotState.stopRequested.set(false)
        PilotState.resetBatchProgress(code = cmbCode, total = 0)
        PilotState.statusText = "正在启动招行自动领取..."
        PilotState.currentDetail = "正在连接中控获取最新活动列表..."
        PilotState.notifyListeners()

        scope.launch {
            val svc = PilotAccessibilityService.instance
            if (svc == null) {
                PilotState.log("❌ 无障碍服务未开启，请先开启无障碍权限")
                PilotState.isRunning.set(false)
                PilotState.statusText = "未开启无障碍"
                PilotState.notifyListeners()
                return@launch
            }

            PilotForegroundService.start(context, "招行红包自动领取运行中...")
            svc.showOverlay("正在连接中控...")
            try {
                val api = PilotApiClient(serverUrl, token, deviceId = deviceId, deviceName = deviceName)
                val q = api.fetchQueue(cmbCode, limit = limit, refresh = refreshQueue)
                val activeCode = q.code
                PilotState.batchCode = activeCode
                PilotState.batchTotal = q.items.size
                PilotState.currentDetail = "已拉取目录 $activeCode，本批 ${q.items.size} 条待领"
                PilotState.log("📋 目录 $activeCode ($deviceName): 总计 ${q.totalCount} 条，本机已结算 ${q.settledCount}，待领 ${q.remainingCount}（本批 ${q.items.size} 条）")
                if (q.items.isEmpty()) {
                    PilotState.log("🎉 当前目录 $activeCode 本机已全部领完/结算！")
                    return@launch
                }

                var hitLoginWall = false
                var consecutiveLoginStops = 0
                for ((idx, item) in q.items.withIndex()) {
                    if (PilotState.stopRequested.get()) break
                    val shortId = item.activityId.takeLast(8)
                    PilotState.batchCurrentIndex = idx + 1
                    PilotState.currentActivityShort = shortId
                    PilotState.currentStep = 0
                    PilotState.currentAction = "open"
                    PilotState.currentDetail = "正在打开活动 $shortId (${item.importDate})"
                    val progressPrefix = "${idx + 1}/${q.items.size} · ¥${String.format("%.2f", PilotState.sessionCashTotal)}"
                    PilotState.updateOverlay("$progressPrefix · 打开 $shortId")
                    PilotState.log("\n>>> [${idx + 1}/${q.items.size}] 打开活动 $shortId (${item.importDate})")

                    val opened = svc.openCmbActivity(item.url)
                    if (!opened) {
                        PilotState.sessionSkipped += 1
                        PilotState.log("❌ 拉起活动失败，跳过 $shortId")
                        continue
                    }
                    delay(5500)

                    val sessionId = "${idFmt.format(Date())}_$shortId"
                    var finalStatus = "max_steps"
                    var finalAmount = 0.0
                    var finalReason = ""
                    var stepsTaken = 0
                    val maxSteps = 28
                    PilotState.currentMaxSteps = maxSteps

                    for (step in 1..maxSteps) {
                        if (PilotState.stopRequested.get()) {
                            finalStatus = "interrupted"
                            break
                        }
                        stepsTaken = step
                        PilotState.currentStep = step
                        val (sw, sh) = svc.getRealScreenSize()
                        val cap = svc.captureScreenJpegBase64(maxWidth = 720, quality = 74)
                        val nodes = svc.collectUiNodes()
                        val act = svc.currentActivityName

                        val dec = try {
                            api.decide(
                                sessionId = sessionId,
                                activityId = item.activityId,
                                stepIdx = step,
                                screenWidth = sw,
                                screenHeight = sh,
                                activityName = act,
                                imageB64 = cap.imageB64,
                                secureWindow = cap.secureWindow || !cap.ok,
                                uiNodes = nodes,
                            )
                        } catch (netErr: Throwable) {
                            finalStatus = "stalled"
                            finalReason = "网络异常跳过本条: ${netErr.message}"
                            PilotState.currentDetail = finalReason
                            PilotState.log("⚠️ 本条活动网络异常，跳过继续下一条: ${netErr.message}")
                            break
                        }

                        val tokInfo = if (dec.stepTokens > 0) "${dec.stepTokens}tok" else "0tok"
                        PilotState.currentAction = dec.action
                        PilotState.currentDetail = dec.reason.ifBlank { "${dec.pageState} -> ${dec.action}" }
                        PilotState.log("  [s%02d %s %s] %s -> %s | %s".format(step, dec.source, tokInfo, dec.pageState, dec.action, dec.reason.take(48)))
                        PilotState.updateOverlay("$progressPrefix · s$step ${dec.action}")

                        when (dec.action) {
                            "finish_subtask" -> {
                                consecutiveLoginStops = 0
                                finalStatus = "completed"
                                finalAmount = dec.claimedAmount
                                finalReason = dec.reason
                                PilotState.sessionCompleted += 1
                                if (finalAmount > 0.0) {
                                    PilotState.sessionCashTotal += finalAmount
                                    PilotState.log("💰 到账 ¥${String.format("%.2f", finalAmount)}！本轮累计 ¥${String.format("%.2f", PilotState.sessionCashTotal)}")
                                }
                                break
                            }
                            "skip_item" -> {
                                consecutiveLoginStops = 0
                                finalStatus = dec.forcedStatus ?: "skipped"
                                finalReason = dec.reason
                                PilotState.sessionSkipped += 1
                                break
                            }
                            "hard_stop" -> {
                                finalReason = dec.reason
                                if (dec.isLoginStop) {
                                    consecutiveLoginStops += 1
                                    if (consecutiveLoginStops >= 2) {
                                        finalStatus = "hard_stop"
                                        hitLoginWall = true
                                        PilotState.log("🛑 连续 $consecutiveLoginStops 条活动触发登录/敏感页保护，已自动暂停整批任务，请先登录招行后再继续！")
                                    } else {
                                        finalStatus = "risk_skipped"
                                        PilotState.sessionSkipped += 1
                                        PilotState.log("🛡️ 本条活动偶发登录态/敏感页拦截（$finalReason），安全跳过继续下一条")
                                    }
                                } else {
                                    consecutiveLoginStops = 0
                                    finalStatus = "risk_skipped"
                                    PilotState.sessionSkipped += 1
                                    PilotState.log("🛡️ 触发单活动风控拦截（$finalReason），安全跳过继续下一条")
                                }
                                break
                            }
                            "escalate_teacher" -> {
                                finalStatus = "stalled"
                                finalReason = dec.reason
                                PilotState.sessionSkipped += 1
                                break
                            }
                            "tap_id", "tap_norm" -> {
                                val px = dec.tapPx
                                if (px != null) {
                                    svc.performTap(px.first, px.second)
                                }
                                delay(dec.postSleepMs.coerceAtLeast(800L))
                            }
                            "swipe" -> {
                                svc.performSwipe(dec.swipeDir ?: "up")
                                delay(dec.postSleepMs.coerceAtLeast(800L))
                            }
                            "back" -> {
                                svc.performBack()
                                delay(dec.postSleepMs.coerceAtLeast(900L))
                            }
                            "input_text" -> {
                                val txt = dec.inputText.orEmpty()
                                if (txt.isNotBlank()) {
                                    val ok = svc.performInputText(txt)
                                    if (!ok) {
                                        PilotState.log("⚠️ 无障碍未找到可编辑输入框")
                                    }
                                }
                                delay(dec.postSleepMs.coerceAtLeast(700L))
                            }
                            else -> {
                                delay(dec.postSleepMs.coerceAtLeast(1500L))
                            }
                        }
                    }

                    if (!PilotState.stopRequested.get()) {
                        try {
                            val rep = api.report(
                                cmbCode = activeCode,
                                activityId = item.activityId,
                                status = finalStatus,
                                claimedAmount = finalAmount,
                                steps = stepsTaken,
                                blockedReason = if (finalStatus in listOf("hard_stop", "risk_skipped", "stalled")) finalReason else "",
                                note = finalReason,
                            )
                            PilotState.log("  -> 上报完成: status=$finalStatus, 本机账本 ¥${String.format("%.2f", rep.optDouble("ledger_total", 0.0))}")
                        } catch (t: Throwable) {
                            PilotState.log("⚠️ 上报状态失败: ${t.message}")
                        }
                    }

                    if (hitLoginWall) break
                }

                PilotState.log(
                    "🏁 本轮结束：完成 ${PilotState.sessionCompleted} 条，新增现金 ¥${String.format("%.2f", PilotState.sessionCashTotal)}" +
                        if (hitLoginWall) "（遇到登录/敏感页已安全暂停）" else ""
                )
                svc.returnToMainApp()
            } catch (t: Throwable) {
                PilotState.log("❌ 运行异常: ${t.javaClass.simpleName}: ${t.message}")
            } finally {
                svc.hideOverlay()
                PilotForegroundService.stop(context)
                PilotState.isRunning.set(false)
                PilotState.statusText = "已结束"
                PilotState.notifyListeners()
            }
        }
    }
}
