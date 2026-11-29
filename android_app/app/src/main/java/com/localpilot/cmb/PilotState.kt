package com.localpilot.cmb

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean

object PilotState {
    val isRunning = AtomicBoolean(false)
    val stopRequested = AtomicBoolean(false)

    @Volatile
    var statusText: String = "待命"

    @Volatile
    var overlayText: String = "招行助手 · 待命"

    @Volatile
    var sessionCashTotal: Double = 0.0

    @Volatile
    var sessionCompleted: Int = 0

    @Volatile
    var sessionSkipped: Int = 0

    @Volatile
    var batchCode: String = ""

    @Volatile
    var batchTotal: Int = 0

    @Volatile
    var batchCurrentIndex: Int = 0

    @Volatile
    var currentActivityShort: String = ""

    @Volatile
    var currentStep: Int = 0

    @Volatile
    var currentMaxSteps: Int = 28

    @Volatile
    var currentAction: String = ""

    @Volatile
    var currentDetail: String = ""

    private val logs = CopyOnWriteArrayList<String>()
    private val listeners = CopyOnWriteArrayList<() -> Unit>()
    private val timeFmt = SimpleDateFormat("HH:mm:ss", Locale.CHINA)

    fun addListener(listener: () -> Unit) {
        listeners.addIfAbsent(listener)
    }

    fun removeListener(listener: () -> Unit) {
        listeners.remove(listener)
    }

    fun notifyListeners() {
        for (l in listeners) {
            try {
                l()
            } catch (_: Throwable) {
            }
        }
    }

    fun log(msg: String) {
        val line = "[${timeFmt.format(Date())}] $msg"
        logs.add(line)
        while (logs.size > 240) {
            logs.removeAt(0)
        }
        PilotAccessibilityService.instance?.updateOverlayProgress()
        notifyListeners()
    }

    fun clearLogs() {
        logs.clear()
        PilotAccessibilityService.instance?.updateOverlayProgress()
        notifyListeners()
    }

    fun getLogsText(): String = logs.joinToString("\n")

    fun getRecentLogs(limit: Int = 4): String {
        val snap = logs.toList()
        if (snap.isEmpty()) return "暂无运行日志"
        return snap.takeLast(limit).joinToString("\n")
    }

    fun resetBatchProgress(code: String = "", total: Int = 0) {
        batchCode = code
        batchTotal = total
        batchCurrentIndex = 0
        sessionCompleted = 0
        sessionSkipped = 0
        sessionCashTotal = 0.0
        currentActivityShort = ""
        currentStep = 0
        currentAction = ""
        currentDetail = ""
        PilotAccessibilityService.instance?.updateOverlayProgress()
        notifyListeners()
    }

    fun updateOverlay(text: String) {
        overlayText = text
        PilotAccessibilityService.instance?.updateOverlayText(text)
        PilotAccessibilityService.instance?.updateOverlayProgress()
        notifyListeners()
    }

    fun requestStop(reason: String = "用户点击急停") {
        stopRequested.set(true)
        statusText = "正在停止..."
        currentDetail = reason
        log("⏹ $reason")
        updateOverlay("正在停止...")
    }
}
