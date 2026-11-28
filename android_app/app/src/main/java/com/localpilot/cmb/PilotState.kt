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
        notifyListeners()
    }

    fun clearLogs() {
        logs.clear()
        notifyListeners()
    }

    fun getLogsText(): String = logs.joinToString("\n")

    fun updateOverlay(text: String) {
        overlayText = text
        PilotAccessibilityService.instance?.updateOverlayText(text)
        notifyListeners()
    }

    fun requestStop(reason: String = "用户点击急停") {
        stopRequested.set(true)
        statusText = "正在停止..."
        log("⏹ $reason")
        updateOverlay("正在停止...")
    }
}
