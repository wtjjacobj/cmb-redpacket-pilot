package com.localpilot.cmb

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.TextUtils
import android.util.Base64
import android.view.Display
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import kotlinx.coroutines.suspendCancellableCoroutine
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import kotlin.coroutines.resume

data class CaptureResult(
    val ok: Boolean,
    val imageB64: String = "",
    val secureWindow: Boolean = false,
    val errorCode: Int = 0,
    val width: Int = 0,
    val height: Int = 0,
)

class PilotAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: PilotAccessibilityService? = null
            private set

        const val CMB_PACKAGE = "cmb.pb"
        const val SELF_PACKAGE = "com.localpilot.cmb"
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private var windowManager: WindowManager? = null
    @Volatile
    private var overlayRoot: LinearLayout? = null
    private var overlayStatusTv: TextView? = null
    private var overlayToggleBtn: TextView? = null
    private var overlayDetailPanel: LinearLayout? = null
    private var overlayProgressFill: View? = null
    private var overlayProgressTrack: FrameLayout? = null
    private var overlayStatsTv: TextView? = null
    private var overlayCurrentTv: TextView? = null
    private var overlayReasonTv: TextView? = null
    private var overlayLogsTv: TextView? = null
    private var overlayParams: WindowManager.LayoutParams? = null
    private var overlayExpanded: Boolean = false

    @Volatile
    var currentActivityName: String = ""
        private set

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        windowManager = getSystemService(WINDOW_SERVICE) as? WindowManager
        PilotState.log("✅ 无障碍服务已连接")
        PilotState.notifyListeners()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (event == null) return
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) {
            val pkg = event.packageName?.toString().orEmpty()
            val cls = event.className?.toString().orEmpty()
            if (pkg.isNotBlank() && pkg != SELF_PACKAGE && !pkg.startsWith("com.android.systemui")) {
                currentActivityName = if (cls.startsWith(pkg)) {
                    "$pkg/.${cls.removePrefix(pkg).trimStart('.')}"
                } else if (cls.isNotBlank()) {
                    "$pkg/$cls"
                } else {
                    pkg
                }
            }
        }
    }

    override fun onInterrupt() {
        PilotState.log("⚠️ 无障碍服务被系统中断")
    }

    override fun onDestroy() {
        hideOverlay()
        if (instance === this) {
            instance = null
        }
        PilotState.notifyListeners()
        super.onDestroy()
    }

    fun getRealScreenSize(): Pair<Int, Int> {
        val dm = resources.displayMetrics
        val wm = windowManager
        if (wm != null) {
            val bounds = wm.maximumWindowMetrics.bounds
            if (bounds.width() > 0 && bounds.height() > 0) {
                return Pair(bounds.width(), bounds.height())
            }
        }
        return Pair(dm.widthPixels, dm.heightPixels)
    }

    fun showOverlay(initialText: String = "招行助手 · 运行中") {
        mainHandler.post {
            if (overlayRoot != null) {
                overlayStatusTv?.text = initialText
                overlayRoot?.visibility = View.VISIBLE
                renderOverlayProgressLocked()
                return@post
            }
            val wm = windowManager ?: return@post
            val density = resources.displayMetrics.density
            fun dp(v: Int) = (v * density).toInt()

            overlayExpanded = false

            val container = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(10), dp(6), dp(8), dp(6))
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#EB111827"))
                    cornerRadius = dp(18).toFloat()
                    setStroke(dp(1), Color.parseColor("#44FFFFFF"))
                }
            }

            // Top pill / header row: [ ▾ / ▴ ]  [ status text (draggable) ]  [ 急停 ]
            val headerRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }

            val toggleBtn = TextView(this).apply {
                text = "▾"
                setTextColor(Color.parseColor("#E5E7EB"))
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setPadding(dp(6), dp(3), dp(6), dp(3))
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#33FFFFFF"))
                    cornerRadius = dp(11).toFloat()
                }
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply {
                    marginEnd = dp(8)
                }
            }

            val statusTv = TextView(this).apply {
                text = initialText
                setTextColor(Color.WHITE)
                textSize = 12f
                maxLines = 1
                maxWidth = dp(170)
                ellipsize = TextUtils.TruncateAt.END
                setPadding(0, 0, dp(10), 0)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }

            val stopBtn = TextView(this).apply {
                text = "急停"
                setTextColor(Color.WHITE)
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(dp(10), dp(4), dp(10), dp(4))
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#DC2626"))
                    cornerRadius = dp(14).toFloat()
                }
                setOnClickListener {
                    PilotState.requestStop("通过悬浮窗点击急停")
                }
            }

            headerRow.addView(toggleBtn)
            headerRow.addView(statusTv)
            headerRow.addView(stopBtn)
            container.addView(headerRow)

            // Expandable progress & live-log panel (collapsed by default)
            val detailPanel = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                visibility = View.GONE
                setPadding(dp(2), dp(8), dp(2), dp(4))
                layoutParams = LinearLayout.LayoutParams(dp(292), ViewGroup.LayoutParams.WRAP_CONTENT)
            }

            val divider = View(this).apply {
                setBackgroundColor(Color.parseColor("#2AFFFFFF"))
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)).apply {
                    bottomMargin = dp(8)
                }
            }
            detailPanel.addView(divider)

            val progressTrack = FrameLayout(this).apply {
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(7)).apply {
                    bottomMargin = dp(6)
                }
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#33FFFFFF"))
                    cornerRadius = dp(4).toFloat()
                }
            }
            val progressFill = View(this).apply {
                layoutParams = FrameLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT)
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#22C55E"))
                    cornerRadius = dp(4).toFloat()
                }
            }
            progressTrack.addView(progressFill)
            detailPanel.addView(progressTrack)

            val statsTv = TextView(this).apply {
                text = "进度 0/0 (0%) · 完成 0 · 跳过 0 · ¥0.00"
                setTextColor(Color.parseColor("#F9FAFB"))
                textSize = 11.5f
                typeface = Typeface.DEFAULT_BOLD
            }
            detailPanel.addView(statsTv)

            val currentTv = TextView(this).apply {
                text = "当前：等待拉取活动列表"
                setTextColor(Color.parseColor("#93C5FD"))
                textSize = 11f
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
                setPadding(0, dp(4), 0, 0)
            }
            detailPanel.addView(currentTv)

            val reasonTv = TextView(this).apply {
                text = "动作：初始化中..."
                setTextColor(Color.parseColor("#E5E7EB"))
                textSize = 11f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setPadding(0, dp(2), 0, dp(6))
            }
            detailPanel.addView(reasonTv)

            val logsTv = TextView(this).apply {
                text = "暂无运行日志"
                setTextColor(Color.parseColor("#A7F3D0"))
                textSize = 10f
                typeface = Typeface.MONOSPACE
                maxLines = 5
                setPadding(dp(8), dp(6), dp(8), dp(6))
                background = GradientDrawable().apply {
                    setColor(Color.parseColor("#7A000000"))
                    cornerRadius = dp(8).toFloat()
                }
            }
            detailPanel.addView(logsTv)
            container.addView(detailPanel)

            val lp = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT,
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                x = dp(12)
                y = dp(48)
            }

            fun applyExpandState(expanded: Boolean) {
                overlayExpanded = expanded
                toggleBtn.text = if (expanded) "▴" else "▾"
                detailPanel.visibility = if (expanded) View.VISIBLE else View.GONE
                val stLp = statusTv.layoutParams as LinearLayout.LayoutParams
                if (expanded) {
                    stLp.width = 0
                    stLp.weight = 1f
                    statusTv.maxWidth = Int.MAX_VALUE
                } else {
                    stLp.width = ViewGroup.LayoutParams.WRAP_CONTENT
                    stLp.weight = 0f
                    statusTv.maxWidth = dp(170)
                }
                statusTv.layoutParams = stLp
                (container.background as? GradientDrawable)?.cornerRadius = dp(if (expanded) 14 else 18).toFloat()
                val (sw, _) = getRealScreenSize()
                if (expanded) {
                    val maxX = (sw - dp(312)).coerceAtLeast(dp(8))
                    if (lp.x > maxX) lp.x = maxX
                    if (lp.x < dp(8)) lp.x = dp(8)
                }
                renderOverlayProgressLocked()
                try {
                    wm.updateViewLayout(container, lp)
                } catch (_: Throwable) {
                }
            }

            toggleBtn.setOnClickListener {
                applyExpandState(!overlayExpanded)
            }

            // Allow dragging the overlay pill/card out of the way
            var downX = 0
            var downY = 0
            var touchX = 0f
            var touchY = 0f
            statusTv.setOnTouchListener { _, ev ->
                when (ev.action) {
                    MotionEvent.ACTION_DOWN -> {
                        downX = lp.x
                        downY = lp.y
                        touchX = ev.rawX
                        touchY = ev.rawY
                        true
                    }
                    MotionEvent.ACTION_MOVE -> {
                        lp.x = downX + (ev.rawX - touchX).toInt()
                        lp.y = downY + (ev.rawY - touchY).toInt()
                        try {
                            wm.updateViewLayout(container, lp)
                        } catch (_: Throwable) {
                        }
                        true
                    }
                    else -> false
                }
            }

            try {
                wm.addView(container, lp)
                overlayRoot = container
                overlayStatusTv = statusTv
                overlayToggleBtn = toggleBtn
                overlayDetailPanel = detailPanel
                overlayProgressTrack = progressTrack
                overlayProgressFill = progressFill
                overlayStatsTv = statsTv
                overlayCurrentTv = currentTv
                overlayReasonTv = reasonTv
                overlayLogsTv = logsTv
                overlayParams = lp
                renderOverlayProgressLocked()
            } catch (t: Throwable) {
                PilotState.log("⚠️ 悬浮窗创建失败（不影响主流程）: ${t.message}")
            }
        }
    }

    fun updateOverlayText(text: String) {
        mainHandler.post {
            overlayStatusTv?.text = text
        }
    }

    fun updateOverlayProgress() {
        mainHandler.post {
            renderOverlayProgressLocked()
        }
    }

    private fun renderOverlayProgressLocked() {
        if (overlayRoot == null) return
        val total = PilotState.batchTotal
        val cur = PilotState.batchCurrentIndex
        val pct = if (total > 0) ((cur * 100) / total).coerceIn(0, 100) else 0
        val cash = String.format("%.2f", PilotState.sessionCashTotal)
        val codeTag = if (PilotState.batchCode.isNotBlank()) " · 目录 ${PilotState.batchCode}" else ""

        overlayStatsTv?.text = "进度 $cur/$total ($pct%) · 成功 ${PilotState.sessionCompleted} · 跳过 ${PilotState.sessionSkipped} · ¥$cash$codeTag"
        val actShort = PilotState.currentActivityShort.ifBlank { "-" }
        val stepStr = if (PilotState.currentStep > 0) "s${PilotState.currentStep}/${PilotState.currentMaxSteps}" else "准备中"
        val actStr = PilotState.currentAction.ifBlank { "-" }
        overlayCurrentTv?.text = "当前：$actShort · $stepStr · $actStr"
        overlayReasonTv?.text = "动作：${PilotState.currentDetail.ifBlank { PilotState.overlayText }}"
        overlayLogsTv?.text = PilotState.getRecentLogs(4)

        val track = overlayProgressTrack
        val fill = overlayProgressFill
        if (track != null && fill != null) {
            val density = resources.displayMetrics.density
            val trackW = if (track.width > 0) track.width else (288 * density).toInt()
            val fillW = if (total > 0) ((trackW * pct) / 100).coerceIn(if (cur > 0) (6 * density).toInt() else 0, trackW) else 0
            val flp = fill.layoutParams
            if (flp.width != fillW) {
                flp.width = fillW
                fill.layoutParams = flp
            }
        }
    }

    fun hideOverlay() {
        mainHandler.post {
            val v = overlayRoot ?: return@post
            try {
                windowManager?.removeView(v)
            } catch (_: Throwable) {
            }
            overlayRoot = null
            overlayStatusTv = null
            overlayToggleBtn = null
            overlayDetailPanel = null
            overlayProgressTrack = null
            overlayProgressFill = null
            overlayStatsTv = null
            overlayCurrentTv = null
            overlayReasonTv = null
            overlayLogsTv = null
            overlayParams = null
            overlayExpanded = false
        }
    }

    private fun setOverlayVisible(visible: Boolean) {
        mainHandler.post {
            overlayRoot?.visibility = if (visible) View.VISIBLE else View.INVISIBLE
        }
    }

    private fun setOverlayGesturePassthrough(passthrough: Boolean) {
        mainHandler.post {
            val root = overlayRoot ?: return@post
            val lp = overlayParams
            val wm = windowManager
            if (passthrough) {
                root.visibility = View.INVISIBLE
                if (lp != null && wm != null) {
                    lp.flags = lp.flags or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                    try {
                        wm.updateViewLayout(root, lp)
                    } catch (_: Throwable) {
                    }
                }
            } else {
                if (lp != null && wm != null) {
                    lp.flags = lp.flags and WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE.inv()
                    try {
                        wm.updateViewLayout(root, lp)
                    } catch (_: Throwable) {
                    }
                }
                root.visibility = View.VISIBLE
            }
        }
    }

    private suspend fun <T> withOverlayTouchPassthrough(block: suspend () -> T): T {
        val hadOverlay = overlayRoot != null && overlayRoot?.visibility == View.VISIBLE
        if (hadOverlay) {
            setOverlayGesturePassthrough(true)
            kotlinx.coroutines.delay(55)
        }
        return try {
            block()
        } finally {
            if (hadOverlay) {
                kotlinx.coroutines.delay(35)
                setOverlayGesturePassthrough(false)
            }
        }
    }

    suspend fun captureScreenJpegBase64(maxWidth: Int = 720, quality: Int = 74): CaptureResult {
        val hadOverlay = overlayRoot?.visibility == View.VISIBLE
        if (hadOverlay) {
            setOverlayVisible(false)
            kotlinx.coroutines.delay(90)
        }
        return try {
            suspendCancellableCoroutine { cont ->
                takeScreenshot(
                    Display.DEFAULT_DISPLAY,
                    mainExecutor,
                    object : TakeScreenshotCallback {
                        override fun onSuccess(screenshot: ScreenshotResult) {
                            val hb = screenshot.hardwareBuffer
                            var hwBmp: Bitmap? = null
                            var swBmp: Bitmap? = null
                            var scaled: Bitmap? = null
                            try {
                                hwBmp = Bitmap.wrapHardwareBuffer(hb, screenshot.colorSpace)
                                if (hwBmp == null) {
                                    if (cont.isActive) cont.resume(CaptureResult(ok = false, secureWindow = true, errorCode = -1))
                                    return
                                }
                                swBmp = hwBmp.copy(Bitmap.Config.ARGB_8888, false)
                                val srcW = swBmp.width
                                val srcH = swBmp.height
                                val targetBmp = if (srcW > maxWidth && maxWidth > 0) {
                                    val newH = (srcH.toFloat() * maxWidth / srcW).toInt().coerceAtLeast(1)
                                    scaled = Bitmap.createScaledBitmap(swBmp, maxWidth, newH, true)
                                    scaled
                                } else {
                                    swBmp
                                }
                                val baos = ByteArrayOutputStream()
                                targetBmp.compress(Bitmap.CompressFormat.JPEG, quality, baos)
                                val b64 = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)
                                if (cont.isActive) {
                                    cont.resume(
                                        CaptureResult(
                                            ok = true,
                                            imageB64 = b64,
                                            secureWindow = false,
                                            width = targetBmp.width,
                                            height = targetBmp.height,
                                        )
                                    )
                                }
                            } catch (t: Throwable) {
                                if (cont.isActive) cont.resume(CaptureResult(ok = false, errorCode = -2))
                            } finally {
                                scaled?.recycle()
                                swBmp?.recycle()
                                hwBmp?.recycle()
                                try {
                                    hb.close()
                                } catch (_: Throwable) {
                                }
                            }
                        }

                        override fun onFailure(errorCode: Int) {
                            val isSecure = (errorCode == ERROR_TAKE_SCREENSHOT_SECURE_WINDOW)
                            if (cont.isActive) {
                                cont.resume(CaptureResult(ok = false, secureWindow = isSecure, errorCode = errorCode))
                            }
                        }
                    }
                )
            }
        } finally {
            if (hadOverlay) {
                setOverlayVisible(true)
            }
        }
    }

    fun collectUiNodes(): JSONArray {
        val out = JSONArray()
        val roots = mutableListOf<AccessibilityNodeInfo>()
        try {
            val active = rootInActiveWindow
            if (active != null && active.packageName?.toString() != SELF_PACKAGE) {
                roots.add(active)
            }
        } catch (_: Throwable) {
        }
        if (roots.isEmpty()) {
            try {
                for (w in windows) {
                    val r = w.root ?: continue
                    val pkg = r.packageName?.toString().orEmpty()
                    if (pkg.isNotBlank() && pkg != SELF_PACKAGE && !pkg.startsWith("com.android.systemui")) {
                        roots.add(r)
                        break
                    }
                }
            } catch (_: Throwable) {
            }
        }

        val rect = Rect()
        fun walk(node: AccessibilityNodeInfo?, depth: Int) {
            if (node == null || depth > 28 || out.length() >= 220) return
            if (!node.isVisibleToUser) return
            val text = node.text?.toString()?.trim().orEmpty()
            val desc = node.contentDescription?.toString()?.trim().orEmpty()
            val clickable = node.isClickable
            val rid = node.viewIdResourceName?.toString().orEmpty()
            node.getBoundsInScreen(rect)
            val w = rect.width()
            val h = rect.height()
            if (w >= 10 && h >= 10 && (text.isNotEmpty() || desc.isNotEmpty() || clickable)) {
                val obj = JSONObject().apply {
                    put("text", text)
                    put("desc", desc)
                    put("resource_id", rid)
                    put("clickable", clickable)
                    put("bounds", JSONArray().put(rect.left).put(rect.top).put(rect.right).put(rect.bottom))
                }
                out.put(obj)
            }
            for (i in 0 until node.childCount) {
                walk(node.getChild(i), depth + 1)
            }
        }

        for (r in roots) {
            walk(r, 0)
        }
        return out
    }

    suspend fun performTap(x: Int, y: Int): Boolean {
        val (sw, sh) = getRealScreenSize()
        val cx = x.coerceIn(1, (sw - 1).coerceAtLeast(1)).toFloat()
        val cy = y.coerceIn(1, (sh - 1).coerceAtLeast(1)).toFloat()
        val path = Path().apply { moveTo(cx, cy) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 75L)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        return withOverlayTouchPassthrough {
            dispatchGestureSuspend(gesture)
        }
    }

    suspend fun performSwipe(direction: String): Boolean {
        val (w, h) = getRealScreenSize()
        val cx = w / 2f
        val cy = h / 2f
        val (x1, y1, x2, y2) = when (direction) {
            "up" -> listOf(cx, h * 0.78f, cx, h * 0.32f)
            "down" -> listOf(cx, h * 0.30f, cx, h * 0.76f)
            "left" -> listOf(w * 0.82f, cy, w * 0.18f, cy)
            "right" -> listOf(w * 0.18f, cy, w * 0.82f, cy)
            else -> listOf(cx, h * 0.78f, cx, h * 0.32f)
        }
        val path = Path().apply {
            moveTo(x1, y1)
            lineTo(x2, y2)
        }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 360L)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        return withOverlayTouchPassthrough {
            dispatchGestureSuspend(gesture)
        }
    }

    private suspend fun dispatchGestureSuspend(gesture: GestureDescription): Boolean =
        suspendCancellableCoroutine { cont ->
            val accepted = dispatchGesture(
                gesture,
                object : GestureResultCallback() {
                    override fun onCompleted(gestureDescription: GestureDescription?) {
                        if (cont.isActive) cont.resume(true)
                    }

                    override fun onCancelled(gestureDescription: GestureDescription?) {
                        if (cont.isActive) cont.resume(false)
                    }
                },
                mainHandler,
            )
            if (!accepted && cont.isActive) {
                cont.resume(false)
            }
        }

    fun performBack(): Boolean = performGlobalAction(GLOBAL_ACTION_BACK)

    private fun findEditableTarget(): AccessibilityNodeInfo? {
        val roots = mutableListOf<AccessibilityNodeInfo>()
        try {
            rootInActiveWindow?.let { roots.add(it) }
        } catch (_: Throwable) {
        }
        try {
            for (w in windows) {
                val r = w.root ?: continue
                val pkg = r.packageName?.toString().orEmpty()
                if (pkg.isNotBlank() && pkg != SELF_PACKAGE && !pkg.startsWith("com.android.systemui")) {
                    roots.add(r)
                }
            }
        } catch (_: Throwable) {
        }
        for (r in roots) {
            val focused = r.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
            if (focused != null && focused.isEditable) return focused
        }
        for (r in roots) {
            val editable = findFirstEditable(r, 0)
            if (editable != null) return editable
        }
        return null
    }

    private fun nodeContainsInsertedText(node: AccessibilityNodeInfo, expected: String): Boolean {
        return try {
            node.refresh()
            val cur = node.text?.toString()?.trim().orEmpty()
            val hint = node.hintText?.toString()?.trim().orEmpty()
            val probe = expected.trim().take(4)
            cur.isNotEmpty() && cur != hint && (probe.isEmpty() || cur.contains(probe))
        } catch (_: Throwable) {
            false
        }
    }

    fun performInputText(text: String): Boolean {
        val target = findEditableTarget() ?: return false
        target.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
        target.performAction(AccessibilityNodeInfo.ACTION_CLICK)
        try {
            Thread.sleep(80)
        } catch (_: InterruptedException) {
        }

        // 1. Try ACTION_PASTE via ClipboardManager so hybrid/WebView editors fire real input events,
        //    but VERIFY via node.refresh() because Honor/MagicOS may return true without pasting!
        try {
            val cm = getSystemService(CLIPBOARD_SERVICE) as? ClipboardManager
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("cmb_comment", text))
                Thread.sleep(60)
                val pasted = target.performAction(AccessibilityNodeInfo.ACTION_PASTE)
                if (pasted) {
                    Thread.sleep(140)
                    if (nodeContainsInsertedText(target, text)) {
                        return true
                    }
                }
            }
        } catch (_: Throwable) {
        }

        // 2. Fallback to ACTION_SET_TEXT + cursor selection (works reliably on Honor/MagicOS & native EditText)
        val args = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        val ok = target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)
        if (ok) {
            val sel = Bundle().apply {
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, text.length)
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, text.length)
            }
            target.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, sel)
        }
        return ok
    }

    private fun findFirstEditable(node: AccessibilityNodeInfo?, depth: Int): AccessibilityNodeInfo? {
        if (node == null || depth > 25) return null
        if (node.isEditable && node.isVisibleToUser) return node
        for (i in 0 until node.childCount) {
            val found = findFirstEditable(node.getChild(i), depth + 1)
            if (found != null) return found
        }
        return null
    }

    fun openCmbActivity(url: String): Boolean {
        return try {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                setClassName(CMB_PACKAGE, "cmb.pb.ui.SchemeEntryActivity")
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
            true
        } catch (t: Throwable) {
            PilotState.log("ℹ️ SchemeEntryActivity 回退到通用包唤起: ${t.message}")
            try {
                val fallback = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                    setPackage(CMB_PACKAGE)
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(fallback)
                true
            } catch (t2: Throwable) {
                PilotState.log("❌ 无法拉起招行活动链接: ${t2.message}")
                false
            }
        }
    }

    fun returnToMainApp() {
        try {
            val intent = Intent(this, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(intent)
        } catch (_: Throwable) {
        }
    }
}
