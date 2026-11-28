package com.localpilot.cmb

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.InputType
import android.view.Gravity
import android.view.ViewGroup.LayoutParams
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.UUID

class MainActivity : Activity() {

    private lateinit var accessStatusTv: TextView
    private lateinit var runStatusTv: TextView
    private lateinit var serverInput: EditText
    private lateinit var deviceNameInput: EditText
    private lateinit var codeInput: EditText
    private lateinit var limitInput: EditText
    private lateinit var tokenInput: EditText
    private lateinit var logTv: TextView
    private lateinit var logScroll: ScrollView

    private val prefs by lazy { getSharedPreferences("cmb_pilot_prefs", MODE_PRIVATE) }
    private val uiListener: () -> Unit = { runOnUiThread { refreshUi() } }

    private fun getOrCreateDeviceId(): String {
        val existing = prefs.getString("device_id", null)
        if (!existing.isNullOrBlank()) return existing
        val androidId = try {
            Settings.Secure.getString(contentResolver, Settings.Secure.ANDROID_ID)
        } catch (_: Throwable) {
            null
        }
        val modelSlug = (Build.MODEL ?: "phone").replace(Regex("[^A-Za-z0-9]+"), "")
        val suffix = (androidId ?: UUID.randomUUID().toString().replace("-", "")).takeLast(6)
        val id = "${modelSlug}_$suffix"
        prefs.edit().putString("device_id", id).apply()
        return id
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Migrate old v1.0 hardcoded "SsqN" preference to "auto" so all phones follow Mac global feed
        if (prefs.getInt("prefs_ver", 1) < 2) {
            val oldCode = prefs.getString("cmb_code", "")
            val editor = prefs.edit().putInt("prefs_ver", 2)
            if (oldCode == "SsqN" || oldCode.isNullOrBlank()) {
                editor.putString("cmb_code", "auto")
            }
            if ((prefs.getString("cmb_limit", "20")?.toIntOrNull() ?: 20) <= 20) {
                editor.putString("cmb_limit", "100")
            }
            editor.apply()
        }
        buildContentView()
        PilotState.addListener(uiListener)
        refreshUi()
    }

    override fun onResume() {
        super.onResume()
        refreshUi()
    }

    override fun onDestroy() {
        PilotState.removeListener(uiListener)
        super.onDestroy()
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun statusBarHeightPx(): Int {
        val resId = resources.getIdentifier("status_bar_height", "dimen", "android")
        return if (resId > 0) resources.getDimensionPixelSize(resId) else dp(28)
    }

    private fun cardBg(fillHex: String = "#FFFFFF", strokeHex: String = "#E5E7EB", radiusDp: Int = 14) =
        GradientDrawable().apply {
            setColor(Color.parseColor(fillHex))
            cornerRadius = dp(radiusDp).toFloat()
            setStroke(dp(1), Color.parseColor(strokeHex))
        }

    private fun btnStyle(btn: Button, bgHex: String, textHex: String = "#FFFFFF") {
        btn.setTextColor(Color.parseColor(textHex))
        btn.textSize = 14f
        btn.isAllCaps = false
        btn.typeface = Typeface.DEFAULT_BOLD
        btn.setPadding(dp(14), dp(11), dp(14), dp(11))
        btn.background = GradientDrawable().apply {
            setColor(Color.parseColor(bgHex))
            cornerRadius = dp(10).toFloat()
        }
    }

    private fun makeInput(hint: String, defaultVal: String, inputType: Int = InputType.TYPE_CLASS_TEXT): EditText {
        return EditText(this).apply {
            this.hint = hint
            setText(defaultVal)
            this.inputType = inputType
            textSize = 14f
            setTextColor(Color.parseColor("#111827"))
            setPadding(dp(12), dp(10), dp(12), dp(10))
            background = cardBg("#F9FAFB", "#D1D5DB", 10)
        }
    }

    private fun buildContentView() {
        val devId = getOrCreateDeviceId()
        val defaultName = prefs.getString("device_name", null)?.takeIf { it.isNotBlank() }
            ?: "${Build.BRAND}-${Build.MODEL}"

        val rootScroll = ScrollView(this).apply {
            setBackgroundColor(Color.parseColor("#F3F4F6"))
            isFillViewport = true
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), statusBarHeightPx() + dp(10), dp(16), dp(28))
        }

        // Header banner
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(16), dp(18), dp(16))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#DC2626"))
                cornerRadius = dp(16).toFloat()
            }
        }
        header.addView(TextView(this).apply {
            text = "招行红包助手 v1.2"
            setTextColor(Color.WHITE)
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
        })
        runStatusTv = TextView(this).apply {
            text = "状态：待命 · 本机 ID: $devId"
            setTextColor(Color.parseColor("#FEE2E2"))
            textSize = 12.5f
            setPadding(0, dp(4), 0, 0)
        }
        header.addView(runStatusTv)
        root.addView(header)

        // Accessibility permission card
        val permCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = cardBg()
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        accessStatusTv = TextView(this).apply {
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
        }
        permCard.addView(accessStatusTv)
        permCard.addView(TextView(this).apply {
            text = "提示：侧载安装若开关灰显，进“应用信息 → 右上角三点 → 允许受限设置”点一次即可。"
            setTextColor(Color.parseColor("#6B7280"))
            textSize = 12f
            setPadding(0, dp(4), 0, dp(10))
        })
        val openAccessBtn = Button(this).apply {
            text = "去开启 / 检查无障碍服务"
            btnStyle(this, "#1F2937")
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }
        permCard.addView(openAccessBtn)
        root.addView(permCard)

        // Server & device config card
        val cfgCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = cardBg()
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        cfgCard.addView(TextView(this).apply {
            text = "中控地址与本机标识（每台手机独立去重领全量）"
            setTextColor(Color.parseColor("#111827"))
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(0, 0, 0, dp(8))
        })
        serverInput = makeInput(
            "中控服务地址，如 http://your-server-ip:8765",
            prefs.getString("server_url", BuildConfig.DEFAULT_SERVER_URL) ?: BuildConfig.DEFAULT_SERVER_URL,
            InputType.TYPE_TEXT_VARIATION_URI,
        )
        cfgCard.addView(serverInput)

        deviceNameInput = makeInput(
            "本机别名（如 主力红米 / 备用机1）",
            defaultName,
        ).apply {
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        cfgCard.addView(deviceNameInput)

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        codeInput = makeInput(
            "auto=自动跟随中控最新",
            prefs.getString("cmb_code", "auto") ?: "auto",
        ).apply {
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1.25f).apply {
                marginEnd = dp(8)
            }
        }
        limitInput = makeInput(
            "条数",
            prefs.getString("cmb_limit", "100") ?: "100",
            InputType.TYPE_CLASS_NUMBER,
        ).apply {
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 0.75f)
        }
        row.addView(codeInput)
        row.addView(limitInput)
        cfgCard.addView(row)

        tokenInput = makeInput(
            "可选 Token（迁公网 VPS 时填写，局域网可留空）",
            prefs.getString("token", "") ?: "",
        ).apply {
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        cfgCard.addView(tokenInput)

        val testConnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(10)
            }
        }
        val testConnBtn = Button(this).apply {
            text = "测试连接"
            btnStyle(this, "#2563EB")
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(8) }
            setOnClickListener { testConnection(false) }
        }
        val syncBtn = Button(this).apply {
            text = "同步最新链接"
            btnStyle(this, "#059669")
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            setOnClickListener { testConnection(true) }
        }
        testConnRow.addView(testConnBtn)
        testConnRow.addView(syncBtn)
        cfgCard.addView(testConnRow)
        root.addView(cfgCard)

        // Action buttons card
        val actCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = cardBg()
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        val probeBtn = Button(this).apply {
            text = "① 5 秒探针测试（验招行截屏与手势）"
            btnStyle(this, "#D97706")
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
            setOnClickListener {
                savePrefs()
                PilotEngine.runCompatibilityProbe(
                    context = applicationContext,
                    serverUrl = serverInput.text.toString(),
                    token = tokenInput.text.toString(),
                    cmbCode = codeInput.text.toString().ifBlank { "auto" },
                    deviceId = getOrCreateDeviceId(),
                    deviceName = deviceNameInput.text.toString().trim().ifBlank { defaultName },
                )
            }
        }
        val startBtn = Button(this).apply {
            text = "② 开始自动领最新招行红包"
            btnStyle(this, "#DC2626")
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(10)
            }
            setOnClickListener {
                savePrefs()
                PilotEngine.runCmbBatch(
                    context = applicationContext,
                    serverUrl = serverInput.text.toString(),
                    token = tokenInput.text.toString(),
                    cmbCode = codeInput.text.toString().ifBlank { "auto" },
                    limit = limitInput.text.toString().toIntOrNull()?.coerceIn(1, 500) ?: 100,
                    deviceId = getOrCreateDeviceId(),
                    deviceName = deviceNameInput.text.toString().trim().ifBlank { defaultName },
                    refreshQueue = false,
                )
            }
        }
        val stopBtn = Button(this).apply {
            text = "停止当前任务"
            btnStyle(this, "#6B7280")
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
            setOnClickListener { PilotState.requestStop("在主界面点击停止") }
        }
        actCard.addView(probeBtn)
        actCard.addView(startBtn)
        actCard.addView(stopBtn)
        root.addView(actCard)

        // Real-time log panel
        val logCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = cardBg("#111827", "#374151", 14)
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, dp(260)).apply {
                topMargin = dp(12)
            }
        }
        val logHead = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        logHead.addView(TextView(this).apply {
            text = "实时运行日志"
            setTextColor(Color.parseColor("#F9FAFB"))
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
        })
        logHead.addView(TextView(this).apply {
            text = "清空"
            setTextColor(Color.parseColor("#9CA3AF"))
            textSize = 12f
            setPadding(dp(8), dp(2), dp(4), dp(2))
            setOnClickListener { PilotState.clearLogs() }
        })
        logCard.addView(logHead)

        logScroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                topMargin = dp(6)
            }
        }
        logTv = TextView(this).apply {
            setTextColor(Color.parseColor("#D1FAE5"))
            textSize = 11.5f
            typeface = Typeface.MONOSPACE
        }
        logScroll.addView(logTv)
        logCard.addView(logScroll)
        root.addView(logCard)

        rootScroll.addView(root)
        setContentView(rootScroll)
    }

    private fun savePrefs() {
        prefs.edit()
            .putString("server_url", serverInput.text.toString().trim())
            .putString("device_name", deviceNameInput.text.toString().trim())
            .putString("cmb_code", codeInput.text.toString().trim().ifBlank { "auto" })
            .putString("cmb_limit", limitInput.text.toString().trim().ifBlank { "100" })
            .putString("token", tokenInput.text.toString().trim())
            .apply()
    }

    private fun testConnection(refreshQueue: Boolean) {
        savePrefs()
        val url = serverInput.text.toString().trim()
        val code = codeInput.text.toString().trim().ifBlank { "auto" }
        val token = tokenInput.text.toString().trim()
        val devId = getOrCreateDeviceId()
        val devName = deviceNameInput.text.toString().trim().ifBlank { devId }
        PilotState.log(if (refreshQueue) "🔄 正在同步最新链接 ($code) ..." else "🔌 正在测试连接 $url ...")
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val api = PilotApiClient(url, token, deviceId = devId, deviceName = devName)
                val h = api.health()
                val q = api.fetchQueue(code, limit = 500, refresh = refreshQueue)
                withContext(Dispatchers.Main) {
                    PilotState.log(
                        "✅ 连接正常！引擎=${h.optString("profile")} | 活跃目录 ${q.code}: 共 ${q.totalCount} 条，本机已领 ${q.settledCount}，待领 ${q.remainingCount} | 本机账本 ¥${String.format("%.2f", q.ledgerTotal)}"
                    )
                }
            } catch (t: Throwable) {
                withContext(Dispatchers.Main) {
                    PilotState.log("❌ 连接失败: ${t.message}")
                }
            }
        }
    }

    private fun refreshUi() {
        val enabled = PilotAccessibilityService.instance != null
        accessStatusTv.text = if (enabled) "✅ 无障碍服务：已开启（就绪）" else "⚠️ 无障碍服务：未开启（需先开启）"
        accessStatusTv.setTextColor(Color.parseColor(if (enabled) "#059669" else "#D97706"))
        val running = PilotState.isRunning.get()
        runStatusTv.text = if (running) {
            "运行中 · ${PilotState.overlayText}"
        } else {
            "状态：${PilotState.statusText} · 本轮 ¥${String.format("%.2f", PilotState.sessionCashTotal)} · ID:${getOrCreateDeviceId()}"
        }
        logTv.text = PilotState.getLogsText().ifBlank { "短码填 auto 即可自动同步 Mac 最新招行链接；每台手机独立去重互不冲突。" }
        logScroll.post { logScroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }
}
