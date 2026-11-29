package com.localpilot.cmb

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.provider.Settings
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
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
        // Migrate old preferences: default to "auto" feed and 500 (claim all)
        if (prefs.getInt("prefs_ver", 1) < 3) {
            val oldCode = prefs.getString("cmb_code", "")
            val editor = prefs.edit().putInt("prefs_ver", 3)
            if (oldCode == "SsqN" || oldCode.isNullOrBlank()) {
                editor.putString("cmb_code", "auto")
            }
            if ((prefs.getString("cmb_limit", "500")?.toIntOrNull() ?: 500) <= 100) {
                editor.putString("cmb_limit", "500")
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
            text = "招行红包助手 v1.2.6"
            setTextColor(Color.WHITE)
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
        })
        runStatusTv = TextView(this).apply {
            text = "状态：待命 · 免配置打开即用（默认领全部红包）"
            setTextColor(Color.parseColor("#FEE2E2"))
            textSize = 12.5f
            setPadding(0, dp(4), 0, 0)
        }
        header.addView(runStatusTv)
        root.addView(header)

        // Step 1: Accessibility permission card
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
            text = "① 去开启 / 检查无障碍服务"
            btnStyle(this, "#1F2937")
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            }
        }
        permCard.addView(openAccessBtn)
        root.addView(permCard)

        // Step 2: Primary one-tap action card (front and center!)
        val actCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(14))
            background = cardBg()
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        actCard.addView(TextView(this).apply {
            text = "先手动登录招商银行 App，再点下方按钮一键领全部红包："
            setTextColor(Color.parseColor("#374151"))
            textSize = 13f
            setPadding(0, 0, 0, dp(10))
        })
        val startBtn = Button(this).apply {
            text = "② 一键开始自动领全部招行红包"
            btnStyle(this, "#DC2626")
            textSize = 15.5f
            setPadding(dp(14), dp(14), dp(14), dp(14))
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
            setOnClickListener {
                savePrefs()
                PilotEngine.runCmbBatch(
                    context = applicationContext,
                    serverUrl = serverInput.text.toString(),
                    token = tokenInput.text.toString(),
                    cmbCode = codeInput.text.toString().ifBlank { "auto" },
                    limit = limitInput.text.toString().toIntOrNull()?.coerceIn(1, 500) ?: 500,
                    deviceId = getOrCreateDeviceId(),
                    deviceName = deviceNameInput.text.toString().trim().ifBlank { defaultName },
                    refreshQueue = false,
                )
            }
        }
        val subActRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(10)
            }
        }
        val probeBtn = Button(this).apply {
            text = "5 秒探针测试"
            btnStyle(this, "#D97706")
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(8) }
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
        val stopBtn = Button(this).apply {
            text = "停止当前任务"
            btnStyle(this, "#6B7280")
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            setOnClickListener { PilotState.requestStop("在主界面点击停止") }
        }
        subActRow.addView(probeBtn)
        subActRow.addView(stopBtn)
        actCard.addView(startBtn)
        actCard.addView(subActRow)
        root.addView(actCard)

        // Collapsible advanced config card (collapsed by default when server URL is pre-configured!)
        val savedServerUrl = prefs.getString("server_url", BuildConfig.DEFAULT_SERVER_URL) ?: BuildConfig.DEFAULT_SERVER_URL
        val hasServerPreconfigured = savedServerUrl.isNotBlank()

        val cfgCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
            background = cardBg()
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        val cfgBody = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = if (hasServerPreconfigured) View.GONE else View.VISIBLE
            setPadding(0, dp(10), 0, 0)
        }
        val cfgToggleTv = TextView(this).apply {
            text = if (hasServerPreconfigured) {
                "▸ 高级设置（已自动配置好，普通用户无需填写）"
            } else {
                "▾ 高级设置（请填写你的中控服务地址）"
            }
            setTextColor(Color.parseColor("#4B5563"))
            textSize = 13.5f
            typeface = Typeface.DEFAULT_BOLD
            setOnClickListener {
                val expanding = cfgBody.visibility != View.VISIBLE
                cfgBody.visibility = if (expanding) View.VISIBLE else View.GONE
                text = if (expanding) {
                    "▾ 高级设置（收起）"
                } else {
                    "▸ 高级设置（已自动配置好，普通用户无需填写）"
                }
            }
        }
        cfgCard.addView(cfgToggleTv)

        serverInput = makeInput(
            "中控服务地址，如 http://your-server-ip:8765",
            savedServerUrl,
            InputType.TYPE_TEXT_VARIATION_URI,
        )
        cfgBody.addView(serverInput)

        deviceNameInput = makeInput(
            "本机别名（自动识别型号，可改名）",
            defaultName,
        ).apply {
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        cfgBody.addView(deviceNameInput)

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        codeInput = makeInput(
            "auto=自动跟随最新",
            prefs.getString("cmb_code", "auto") ?: "auto",
        ).apply {
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1.25f).apply {
                marginEnd = dp(8)
            }
        }
        limitInput = makeInput(
            "条数(500=全部)",
            prefs.getString("cmb_limit", "500") ?: "500",
            InputType.TYPE_CLASS_NUMBER,
        ).apply {
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 0.75f)
        }
        row.addView(codeInput)
        row.addView(limitInput)
        cfgBody.addView(row)

        tokenInput = makeInput(
            "可选口令（默认无需填写）",
            prefs.getString("token", "") ?: "",
        ).apply {
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(8)
            }
        }
        cfgBody.addView(tokenInput)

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
        cfgBody.addView(testConnRow)
        cfgCard.addView(cfgBody)
        root.addView(cfgCard)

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

        // WeChat Official Account follow card for future updates
        val followCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
            background = cardBg("#FFFFFF", "#E5E7EB", 14)
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        followCard.addView(TextView(this).apply {
            text = "📢 关注公众号「云中雀君」获取后续版本更新"
            setTextColor(Color.parseColor("#111827"))
            textSize = 14.5f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
        })
        followCard.addView(TextView(this).apply {
            text = "新版本发布、最新活动同步与适配通知都会第一时间推送，保存二维码后用微信扫一扫或直接搜名称关注"
            setTextColor(Color.parseColor("#6B7280"))
            textSize = 12f
            gravity = Gravity.CENTER
            setPadding(dp(4), dp(4), dp(4), dp(10))
        })
        val qrView = ImageView(this).apply {
            setImageResource(R.drawable.qr_wechat_official)
            adjustViewBounds = true
            scaleType = ImageView.ScaleType.FIT_CENTER
            layoutParams = LinearLayout.LayoutParams(dp(210), LayoutParams.WRAP_CONTENT)
        }
        followCard.addView(qrView)

        val followBtnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = dp(12)
            }
        }
        val saveQrBtn = Button(this).apply {
            text = "保存二维码到相册"
            btnStyle(this, "#059669")
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(8)
            }
            setOnClickListener { saveQrToGallery() }
        }
        val copyMpBtn = Button(this).apply {
            text = "复制「云中雀君」"
            btnStyle(this, "#2563EB")
            layoutParams = LinearLayout.LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            setOnClickListener {
                try {
                    val cm = getSystemService(CLIPBOARD_SERVICE) as? ClipboardManager
                    cm?.setPrimaryClip(ClipData.newPlainText("wechat_official", "云中雀君"))
                    Toast.makeText(this@MainActivity, "已复制「云中雀君」，去微信搜索关注即可", Toast.LENGTH_SHORT).show()
                } catch (_: Throwable) {
                }
            }
        }
        followBtnRow.addView(saveQrBtn)
        followBtnRow.addView(copyMpBtn)
        followCard.addView(followBtnRow)
        root.addView(followCard)

        rootScroll.addView(root)
        setContentView(rootScroll)
    }

    private fun saveQrToGallery() {
        try {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "yunzhongquejun_qr_${System.currentTimeMillis()}.jpg")
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/招行红包助手")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri == null) {
                Toast.makeText(this, "保存失败，请直接截屏后微信扫码", Toast.LENGTH_SHORT).show()
                return
            }
            resources.openRawResource(R.drawable.qr_wechat_official).use { input ->
                contentResolver.openOutputStream(uri)?.use { output ->
                    input.copyTo(output)
                }
            }
            values.clear()
            values.put(MediaStore.Images.Media.IS_PENDING, 0)
            contentResolver.update(uri, values, null, null)
            Toast.makeText(this, "✅ 二维码已保存到相册，打开微信扫一扫即可关注", Toast.LENGTH_LONG).show()
        } catch (t: Throwable) {
            Toast.makeText(this, "保存失败(${t.message})，可直接截屏微信扫码", Toast.LENGTH_SHORT).show()
        }
    }

    private fun savePrefs() {
        prefs.edit()
            .putString("server_url", serverInput.text.toString().trim())
            .putString("device_name", deviceNameInput.text.toString().trim())
            .putString("cmb_code", codeInput.text.toString().trim().ifBlank { "auto" })
            .putString("cmb_limit", limitInput.text.toString().trim().ifBlank { "500" })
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
