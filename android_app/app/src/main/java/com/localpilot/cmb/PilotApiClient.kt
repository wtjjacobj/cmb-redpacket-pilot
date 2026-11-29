package com.localpilot.cmb

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

data class QueueItem(
    val activityId: String,
    val url: String,
    val importDate: String,
)

data class QueueResponse(
    val code: String,
    val totalCount: Int,
    val settledCount: Int,
    val remainingCount: Int,
    val ledgerTotal: Double,
    val items: List<QueueItem>,
)

data class DecisionResponse(
    val source: String,
    val action: String,
    val forcedStatus: String?,
    val pageState: String,
    val tapPx: Pair<Int, Int>?,
    val swipeDir: String?,
    val inputText: String?,
    val claimedAmount: Double,
    val reason: String,
    val isLoginStop: Boolean,
    val postSleepMs: Long,
    val stepTokens: Int,
)

class PilotApiClient(
    rawBaseUrl: String,
    rawToken: String = "",
    private val deviceId: String = "default",
    private val deviceName: String = "",
) {
    private val baseUrl = rawBaseUrl.trim().trimEnd('/')
    private val token = rawToken.trim().replace(Regex("[\\r\\n\\s]+"), "")

    private fun enc(s: String): String = URLEncoder.encode(s.trim(), "UTF-8")

    private fun requestJson(method: String, path: String, body: JSONObject? = null, readTimeoutMs: Int = 65_000): JSONObject {
        var lastErr: Throwable? = null
        val retryDelays = longArrayOf(1500L, 3000L, 5000L)
        for (attempt in 0..retryDelays.size) {
            val url = URL("$baseUrl$path")
            val conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = method
                connectTimeout = 10_000
                readTimeout = readTimeoutMs
                setRequestProperty("Accept", "application/json")
                setRequestProperty("Connection", "close")
                if (token.isNotBlank()) {
                    setRequestProperty("X-Pilot-Token", token)
                }
                if (body != null) {
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json; charset=utf-8")
                }
            }
            try {
                if (body != null) {
                    OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
                        writer.write(body.toString())
                        writer.flush()
                    }
                }
                val code = conn.responseCode
                val stream = if (code in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream)
                val text = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }
                if (code in 200..299) {
                    return JSONObject(text)
                }
                if (code == 401) {
                    throw IllegalStateException("访问口令(Token)未填写或填错了(HTTP 401)！请向分享者索取口令，粘贴到「访问口令」输入框后再试")
                }
                if (code in listOf(502, 503, 504) && attempt < retryDelays.size) {
                    lastErr = IllegalStateException("HTTP $code: ${text.take(120)}")
                    Thread.sleep(retryDelays[attempt])
                    continue
                }
                throw IllegalStateException("HTTP $code: ${text.take(200)}")
            } catch (e: java.io.IOException) {
                lastErr = e
                if (attempt < retryDelays.size && !PilotState.stopRequested.get()) {
                    PilotState.log("⚠️ 公网连接抖动(${e.javaClass.simpleName})，${retryDelays[attempt] / 1000.0}s后自动重试(${attempt + 1}/${retryDelays.size})...")
                    try {
                        Thread.sleep(retryDelays[attempt])
                    } catch (_: InterruptedException) {
                        break
                    }
                    continue
                }
                throw e
            } finally {
                conn.disconnect()
            }
        }
        throw (lastErr ?: IllegalStateException("Network request failed"))
    }

    fun health(): JSONObject = requestJson("GET", "/health?device_id=${enc(deviceId)}", readTimeoutMs = 10_000)

    fun fetchQueue(code: String, limit: Int, refresh: Boolean = false): QueueResponse {
        val effCode = code.trim().ifBlank { "auto" }
        val j = requestJson(
            "GET",
            "/api/v1/cmb/queue?code=${enc(effCode)}&device_id=${enc(deviceId)}&device_name=${enc(deviceName)}&limit=$limit&refresh=$refresh",
            readTimeoutMs = 45_000,
        )
        val arr = j.optJSONArray("items") ?: JSONArray()
        val items = mutableListOf<QueueItem>()
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            items.add(
                QueueItem(
                    activityId = o.optString("activity_id"),
                    url = o.optString("url"),
                    importDate = o.optString("import_date"),
                )
            )
        }
        return QueueResponse(
            code = j.optString("code", effCode),
            totalCount = j.optInt("total_count"),
            settledCount = j.optInt("settled_count"),
            remainingCount = j.optInt("remaining_count"),
            ledgerTotal = j.optDouble("ledger_total", 0.0),
            items = items,
        )
    }

    fun probe(
        screenWidth: Int,
        screenHeight: Int,
        activityName: String,
        imageB64: String,
        secureWindow: Boolean,
        uiNodes: JSONArray,
    ): JSONObject {
        val payload = JSONObject().apply {
            put("device_id", deviceId)
            put("device_name", deviceName)
            put("screen_width", screenWidth)
            put("screen_height", screenHeight)
            put("activity_name", activityName)
            put("image_b64", imageB64)
            put("secure_window", secureWindow)
            put("ui_nodes", uiNodes)
        }
        return requestJson("POST", "/api/v1/cmb/probe", payload, readTimeoutMs = 20_000)
    }

    fun decide(
        sessionId: String,
        activityId: String,
        stepIdx: Int,
        screenWidth: Int,
        screenHeight: Int,
        activityName: String,
        imageB64: String,
        secureWindow: Boolean,
        uiNodes: JSONArray,
    ): DecisionResponse {
        val payload = JSONObject().apply {
            put("session_id", sessionId)
            put("device_id", deviceId)
            put("device_name", deviceName)
            put("activity_id", activityId)
            put("step_idx", stepIdx)
            put("screen_width", screenWidth)
            put("screen_height", screenHeight)
            put("activity_name", activityName)
            put("image_b64", imageB64)
            put("secure_window", secureWindow)
            put("ui_nodes", uiNodes)
        }
        val j = requestJson("POST", "/api/v1/cmb/decide", payload, readTimeoutMs = 90_000)
        val tapArr = j.optJSONArray("tap_px")
        val tapPx = if (tapArr != null && tapArr.length() == 2) {
            Pair(tapArr.getInt(0), tapArr.getInt(1))
        } else {
            null
        }
        val tokensObj = j.optJSONObject("tokens")
        return DecisionResponse(
            source = j.optString("source", "unknown"),
            action = j.optString("action", "wait"),
            forcedStatus = if (j.isNull("forced_status")) null else j.optString("forced_status", "").ifBlank { null },
            pageState = j.optString("page_state", "unknown"),
            tapPx = tapPx,
            swipeDir = if (j.isNull("swipe_dir")) null else j.optString("swipe_dir", "").ifBlank { null },
            inputText = if (j.isNull("input_text")) null else j.optString("input_text", "").ifBlank { null },
            claimedAmount = j.optDouble("claimed_amount", 0.0),
            reason = j.optString("reason", ""),
            isLoginStop = j.optBoolean("is_login_stop", false),
            postSleepMs = j.optLong("post_sleep_ms", 1400L),
            stepTokens = tokensObj?.optInt("total", 0) ?: 0,
        )
    }

    fun report(
        cmbCode: String,
        activityId: String,
        status: String,
        claimedAmount: Double,
        steps: Int,
        blockedReason: String,
        note: String,
    ): JSONObject {
        val payload = JSONObject().apply {
            put("device_id", deviceId)
            put("device_name", deviceName)
            put("cmb_code", cmbCode)
            put("activity_id", activityId)
            put("status", status)
            put("claimed_amount", claimedAmount)
            put("steps", steps)
            put("blocked_reason", blockedReason)
            put("note", note)
        }
        return requestJson("POST", "/api/v1/cmb/report", payload, readTimeoutMs = 15_000)
    }
}
