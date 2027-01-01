package com.example.morpheme_word_game

import android.content.Context
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.MotionEvent
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity: FlutterActivity() {
    private val CHANNEL = "com.example.morpheme_word_game/vibrate"

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL).setMethodCallHandler { call, result ->
            if (call.method == "vibrate") {
                val duration = (call.argument<Int>("duration") ?: 500).toLong()
                vibrateDevice(duration)
                result.success(null)
            } else if (call.method == "hideSystemBars") {
                hideSystemBars()
                scheduleHideSystemBars()
                result.success(null)
            } else {
                result.notImplemented()
            }
        }
    }

    private fun vibrateDevice(durationMs: Long) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vibratorManager = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
                val vibrator = vibratorManager.defaultVibrator
                vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 350, 120, 350), -1))
            } else {
                @Suppress("DEPRECATION")
                val vibrator = getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 350, 120, 350), -1))
                } else {
                    @Suppress("DEPRECATION")
                    vibrator.vibrate(longArrayOf(0, 350, 120, 350), -1)
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        configureEdgeToEdge()
        hideSystemBars()
        scheduleHideSystemBars()
    }

    override fun onResume() {
        super.onResume()
        hideSystemBars()
        scheduleHideSystemBars()
    }

    override fun onPostResume() {
        super.onPostResume()
        hideSystemBars()
        scheduleHideSystemBars()
    }

    private var isKeyboardOpen: Boolean = false
    private var lastHideBarsAt: Long = 0L

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus && !isKeyboardOpen) {
            hideSystemBars()
        }
    }

    override fun dispatchTouchEvent(ev: MotionEvent?): Boolean {
        if (ev?.action == MotionEvent.ACTION_UP && !isKeyboardOpen) {
            val now = android.os.SystemClock.uptimeMillis()
            if (now - lastHideBarsAt > 1500L) {
                hideSystemBars()
            }
        }
        return super.dispatchTouchEvent(ev)
    }

    private fun scheduleHideSystemBars() {
        val delays = longArrayOf(50, 150, 300, 500, 800, 1200)
        for (d in delays) {
            window.decorView.postDelayed({ hideSystemBars() }, d)
        }
    }

    private fun configureEdgeToEdge() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.attributes.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            window.attributes.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }

        window.decorView.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val imeBottom = insets.getInsets(WindowInsets.Type.ime()).bottom
                isKeyboardOpen = imeBottom > 0
                view.setPadding(0, 0, 0, imeBottom)
                WindowInsets.CONSUMED
            } else {
                @Suppress("DEPRECATION")
                val bottom = insets.systemWindowInsetBottom
                // Only apply bottom padding when the soft keyboard is open (ignore nav bar inset in immersive mode)
                val density = view.resources.displayMetrics.density
                val imeBottom = if (bottom > (100 * density)) bottom else 0
                isKeyboardOpen = imeBottom > 0
                view.setPadding(0, 0, 0, imeBottom)
                @Suppress("DEPRECATION")
                insets.consumeSystemWindowInsets()
            }
        }
    }

    private fun hideSystemBars() {
        lastHideBarsAt = android.os.SystemClock.uptimeMillis()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false)
            window.insetsController?.let { controller ->
                controller.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
                controller.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = (
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                or View.SYSTEM_UI_FLAG_FULLSCREEN
            )
        }
    }
}
