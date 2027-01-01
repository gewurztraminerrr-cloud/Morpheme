package com.example.morpheme_word_game

import android.content.Context
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsAnimation
import android.view.WindowInsetsController
import android.view.WindowManager
import android.view.autofill.AutofillManager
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
                if (!isKeyboardOpen) {
                    hideSystemBars()
                    scheduleHideSystemBars()
                }
                result.success(null)
            } else if (call.method == "setAutofillEnabled") {
                val enabled = call.argument<Boolean>("enabled") ?: false
                setAutofillEnabled(enabled)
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
        setAutofillEnabled(false)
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
    private var isImeAnimating: Boolean = false

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus && !isKeyboardOpen) {
            hideSystemBars()
        }
    }

    private fun setAutofillEnabled(enabled: Boolean) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            window.decorView.importantForAutofill = if (enabled) {
                View.IMPORTANT_FOR_AUTOFILL_YES
            } else {
                View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS
            }
            if (!enabled) {
                try {
                    getSystemService(AutofillManager::class.java)?.cancel()
                } catch (_: Exception) {}
            }
        }
    }

    private fun scheduleHideSystemBars() {
        val delays = longArrayOf(50, 150, 300, 500, 800, 1200)
        for (d in delays) {
            window.decorView.postDelayed({
                if (!isKeyboardOpen) hideSystemBars()
            }, d)
        }
    }

    private fun configureEdgeToEdge() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.setDecorFitsSystemWindows(false)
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
                if (!isImeAnimating && view.paddingBottom != imeBottom) {
                    view.setPadding(0, 0, 0, imeBottom)
                }
                WindowInsets.CONSUMED
            } else {
                @Suppress("DEPRECATION")
                val bottom = insets.systemWindowInsetBottom
                // Only apply bottom padding when the soft keyboard is open (ignore nav bar inset in immersive mode)
                val density = view.resources.displayMetrics.density
                val imeBottom = if (bottom > (100 * density)) bottom else 0
                isKeyboardOpen = imeBottom > 0
                if (view.paddingBottom != imeBottom) {
                    view.setPadding(0, 0, 0, imeBottom)
                }
                @Suppress("DEPRECATION")
                insets.consumeSystemWindowInsets()
            }
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.decorView.setWindowInsetsAnimationCallback(
                object : WindowInsetsAnimation.Callback(DISPATCH_MODE_CONTINUE_ON_SUBTREE) {
                    override fun onPrepare(animation: WindowInsetsAnimation) {
                        if ((animation.typeMask and WindowInsets.Type.ime()) != 0) {
                            isImeAnimating = true
                        }
                    }

                    override fun onStart(
                        animation: WindowInsetsAnimation,
                        bounds: WindowInsetsAnimation.Bounds
                    ): WindowInsetsAnimation.Bounds {
                        if ((animation.typeMask and WindowInsets.Type.ime()) != 0) {
                            val isOpening = window.decorView.rootWindowInsets?.isVisible(WindowInsets.Type.ime()) == true
                            val targetIme = bounds.upperBound.bottom
                            if (isOpening && targetIme > 0 && window.decorView.paddingBottom != targetIme) {
                                isKeyboardOpen = true
                                window.decorView.setPadding(0, 0, 0, targetIme)
                            }
                        }
                        return bounds
                    }

                    override fun onProgress(
                        insets: WindowInsets,
                        runningAnimations: MutableList<WindowInsetsAnimation>
                    ): WindowInsets {
                        return insets
                    }

                    override fun onEnd(animation: WindowInsetsAnimation) {
                        if ((animation.typeMask and WindowInsets.Type.ime()) != 0) {
                            isImeAnimating = false
                            val finalIme = window.decorView.rootWindowInsets?.getInsets(WindowInsets.Type.ime())?.bottom ?: 0
                            isKeyboardOpen = finalIme > 0
                            if (window.decorView.paddingBottom != finalIme) {
                                window.decorView.setPadding(0, 0, 0, finalIme)
                            }
                        }
                    }
                }
            )
        }
    }

    private fun hideSystemBars() {
        if (isKeyboardOpen) return
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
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
