package com.bpa.breedsdk

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import android.content.res.AssetFileDescriptor
import kotlin.math.min
import kotlin.math.max

class BreedSdk(private val context: Context) {

    private val labels: List<String> by lazy {
        context.assets.open("labels.txt").bufferedReader().readLines()
    }

    private val interpreter: Interpreter by lazy {
        val model = loadModelFile("model.tflite")
        Interpreter(model, Interpreter.Options())
    }

    private fun loadModelFile(modelPath: String): MappedByteBuffer {
        val fileDescriptor: AssetFileDescriptor = context.assets.openFd(modelPath)
        FileInputStream(fileDescriptor.fileDescriptor).use { input ->
            val fileChannel: FileChannel = input.channel
            val startOffset: Long = fileDescriptor.startOffset
            val declaredLength: Long = fileDescriptor.declaredLength
            return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
        }
    }

    private val inputSize = 224
    private val LOW_CONF_THRESHOLD = 0.45f

    data class Prediction(val label: String, val confidence: Float)

    fun predict(bitmap: Bitmap): Pair<List<Prediction>, Map<String, Boolean>> {
        val input = ImageUtils.preprocess(bitmap, inputSize) // float32 [1,224,224,3] scaled 0..1
        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(input, output)

        val probs = output[0]
        val preds = probs.mapIndexed { i, p -> Prediction(labels[i], p) }
            .sortedByDescending { it.confidence }
            .take(3)

        val flags = mapOf(
            "isLowConfidence" to (preds.firstOrNull()?.confidence ?: 0f < LOW_CONF_THRESHOLD)
        )
        return Pair(preds, flags)
    }
}
