package com.bpa.breedsdk

import android.graphics.Bitmap
import android.graphics.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder

object ImageUtils {
    fun preprocess(src: Bitmap, size: Int): Array<Array<Array<FloatArray>>> {
        val scaled = Bitmap.createScaledBitmap(src, size, size, true)
        val input = Array(1) { Array(size) { Array(size) { FloatArray(3) } } }
        var idx = 0
        for (y in 0 until size) {
            for (x in 0 until size) {
                val px = scaled.getPixel(x, y)
                val r = ((px shr 16) and 0xFF) / 255.0f
                val g = ((px shr 8) and 0xFF) / 255.0f
                val b = (px and 0xFF) / 255.0f
                input[0][y][x][0] = r
                input[0][y][x][1] = g
                input[0][y][x][2] = b
                idx++
            }
        }
        return input
    }
}
