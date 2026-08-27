package com.example.gulmadetektor // Disesuaikan dengan package Android Anda

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class WeedDetector(context: Context, modelName: String = "best_model_unet_float32.tflite") {

    private var interpreter: Interpreter
    
    // Konfigurasi persis seperti Python
    private val IMAGE_SIZE = 512
    private val NUM_CLASSES = 3
    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std = floatArrayOf(0.229f, 0.224f, 0.225f)
    
    // Warna Output
    private val COLOR_TANAMAN = Color.argb(150, 61, 245, 61) // Hijau transparan
    private val COLOR_GULMA = Color.argb(200, 250, 50, 83)   // Merah transparan

    init {
        val modelBuffer = loadModelFile(context, modelName)
        val options = Interpreter.Options()
        // Gunakan 4 thread agar deteksi lebih cepat di HP
        options.setNumThreads(4) 
        interpreter = Interpreter(modelBuffer, options)
    }

    private fun loadModelFile(context: Context, modelName: String): ByteBuffer {
        val assetFileDescriptor = context.assets.openFd(modelName)
        val fileInputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = fileInputStream.channel
        val startOffset = assetFileDescriptor.startOffset
        val declaredLength = assetFileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    fun detect(inputBitmap: Bitmap): Bitmap {
        // 1. Resize gambar paksa ke 512x512
        val resizedBitmap = Bitmap.createScaledBitmap(inputBitmap, IMAGE_SIZE, IMAGE_SIZE, true)
        
        // 2. Siapkan wadah input (ByteBuffer) format NHWC: [1, 512, 512, 3]
        // 1 batch * 512 * 512 * 3 channel * 4 bytes(float)
        val inputBuffer = ByteBuffer.allocateDirect(1 * IMAGE_SIZE * IMAGE_SIZE * 3 * 4)
        inputBuffer.order(ByteOrder.nativeOrder())
        
        // Ekstrak pixel dari bitmap
        val intValues = IntArray(IMAGE_SIZE * IMAGE_SIZE)
        resizedBitmap.getPixels(intValues, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)

        // Normalisasi ke NHWC (Merah, Hijau, Biru berurutan per pixel)
        val pixelCount = IMAGE_SIZE * IMAGE_SIZE
        for (i in 0 until pixelCount) {
            val pixelValue = intValues[i]
            
            val r = ((pixelValue shr 16) and 0xFF) / 255.0f
            val g = ((pixelValue shr 8) and 0xFF) / 255.0f
            val b = (pixelValue and 0xFF) / 255.0f

            val normR = (r - mean[0]) / std[0]
            val normG = (g - mean[1]) / std[1]
            val normB = (b - mean[2]) / std[2]

            // TFLite default format (NHWC) menaruh RGB secara sekuensial per pixel
            inputBuffer.putFloat(normR)
            inputBuffer.putFloat(normG)
            inputBuffer.putFloat(normB)
        }

        // 3. Siapkan wadah output format NHWC: [1, 512, 512, 3]
        val outputArray = Array(1) { Array(IMAGE_SIZE) { Array(IMAGE_SIZE) { FloatArray(3) } } }

        // 4. Lakukan Inferensi / Deteksi
        interpreter.run(inputBuffer, outputArray)

        // 5. Post-processing (Argmax & Pewarnaan Masking)
        val outputBitmap = Bitmap.createBitmap(IMAGE_SIZE, IMAGE_SIZE, Bitmap.Config.ARGB_8888)
        
        for (y in 0 until IMAGE_SIZE) {
            for (x in 0 until IMAGE_SIZE) {
                // Di NHWC, channel (3 class) berada di urutan index paling belakang
                val probBackground = outputArray[0][y][x][0]
                val probTanaman = outputArray[0][y][x][1]
                val probGulma = outputArray[0][y][x][2]

                // Cari class dengan probabilitas tertinggi (Argmax)
                var maxProb = probBackground
                var classId = 0
                
                if (probTanaman > maxProb) {
                    maxProb = probTanaman
                    classId = 1
                }
                if (probGulma > maxProb) {
                    maxProb = probGulma
                    classId = 2
                }

                // Warnai pixel sesuai kelas pemenang
                when (classId) {
                    0 -> outputBitmap.setPixel(x, y, Color.TRANSPARENT)
                    1 -> outputBitmap.setPixel(x, y, COLOR_TANAMAN)
                    2 -> outputBitmap.setPixel(x, y, COLOR_GULMA)
                }
            }
        }

        // Return mask berukuran 512x512
        return outputBitmap
    }

    fun close() {
        interpreter.close()
    }
}
