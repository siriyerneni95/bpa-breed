# BPA Integration Contract (Deeplink/Intent)

## Option A: In-app SDK
- Include `BreedSDK` as a Gradle module or AAR.
- Synchronous call:
```kotlin
val predictor = BreedSdk(context)
val (top3, flags) = predictor.predict(bitmap)
// Persist choice to BPA form; if flags["isLowConfidence"] == true, prompt review.
```

## Option B: Sidecar via Intent (recommended for pilot)
- BPA launches `com.bpa.breedsdk.CaptureActivity` (to be added in app host) with:
```
action = "com.bpa.ACTION_BREED_PREDICT"
extras: { "sessionId": String }
```
- On success, return:
```
resultCode = RESULT_OK
extras: {
  "sessionId": String,
  "top3": "[{\"label\":\"Murrah\",\"confidence\":0.88}, ...]",
  "flags": "{\"isLowConfidence\":false}"
}
```
- On cancel/failure, `RESULT_CANCELED` with `error`.
