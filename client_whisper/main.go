package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/gen2brain/malgo"
	"github.com/ggerganov/whisper.cpp/bindings/go/pkg/whisper"
	"github.com/go-vgo/robotgo"
	hook "github.com/robotn/gohook"
)

var (
	// Audio recording state
	isListening      bool
	ctx              *malgo.AllocatedContext
	recordDevice     *malgo.Device
	pCapturedSamples []byte
	mutex            sync.Mutex

	// Store the last successfully recorded audio and its transcription
	lastCapturedSamples []byte
	lastTranscription   string

	// Add cooldown tracking to prevent rapid repeated triggers
	lastRetypeTime time.Time

	// Whisper model - loaded once at startup
	whisperModel whisper.Model
)

func main() {
	modelPath := "/Users/lklein/programming/coremlwhisper/whisper.cpp/models/ggml-large-v3-turbo.bin"

	// Initialize whisper model once at startup
	fmt.Printf("🚀 Loading whisper model from %s...\n", modelPath)
	var err error
	whisperModel, err = whisper.New(modelPath)
	if err != nil {
		fmt.Printf("Failed to load whisper model: %v\n", err)
		os.Exit(1)
	}
	defer whisperModel.Close()

	fmt.Println("✅ Whisper model loaded successfully!")
	fmt.Println()
	fmt.Println("🚀 Speech2Type - Local Whisper Mode")
	fmt.Println("--- Press Ctrl + Shift + S to start/stop listening ---")
	fmt.Println("--- Press Ctrl + Shift + Q to resend last audio ---")
	fmt.Println("--- Press Ctrl + Shift + 2 to retype last transcription ---")

	// Initialize malgo
	ctx, err = malgo.InitContext(nil, malgo.ContextConfig{}, func(message string) {
		fmt.Printf("LOG <%v>\n", message)
	})
	if err != nil {
		fmt.Println("Failed to initialize malgo:", err)
		os.Exit(1)
	}
	defer cleanup()

	// Register the hotkey: Ctrl + Shift + Q (Resend last audio)
	hook.Register(hook.KeyDown, []string{"q", "ctrl", "shift"}, func(e hook.Event) {
		if isListening {
			fmt.Println("Currently listening. Stop recording (Ctrl+Shift+S) before resending.")
			return
		}

		mutex.Lock()
		audioToSend := lastCapturedSamples
		mutex.Unlock()

		if len(audioToSend) == 0 {
			fmt.Println("No previous audio recording found to resend.")
			return
		}

		fmt.Println("🔁 Resending last recorded audio to Whisper...")
		handleAudioTranscription(audioToSend)
	})

	// Register the hotkey: Ctrl + Shift + S (Record only)
	hook.Register(hook.KeyDown, []string{"s", "ctrl", "shift"}, func(e hook.Event) {
		if isListening {
			stopRecordingAndSend()
		} else {
			startRecording()
		}
	})

	// Register the hotkey: Ctrl + Shift + 2 (Retype last transcription)
	hook.Register(hook.KeyDown, []string{"2", "ctrl", "shift"}, func(e hook.Event) {
		// Check for cooldown period (prevent multiple rapid triggers)
		if time.Since(lastRetypeTime) < 1*time.Second {
			fmt.Println("⚠️ Retype cooldown active, ignoring request")
			return
		}

		// Update last retype time
		lastRetypeTime = time.Now()

		// Get the transcription safely
		mutex.Lock()
		transcriptionToType := lastTranscription
		mutex.Unlock()

		if transcriptionToType == "" {
			fmt.Println("No previous transcription found to retype.")
			return
		}

		fmt.Println("⌨️ Retyping last transcription...")

		// Create a goroutine to type with a small delay to ensure all keys are released
		go func() {
			// Wait a short time to ensure all keys are released
			time.Sleep(300 * time.Millisecond)
			robotgo.TypeStr(transcriptionToType)
		}()
	})

	// Start the event hook
	s := hook.Start()
	<-hook.Process(s)
}

// Starts recording audio
func startRecording() {
	fmt.Println("🎤 Started Listening...")
	isListening = true

	deviceConfig := malgo.DefaultDeviceConfig(malgo.Capture)
	deviceConfig.Capture.Format = malgo.FormatS16
	deviceConfig.Capture.Channels = 1
	deviceConfig.SampleRate = 16000
	deviceConfig.Alsa.NoMMap = 1

	// Clear previous audio data
	mutex.Lock()
	pCapturedSamples = make([]byte, 0)
	mutex.Unlock()

	onRecvFrames := func(_, pSample []byte, framecount uint32) {
		mutex.Lock()
		pCapturedSamples = append(pCapturedSamples, pSample...)
		mutex.Unlock()
	}

	captureCallbacks := malgo.DeviceCallbacks{Data: onRecvFrames}

	var err error
	recordDevice, err = malgo.InitDevice(ctx.Context, deviceConfig, captureCallbacks)
	if err != nil {
		fmt.Println("Error initializing capture device:", err)
		return
	}

	err = recordDevice.Start()
	if err != nil {
		fmt.Println("Error starting capture device:", err)
		return
	}
}

// Stops recording and initiates the transcription process
func stopRecordingAndSend() {
	fmt.Println("🛑 Stopped Listening...")
	isListening = false

	if recordDevice != nil {
		// It's crucial to Stop() *before* Uninit()
		err := recordDevice.Stop()
		if err != nil {
			fmt.Println("Error stopping capture device:", err)
			// Continue anyway to try and process potentially captured audio
		}
		recordDevice.Uninit()
		recordDevice = nil
	} else {
		fmt.Println("No active recording device found.")
		return
	}

	mutex.Lock()
	samplesToProcess := pCapturedSamples
	// Store the recorded audio immediately, regardless of transcription success
	if len(pCapturedSamples) > 0 {
		lastCapturedSamples = make([]byte, len(pCapturedSamples))
		copy(lastCapturedSamples, pCapturedSamples)
		fmt.Println("📼 Recorded audio saved for potential resending.")
	}
	mutex.Unlock()

	if len(samplesToProcess) == 0 {
		fmt.Println("No audio recorded.")
		return
	}

	fmt.Println("📤 Processing recorded audio with Whisper...")
	// Call the handler function in a goroutine to avoid blocking
	go handleAudioTranscription(samplesToProcess)
}

// Handles local whisper transcription, storing results, and typing/pasting.
func handleAudioTranscription(audioData []byte) {
	// Make a local copy of the audio data to prevent race conditions
	audioDataCopy := make([]byte, len(audioData))
	copy(audioDataCopy, audioData)

	// Debug: Print raw PCM audio size
	fmt.Printf("📊 Raw PCM audio size: %s\n", formatBytes(len(audioDataCopy)))

	transcription, err := transcribeWithWhisper(audioDataCopy)
	if err != nil {
		fmt.Println("Error transcribing audio with Whisper:", err)
		return
	}

	fmt.Println("✅ Transcription received from Whisper:", transcription)

	// Store the transcription on success
	mutex.Lock()
	lastTranscription = transcription
	mutex.Unlock()

	// --- Clipboard/Typing Logic ---
	fmt.Println("⌨️  Pasting/Typing transcription...")
	originalClipboardContent, err := robotgo.ReadAll()
	if err != nil {
		fmt.Println("Warning: Could not read clipboard:", err)
		// Fallback to typing if clipboard read fails
		robotgo.TypeStr(transcription)
	} else {
		// Restore clipboard content when the function exits
		defer func() {
			if err := robotgo.WriteAll(originalClipboardContent); err != nil {
				fmt.Println("Warning: Could not restore clipboard:", err)
			}
		}()

		// Write transcription to clipboard and paste
		if err := robotgo.WriteAll(transcription); err != nil {
			fmt.Println("Warning: Could not write to clipboard:", err)
			// Fallback to typing if clipboard write fails
			robotgo.TypeStr(transcription)
		} else {
			robotgo.KeyTap("v", "cmd") // Or "ctrl" for Windows/Linux
		}
	}
}

// transcribeWithWhisper processes audio data using the loaded whisper model
func transcribeWithWhisper(audioData []byte) (string, error) {
	startTime := time.Now()
	fmt.Printf("⏱️  Starting Whisper transcription...\n")

	// Convert PCM bytes to float32 samples
	samples := pcmBytesToFloat32(audioData)
	fmt.Printf("📊 Converted to %d float32 samples\n", len(samples))

	// Create a fresh context for each transcription to avoid state issues
	ctx, err := whisperModel.NewContext()
	if err != nil {
		return "", fmt.Errorf("failed to create whisper context: %w", err)
	}

	// Process with whisper
	if err := ctx.Process(samples, nil, nil, nil); err != nil {
		return "", fmt.Errorf("whisper processing failed: %w", err)
	}

	// Extract transcription with proper spacing
	var transcription string
	for {
		segment, err := ctx.NextSegment()
		if err != nil {
			break
		}

		segmentText := strings.TrimSpace(segment.Text)
		if segmentText == "" {
			continue
		}

		// Add space between segments, but avoid double spaces
		if transcription != "" && !strings.HasSuffix(transcription, " ") && !strings.HasPrefix(segmentText, " ") {
			transcription += " "
		}

		transcription += segmentText
	}

	totalTime := time.Since(startTime)
	fmt.Printf("⏱️  Whisper transcription completed in: %v\n", totalTime)

	return transcription, nil
}

// pcmBytesToFloat32 converts PCM S16LE bytes to float32 samples
func pcmBytesToFloat32(audioData []byte) []float32 {
	samples := make([]float32, len(audioData)/2)
	for i := 0; i < len(audioData); i += 2 {
		// Convert bytes to int16 (little endian)
		sample := int16(binary.LittleEndian.Uint16(audioData[i : i+2]))
		// Convert to float32 and normalize to [-1, 1]
		samples[i/2] = float32(sample) / 32768.0
	}
	return samples
}

// formatBytes converts bytes to a human-readable format
func formatBytes(bytes int) string {
	const unit = 1024
	if bytes < unit {
		return fmt.Sprintf("%d B", bytes)
	}

	units := []string{"B", "KB", "MB", "GB", "TB"}

	value := float64(bytes)
	unitIndex := 0

	for value >= unit && unitIndex < len(units)-1 {
		value /= unit
		unitIndex++
	}

	if unitIndex == 0 {
		return fmt.Sprintf("%d %s", int(value), units[unitIndex])
	}

	return fmt.Sprintf("%.1f %s (%d bytes)", value, units[unitIndex], bytes)
}

// Cleanup malgo resources
func cleanup() {
	fmt.Println("Cleaning up malgo context...")
	if recordDevice != nil {
		recordDevice.Stop()
		recordDevice.Uninit()
	}
	if ctx != nil {
		ctx.Uninit()
		ctx.Free()
	}
}
