export C_INCLUDE_PATH="/Users/lklein/programming/coremlwhisper/whisper.cpp/include:/Users/lklein/programming/coremlwhisper/whisper.cpp/ggml/include"
export LIBRARY_PATH="/Users/lklein/programming/coremlwhisper/whisper.cpp/build_go/src:/Users/lklein/programming/coremlwhisper/whisper.cpp/build_go/ggml/src:/Users/lklein/programming/coremlwhisper/whisper.cpp/build_go/ggml/src/ggml-blas:/Users/lklein/programming/coremlwhisper/whisper.cpp/build_go/ggml/src/ggml-metal"
export GGML_METAL_PATH_RESOURCES="/Users/lklein/programming/coremlwhisper/whisper.cpp"

go build -ldflags "-extldflags '-framework Foundation -framework Metal -framework MetalKit -lggml-metal -lggml-blas'" -o whisper-client main.go