1. follow the whisper.cpp instructions to:
 - clone whisper.cpp
 - download a model, build whisper.cpp
 - test it on one of the samples

2. compile the bindings (instructions from here: https://pkg.go.dev/github.com/ggerganov/whisper.cpp/bindings/go#section-readme)
```
To use the bindings in your own software,

Import github.com/ggerganov/whisper.cpp/bindings/go/pkg/whisper (or github.com/ggerganov/whisper.cpp/bindings/go into your package;
Compile libwhisper.a (you can use make whisper in the bindings/go directory);
Link your go binary against whisper by setting the environment variables C_INCLUDE_PATH and LIBRARY_PATH to point to the whisper.h file directory and libwhisper.a file directory respectively.
Look at the Makefile in the bindings/go directory for an example.

```

3. adjust the paths in build.sh, run it
4. ./whisper_client