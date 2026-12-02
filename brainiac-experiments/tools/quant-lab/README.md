# Quantization lab (Python research tooling)

Experiments toward running much larger models on a 16 GB GPU: how few bits per weight a model can
take, and which math tricks keep quality. Not part of the Java build.

- `qlab.py`: quantizers (round-to-nearest, Lloyd-Max scalar, E8 lattice codebook, entropy-coded E8,
  bitshift trellis with Viterbi in C or numba), randomized Hadamard rotation, error metrics.
- `gptq.py`: Hessian-aware column-by-column quantization (GPTQ / LDLQ).
- `build_codes.py SRC.gguf IMATRIX OUT.npz METHOD [alpha] [L]`: quantizes the inner matrices of a GGUF
  (importance whitening by imatrix^alpha, Hadamard rotation, then the method) into compact codes.
- `rebuild.py SRC.gguf CODES.npz OUT.gguf`: decodes the codes into a GGUF llama.cpp can run, to
  measure perplexity.
- `trellis.c`: the Viterbi search in C (`gcc -O3 -march=native -fopenmp -shared -fPIC -o libtrellis.so trellis.c`);
  without it, numba is used.
