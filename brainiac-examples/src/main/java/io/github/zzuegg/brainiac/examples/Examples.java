package io.github.zzuegg.brainiac.examples;

/**
 * Runs an example by name: {@code ./gradlew :brainiac-examples:run --args=iris}.
 */
public final class Examples {

    private Examples() {
    }

    /**
     * Runs the named example, or lists them.
     *
     * @param args {@code xor}, {@code spiral} or {@code iris}
     */
    public static void main(String[] args) {
        String name = args.length > 0 ? args[0] : "";
        switch (name) {
            case "xor" -> XorExample.main(new String[0]);
            case "spiral" -> SpiralExample.main(new String[0]);
            case "iris" -> IrisExample.main(new String[0]);
            case "sequence" -> SequenceExample.main(new String[0]);
            case "sentiment" -> SentimentExample.main(new String[0]);
            case "brain" -> BrainExample.main(new String[0]);
            case "rl" -> RlExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "mnist" -> {
                try {
                    MnistExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
                } catch (java.io.IOException e) {
                    throw new java.io.UncheckedIOException(e);
                }
            }
            case "gpu" -> GpuExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "bench" -> BenchmarkExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "evolve" -> EvolveExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "chat" -> ChatExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "llmbench" -> LlmBenchExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "image" -> ImageExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "video" -> VideoExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "narration" -> {
                try {
                    NarrationExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
                } catch (java.io.IOException e) {
                    throw new java.io.UncheckedIOException(e);
                }
            }
            case "wanprobe" -> WanProbeExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            case "race" -> RaceExample.main(java.util.Arrays.copyOfRange(args, 1, args.length));
            default -> System.out.println("""
                    Usage: ./gradlew :brainiac-examples:run --args=<example>
                      xor     learn XOR with a tiny network
                      spiral  classify three spiral arms
                      iris    classify iris flowers from CSV
                      sequence  forecast a wave with an LSTM, reverse digits with a transformer
                      sentiment  learn word embeddings to read made-up reviews
                      rl      reinforcement learning: cliff walk, cart-pole, pendulum
                      brain   a growing brain: regions, sparse rewiring, new neurons
                      mnist   recognize handwritten digits with a CNN (downloads MNIST)
                      gpu     list devices, compare CPU and GPU speed
                      bench   run any model on any task: bench <task> [model...] [--epochs N]
                      evolve  evolve a network design with a genetic algorithm: evolve <task> [--population N]
                              [--generations G] [--mutate connections,neurons,activations,...]
                      chat    chat with a model downloaded from Hugging Face: chat <model dir or .gguf>
                              [--prompt text] [--device vulkan] [--dtype f16] [--max N] [--temperature T]
                      llmbench  a language model's speed and knowledge: llmbench <model dir or .gguf> speed
                              [--pp 512] [--tg 128] [--threads N], or knowledge [--mmlu|--arc|--hellaswag file.jsonl]
                              [--limit 300] [--ppl wiki.test.raw] [--ctx 512] [--chunks 40]
                      image   generate images with Stable Diffusion: image <diffusers folder or .safetensors> <prompt>
                              [--size WxH] [--steps N] [--seed S] [--count N] [--negative text]
                      narration  record a game narrator's numbers with Qwen3-TTS, compare splicing
                              with whole lines: narration --base <Base folder> --whisper <folder>
                              [--design <VoiceDesign folder>] [--out dir] [--language de|en] [--quick]
                      video   generate a short video with Wan: video <model folder> <prompt>
                              [--size WxH] [--frames N] [--steps N] [--seed S] [--avi]
                      race    cars learn to race and overtake: race train | race watch [--model F]""");
        }
    }
}
