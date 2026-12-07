package io.github.zzuegg.brainiac.examples;

import io.github.zzuegg.brainiac.io.ChatTemplate;
import io.github.zzuegg.brainiac.io.PretrainedTokenizer;
import io.github.zzuegg.brainiac.llm.Generator;
import io.github.zzuegg.brainiac.llm.LanguageModel;
import io.github.zzuegg.brainiac.llm.Llama;
import io.github.zzuegg.brainiac.llm.Qwen35;
import io.github.zzuegg.brainiac.llm.Qwen4;
import io.github.zzuegg.brainiac.llm.Sampling;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Chats with a pretrained model downloaded from Hugging Face: a model directory (such as
 * {@code SmolLM2-135M-Instruct} or {@code Qwen2.5-0.5B-Instruct}) or a {@code .gguf} file.
 *
 * <pre>
 * ./gradlew :brainiac-examples:run --args="chat models/Qwen2.5-0.5B-Instruct --prompt 'Name three rivers.'"
 * ./gradlew :brainiac-examples:run --args="chat models/qwen2.5-0.5b-instruct-q8_0.gguf --device vulkan"
 * </pre>
 *
 * Without {@code --prompt} it reads questions from the console. Options: {@code --device
 * cpu|vulkan|<part of a name>}, {@code --dtype f32|f16|bf16}, {@code --max N},
 * {@code --temperature T} (0 for greedy), {@code --top-p P}, {@code --kv8} (an 8-bit
 * key/value cache), {@code --no-fuse} (keep q, k, v and gate, up as separate products),
 * {@code --gpu-layers N} (only the last N blocks on the device, the rest on the CPU: for
 * models larger than the GPU's memory), {@code --cpu-experts} (a mixture of experts from a
 * {@code .gguf} with its experts on the CPU, read in place from the file, and the rest on the
 * device: for models many times larger than the GPU's memory, even larger than RAM) and
 * {@code --gpu-expert-layers N} (with {@code --cpu-experts}, the first N blocks keep their
 * experts on the device, to use its spare memory) and {@code --gpu-expert-cache GB} (with
 * {@code --cpu-experts}, copies of the most used experts on the device, up to GB gigabytes).
 */
public final class ChatExample {

    private ChatExample() {
    }

    /**
     * Runs the example.
     *
     * @param args the model path and options
     */
    public static void main(String[] args) {
        // UTF-8 whatever the console's code page (Windows: Cp1252), so "Rhône" survives Gradle
        // and terminals that read UTF-8
        System.setOut(new java.io.PrintStream(new java.io.FileOutputStream(java.io.FileDescriptor.out), true,
                StandardCharsets.UTF_8));
        if (args.length == 0) {
            System.out.println("Usage: chat <model directory or .gguf> [--prompt text] [--device name] [--dtype f32|f16]"
                    + " [--max N] [--temperature T] [--top-p P] [--kv8] [--no-fuse] [--gpu-layers N]"
                    + " [--cpu-experts] [--gpu-expert-layers N] [--gpu-expert-cache GB]");
            return;
        }
        Path path = Path.of(args[0]);
        String prompt = null;
        String deviceName = "best";
        DType dtype = null;
        int max = 256;
        float temperature = 0.7f;
        float topP = 0.9f;
        boolean kv8 = false;
        boolean fuse = true;
        int gpuLayers = -1;
        boolean cpuExperts = false;
        int gpuExpertLayers = 0;
        double expertCacheGb = 0;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--prompt" -> prompt = args[++i];
                case "--device" -> deviceName = args[++i];
                case "--dtype" -> dtype = switch (args[++i]) {
                    case "f16" -> DType.FLOAT16;
                    case "bf16" -> DType.BFLOAT16;
                    default -> DType.FLOAT32;
                };
                case "--max" -> max = Integer.parseInt(args[++i]);
                case "--temperature" -> temperature = Float.parseFloat(args[++i]);
                case "--top-p" -> topP = Float.parseFloat(args[++i]);
                case "--kv8" -> kv8 = true;
                case "--no-fuse" -> fuse = false;
                case "--gpu-layers" -> gpuLayers = Integer.parseInt(args[++i]);
                case "--cpu-experts" -> cpuExperts = true;
                case "--gpu-expert-layers" -> gpuExpertLayers = Integer.parseInt(args[++i]);
                case "--gpu-expert-cache" -> expertCacheGb = Double.parseDouble(args[++i]);
                default -> throw new IllegalArgumentException("unknown option " + args[i]);
            }
        }
        Device device = device(deviceName);
        if (dtype == null) {
            dtype = defaultType(path, device);
        }
        long start = System.nanoTime();
        LanguageModel language = null;
        Llama model = null;
        if (Qwen35.reads(path)) {
            language = Qwen35.load(path, device);   // Qwen3.5 and PrismML's Bonsai: delta net layers
        } else if (Qwen4.reads(path)) {
            language = Qwen4.load(path, device);   // Qwen4: delta nets, hyper-connections, n-gram embeddings
        } else if (cpuExperts) {
            model = Llama.loadExpertsOnCpu(path, device, dtype, gpuExpertLayers);
            if (expertCacheGb > 0) {
                model.cacheExperts(device, (long) (expertCacheGb * 1e9));
            }
        } else if (gpuLayers >= 0 && device.kind() != Device.Kind.CPU) {
            model = Llama.load(path, Device.cpu(), DType.FLOAT32);
            model.offload(device, dtype, Math.min(gpuLayers, model.config().layers()));
        } else {
            model = Llama.load(path, device, dtype);
        }
        if (model != null) {
            model.quantizeCache(kv8);
            if (fuse) {
                model.fuseProjections();
            }
            language = model;
        }
        PretrainedTokenizer tok = PretrainedTokenizer.load(path);
        System.out.printf("%s on %s as %s, loaded in %.1f s%n", language, device, dtype, (System.nanoTime() - start) / 1e9);
        Set<Integer> stops = Generator.stopTokens(path, tok);
        Sampling sampling = temperature == 0 ? Sampling.GREEDY : Sampling.temperature(temperature).withTopP(topP);
        Generator gen = new Generator(language, tok);
        List<Map<String, Object>> history = new ArrayList<>();
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        long seed = 1;
        while (true) {
            String question = prompt;
            if (question == null) {
                System.out.print("\n> ");
                try {
                    question = in.readLine();
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
                if (question == null || question.isBlank()) {
                    return;
                }
            }
            history.add(ChatTemplate.message("user", question));
            String text = tok.chatTemplate() != null ? tok.applyChatTemplate(history, true) : question;
            int promptTokens = gen.encode(text).length;
            Generator.Options options = new Generator.Options(max, sampling, seed++, stops, List.of());
            long t0 = System.nanoTime();
            int[] count = {0};
            String answer = gen.generate(text, options, (row, piece) -> {
                System.out.print(piece);
                System.out.flush();
                count[0]++;
            });
            double seconds = (System.nanoTime() - t0) / 1e9;
            int tokens = tok.encode(answer, false).length;
            System.out.printf(Locale.ROOT, "%n[%d prompt tokens, %d new tokens in %.1f s: %.1f tokens/s]%n",
                    promptTokens, tokens, seconds, tokens / seconds);
            if (model != null && expertCacheGb > 0) {
                System.out.println("[" + model.expertCacheStats() + "]");
            }
            if (model != null && cpuExperts) {
                System.out.println("[" + model.readAheadStats() + "]");
            }
            history.add(ChatTemplate.message("assistant", answer));
            if (prompt != null) {
                return;
            }
        }
    }

    /**
     * float16 on a GPU that has it, float32 elsewhere; bfloat16 for gpt-oss, whose
     * activations outgrow float16 (measured: only "!!!" on a GPU in float16, the same answer
     * in bfloat16 as in float32, with a third less GPU memory).
     */
    private static DType defaultType(Path path, Device device) {
        if (device.kind() != Device.Kind.GPU) {
            return DType.FLOAT32;
        }
        if (path.getFileName().toString().endsWith(".gguf") && device.supports(DType.BFLOAT16)) {
            try (io.github.zzuegg.brainiac.io.Gguf g = io.github.zzuegg.brainiac.io.Gguf.open(path)) {
                if (g.architecture().equals("gpt-oss")) {
                    return DType.BFLOAT16;
                }
            }
        }
        return device.supports(DType.FLOAT16) ? DType.FLOAT16 : DType.FLOAT32;
    }

    private static Device device(String name) {
        if (name.equals("best")) {
            return Device.best();
        }
        if (name.equals("cpu")) {
            return Device.cpu();
        }
        String want = name.toLowerCase(Locale.ROOT);
        return Device.available().stream().filter(d -> d.name().toLowerCase(Locale.ROOT).contains(want)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("no device matches '" + name + "': "
                        + Device.available()));
    }
}
