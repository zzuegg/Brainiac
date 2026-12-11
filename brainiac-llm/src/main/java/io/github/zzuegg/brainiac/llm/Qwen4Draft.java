package io.github.zzuegg.brainiac.llm;

import io.github.zzuegg.brainiac.io.Gguf;
import io.github.zzuegg.brainiac.tensor.DType;
import io.github.zzuegg.brainiac.tensor.Device;
import io.github.zzuegg.brainiac.tensor.Shape;
import io.github.zzuegg.brainiac.tensor.Tensor;

import java.nio.file.Path;

/**
 * Qwen4's multi-token-prediction block (llama.cpp's graph_mtp for qwen4exp), which ships in a file
 * of its own: one full-attention block with its own cache and experts. For each position it reads
 * the normalized embedding of a token beside the normalized streams before it, one product per
 * stream, and its streams after the block are both the next draft step's input and, through a
 * mixer of its own and the model's output layer, the guess of the token after.
 */
record Qwen4Draft(Gguf gguf, Qwen4.Block block, Qwen4.Proj eh, float[] enorm, float[] hnorm, Qwen4.Mixer head)
        implements AutoCloseable {

    /** Reads the draft block of {@code path} for a model of the sizes {@code c}. */
    static Qwen4Draft load(Path path, Qwen4.Config c, Device device) {
        Gguf g = Gguf.open(path, true);
        try {
            String p = "blk." + c.layers() + ".";
            if (!Qwen4.reads(g) || !g.contains(p + "nextn.eh_proj.weight")) {
                throw new IllegalArgumentException(path + " holds no draft block for a model of " + c.layers()
                        + " blocks");
            }
            Qwen4.Proj eh = Qwen4.Proj.of(g, p + "nextn.eh_proj.weight", device);
            float[] enorm = floats(g, p + "nextn.enorm.weight");
            float[] hnorm = floats(g, p + "nextn.hnorm.weight");
            if (enorm.length != c.embd() || hnorm.length != c.wide() || eh.in() != 2 * c.embd()
                    || eh.out() != c.embd() || g.shape(p + "ffn_down_exps.weight").dim(0) != c.experts()) {
                throw new IllegalArgumentException(path + " is the draft block of a model of other sizes");
            }
            boolean onDevice = !device.equals(Device.cpu())
                    && Tensor.zeros(Shape.of(1, 1), device).hasMatmulPackedIndexed();
            Qwen4.Block block = new Qwen4.Block(Qwen4.Mixer.load(g, p + "hc_attn_", c, device, true),
                    Qwen4.Mixer.load(g, p + "hc_ffn_", c, device, true), Qwen4.Attention.load(g, p, device), null,
                    Qwen4.Experts.load(g, c, p, device, onDevice));
            if (!device.equals(Device.cpu()) && block.ffn().stackedGateUp() == null) {
                throw new UnsupportedOperationException("the draft block's experts cannot run on " + device);
            }
            return new Qwen4Draft(g, block, eh, enorm, hnorm,
                    Qwen4.Mixer.load(g, p + "nextn.hc_head_", c, device, false));
        } catch (RuntimeException e) {
            g.close();
            throw e;
        }
    }

    private static float[] floats(Gguf g, String name) {
        return g.tensor(name, Device.cpu(), DType.FLOAT32).toArray();
    }

    @Override
    public void close() {
        gguf.close();
    }
}
