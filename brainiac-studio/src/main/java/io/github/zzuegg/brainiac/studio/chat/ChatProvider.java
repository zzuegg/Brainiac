package io.github.zzuegg.brainiac.studio.chat;

import java.io.IOException;
import java.util.List;

/** A source of chat models: this PC, or a remote provider reached with the user's key. */
public interface ChatProvider {

    /**
     * Returns the provider's id, used in model keys.
     *
     * @return the id, such as {@code anthropic}
     */
    String id();

    /**
     * Returns the name to show.
     *
     * @return the name
     */
    String name();

    /**
     * Returns whether the provider can be used now, for example because it has a key.
     *
     * @return true if ready
     */
    boolean ready();

    /**
     * Returns whether models run on this machine, so nothing leaves it.
     *
     * @return true for local providers
     */
    default boolean local() {
        return false;
    }

    /**
     * Lists the models. Remote providers ask their own model-list endpoint.
     *
     * @return the models
     * @throws IOException if the list cannot be read
     * @throws InterruptedException if interrupted while waiting
     */
    List<ModelInfo> models() throws IOException, InterruptedException;

    /**
     * Picks the model {@code auto} should use for chat, from this provider's list.
     *
     * @param models this provider's models
     * @return the model, or null if none can chat
     */
    default ModelInfo preferred(List<ModelInfo> models) {
        return models.stream().filter(ModelInfo::chats).findFirst().orElse(null);
    }

    /**
     * Picks the model {@code auto} should use for a medium, from this provider's list.
     *
     * @param medium {@code text}, {@code image} or {@code speech}
     * @param models this provider's models
     * @return the model, or null if none fits
     */
    default ModelInfo preferredFor(String medium, List<ModelInfo> models) {
        if (medium.equals("text")) {
            return preferred(models);
        }
        if (medium.equals("vision")) {
            // the provider's usual chat model when it sees, not whichever seeing model is listed first
            ModelInfo usual = preferred(models);
            if (usual != null && usual.media().contains("vision")) {
                return usual;
            }
        }
        return models.stream().filter(m -> m.media().contains(medium)).findFirst().orElse(null);
    }

    /**
     * Writes an answer, passing it to the listener as it arrives.
     *
     * @param request the conversation
     * @param listener receives the answer
     * @return how the answer ended
     * @throws IOException if the provider fails or the listener stops the answer
     * @throws InterruptedException if interrupted while waiting
     */
    ChatResult chat(ChatRequest request, ChatListener listener) throws IOException, InterruptedException;

    /**
     * Whether the provider takes tools in its own API. Such providers are sent
     * {@link ChatRequest#tools()} and write the calls they make back as Hermes
     * {@code <tool_call>} text; the others are told about tools in the instructions.
     *
     * @param model the provider's own model id
     * @return true if tools go in the request
     */
    default boolean nativeTools(String model) {
        return false;
    }

    /**
     * Returns whether this provider's models can be held to a grammar: those run on a machine of
     * the user's can, a provider's own API cannot.
     *
     * @return whether they can
     */
    default boolean takesGrammar() {
        return false;
    }

    /**
     * Returns whether this provider runs image and speech models on a machine of the user's:
     * this PC or a worker host. Such models are drawn with step by step, speak and write down
     * recordings through {@link #draw}, {@link #speak} and {@link #transcribe}.
     *
     * @return whether it does
     */
    default boolean runsMedia() {
        return false;
    }

    /**
     * Returns whether {@link #video} works here: listed video models of other providers (such
     * as a cloud's) are shown but cannot make clips through the studio yet.
     *
     * @return true if this provider makes clips
     */
    default boolean makesVideo() {
        return false;
    }

    /**
     * Describes a video model's usual settings and sizes, for the page.
     *
     * @param model the model's id within this provider
     * @return {@code {kind, input, label, steps, guidance, fps, sizes}}, or null if it is not known
     */
    default java.util.Map<String, Object> videoOptions(String model) {
        return null;
    }

    /**
     * Makes a video clip with one of this provider's video models, step by step. This PC does
     * ({@link LocalProvider}); a worker host can too.
     *
     * @param model the model's id within this provider
     * @param prompt what the clip shows
     * @param settings the clip's shape, length and sampling
     * @param listener hears each step and can stop the clip
     * @return the clip
     * @throws IOException if the model cannot be loaded or the provider fails
     * @throws InterruptedException if interrupted while waiting
     * @throws java.util.concurrent.CancellationException if the listener stopped it
     */
    default LocalVideos.Clip video(String model, String prompt, LocalVideos.Settings settings,
            LocalVideos.Listener listener) throws IOException, InterruptedException {
        throw new IOException(name() + " does not make videos");
    }

    /**
     * Draws pictures with one of this provider's image models.
     *
     * @param model the model's id
     * @param prompt what to draw
     * @param settings size, steps, guidance, seed and sampler
     * @param listener hears each step and can stop the drawing
     * @return the pictures with their seeds
     * @throws IOException if it has no such model or the drawing fails
     * @throws InterruptedException if interrupted while waiting
     */
    default List<LocalImages.Picture> draw(String model, String prompt, LocalImages.Settings settings,
            LocalImages.Listener listener) throws IOException, InterruptedException {
        throw new IOException(name() + " does not draw pictures");
    }

    /**
     * Speaks a text with one of this provider's speech models.
     *
     * @param model the model's id
     * @param text what to say
     * @param voice the voice, or an empty string for the model's own
     * @param speed 1 for the usual speed
     * @param stop asked now and then whether to give up
     * @return the audio, a WAV
     * @throws IOException if it has no such model or the speaking fails
     * @throws InterruptedException if interrupted while waiting
     */
    default Media speak(String model, String text, String voice, double speed, java.util.function.BooleanSupplier stop)
            throws IOException, InterruptedException {
        throw new IOException(name() + " does not speak");
    }

    /**
     * Speaks a text with one of this provider's speech models, as described in words where the
     * model follows instructions (by default the words are dropped).
     *
     * @param model the model's id
     * @param text what to say
     * @param voice the voice, or an empty string for the model's own
     * @param speed 1 for the usual speed
     * @param instructions how to say it, or an empty string
     * @param stop asked now and then whether to give up
     * @return the audio, a WAV
     * @throws IOException if it has no such model or the speaking fails
     * @throws InterruptedException if interrupted while waiting
     */
    default Media speak(String model, String text, String voice, double speed, String instructions,
            java.util.function.BooleanSupplier stop) throws IOException, InterruptedException {
        return speak(model, text, voice, speed, stop);
    }

    /**
     * Writes down a recording with one of this provider's transcribing models.
     *
     * @param model the model's id
     * @param wav the recording, a WAV file
     * @param listening the language and what else to do
     * @param onSegment hears each part as it is written down
     * @param stop asked now and then whether to give up
     * @return what was said
     * @throws IOException if it has no such model or the transcribing fails
     * @throws InterruptedException if interrupted while waiting
     */
    default io.github.zzuegg.brainiac.audio.Transcription transcribe(String model, byte[] wav,
            LocalSpeech.Listening listening,
            java.util.function.Consumer<io.github.zzuegg.brainiac.audio.Transcription.Segment> onSegment,
            java.util.function.BooleanSupplier stop) throws IOException, InterruptedException {
        throw new IOException(name() + " does not transcribe");
    }

    /**
     * Returns the voices and other choices of one of this provider's speech models, as the page
     * takes them.
     *
     * @param model the model's id
     * @return them, or null when the model has none to tell
     */
    default java.util.Map<String, Object> voiceOptions(String model) {
        return null;
    }
}
