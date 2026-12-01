package io.github.zzuegg.brainiac.llm;

/**
 * A model that drafts its own next tokens for {@linkplain Generator#speculative(int[], int,
 * Generator.Options, Generator.Listener) speculative decoding} with a multi-token-prediction
 * block: from the model's last hidden state and the token it chose, the block guesses the
 * token after that, and from its own state the ones after. The model then checks the guesses
 * in one step and {@linkplain LanguageModel.State#truncate goes back} over those it rejects.
 *
 * <p>The draft pairs each state the model computed with the token that followed it: {@link
 * #draftStart} takes the tokens after the states the model has computed since the last call
 * (one per state), and must be called after every step of the model.
 */
public interface SelfDrafting {

    /**
     * Whether this model has a draft block to use.
     *
     * @return {@code true} if {@link #draftingState} and the draft methods work
     */
    boolean drafts();

    /**
     * A state of one sequence whose steps keep what the draft needs.
     *
     * @return the state
     */
    LanguageModel.State draftingState();

    /**
     * Reads the tokens that followed the states the model computed since the last call, one
     * per state, and guesses the token after the last.
     *
     * @param state a {@link #draftingState}
     * @param tokens the tokens after each new state
     * @return the draft's logits for the token after the last of {@code tokens}
     */
    float[] draftStart(LanguageModel.State state, int[] tokens);

    /**
     * Reads one guessed token and guesses the one after it.
     *
     * @param state the state
     * @param token the last guess
     * @return the draft's logits for the next token
     */
    float[] draftNext(LanguageModel.State state, int token);

    /**
     * {@link #draftStart}'s best guess only, for greedy decoding: a model can find it without
     * returning the logits.
     *
     * @param state a {@link #draftingState}
     * @param tokens the tokens after each new state
     * @return the index of the draft's best token after the last of {@code tokens}
     */
    default int draftStartBest(LanguageModel.State state, int[] tokens) {
        return best(draftStart(state, tokens));
    }

    /**
     * {@link #draftNext}'s best guess only, for greedy decoding.
     *
     * @param state the state
     * @param token the last guess
     * @return the index of the draft's best next token
     */
    default int draftNextBest(LanguageModel.State state, int token) {
        return best(draftNext(state, token));
    }

    private static int best(float[] logits) {
        int b = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[b]) {
                b = i;
            }
        }
        return b;
    }

    /**
     * Forgets the guesses read by {@link #draftNext} since the last {@link #draftStart}.
     *
     * @param state the state
     */
    void draftRewind(LanguageModel.State state);
}
