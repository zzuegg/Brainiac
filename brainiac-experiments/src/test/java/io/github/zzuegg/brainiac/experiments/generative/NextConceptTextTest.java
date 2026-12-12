package io.github.zzuegg.brainiac.experiments.generative;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class NextConceptTextTest {

    @Test
    void nextConceptModelWritesGrammaticalSentencesInFourCalls() {
        NextConceptText.Report report = NextConceptText.run(400, 400, 1);
        StringBuilder line = new StringBuilder(String.format(
                "Grammar sentences, NCM tokenizer accuracy %.3f (coarse %.3f); calls/valid/novel/distinct:",
                report.tokenizerAccuracy(), report.coarseAccuracy()));
        report.outcomes().forEach((k, v) -> line.append(String.format(" %s %d/%.2f/%.2f/%d;", k, v.calls(), v.valid(),
                v.novel(), v.distinct())));
        System.out.println(line);
        NextConceptText.Outcome ncm = report.outcomes().get("NCM (levels 2/4/16)");
        assertTrue(report.tokenizerAccuracy() > 0.9, line.toString());
        assertTrue(ncm.calls() == 4, line.toString());
        assertTrue(ncm.valid() > 0.3, line.toString());
        assertTrue(ncm.distinct() > 8, line.toString());
    }
}
