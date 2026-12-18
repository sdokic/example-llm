using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;
using Llm.Trainer.Corpus;

namespace Llm.Tests.Training;

public class CorpusTests
{
    private static readonly CharTokenizer Tokenizer = new();

    [Fact]
    public void Every_sentence_is_distinct_fits_the_vocabulary_and_is_at_most_17_characters()
    {
        var sentences = ToyGrammar.EnumerateSentences();

        Assert.Equal(sentences.Count, sentences.Distinct().Count());
        Assert.Equal(240, sentences.Count); // 2 determiners x 6 nouns x 5 verbs x (no place + 3 places)
        foreach (var sentence in sentences)
        {
            Assert.True(sentence.Length <= ToyGrammar.MaxSentenceLength, sentence);
            Assert.Equal(-1, Tokenizer.FindUnsupported(sentence));
            Assert.EndsWith(".", sentence);
            Assert.All(sentence.TrimEnd('.').Split(' '), word => Assert.Contains(word, ToyGrammar.Words));
        }
    }

    [Fact]
    public void The_same_seed_gives_the_same_corpus_and_another_seed_a_different_order()
    {
        var first = ToyGrammar.Generate(42);
        var again = ToyGrammar.Generate(42);
        var other = ToyGrammar.Generate(43);

        Assert.Equal(first, again);
        Assert.NotEqual(first, other);
        Assert.Equal(first.Order(), other.Order()); // same sentences, different order
    }

    [Fact]
    public void A_character_outside_the_vocabulary_is_rejected_naming_the_line_and_character()
    {
        var e = Assert.Throws<InvalidDataException>(() => CorpusData.FromSentences(["the cat ran.", "the Cat sat.", "a dog hid."], Tokenizer));

        Assert.Contains("line 2", e.Message);
        Assert.Contains("'C'", e.Message);
    }

    [Fact]
    public void Blank_lines_are_skipped_and_sentences_are_joined_by_one_space()
    {
        var corpus = CorpusData.FromSentences(["the cat ran.", "", "  a dog sat.  "], Tokenizer);

        Assert.Equal(["the cat ran.", "a dog sat."], corpus.Sentences);
        Assert.Equal("the cat ran. a dog sat.", Tokenizer.Decode(corpus.Tokens));
        Assert.Equal([0, 13], corpus.SentenceStarts);
    }

    [Fact]
    public void A_missing_corpus_file_says_how_to_create_it()
    {
        var e = Assert.Throws<FileNotFoundException>(() => CorpusData.Load(Path.Combine(Path.GetTempPath(), "no-such-corpus.txt"), Tokenizer));

        Assert.Contains("make-corpus", e.Message);
    }

    [Fact]
    public void The_split_is_by_sentence_with_no_overlap_and_about_ten_percent_validation()
    {
        var corpus = CorpusData.FromSentences(ToyGrammar.Generate(42), Tokenizer);

        var (training, validation) = corpus.Split(0.1, Tokenizer);

        Assert.Equal(24, validation.Sentences.Count);
        Assert.Equal(216, training.Sentences.Count);
        Assert.Empty(training.Sentences.Intersect(validation.Sentences));
        Assert.Equal(corpus.Sentences, training.Sentences.Concat(validation.Sentences));
    }

    [Fact]
    public void Split_needs_at_least_two_sentences_and_a_sensible_fraction()
    {
        var one = CorpusData.FromSentences(["the cat ran."], Tokenizer);
        var many = CorpusData.FromSentences(ToyGrammar.Generate(1), Tokenizer);

        Assert.Throws<InvalidDataException>(() => one.Split(0.1, Tokenizer));
        Assert.Throws<ArgumentOutOfRangeException>(() => many.Split(0, Tokenizer));
        Assert.Throws<ArgumentOutOfRangeException>(() => many.Split(1, Tokenizer));
    }

    [Fact]
    public void Windows_have_the_requested_length_and_start_at_a_sentence_start()
    {
        var corpus = CorpusData.FromSentences(ToyGrammar.Generate(42), Tokenizer);

        var windows = corpus.Windows(17);

        Assert.NotEmpty(windows);
        var starts = corpus.SentenceStarts.Select(s => corpus.Tokens[s]).ToHashSet();
        foreach (var window in windows)
        {
            Assert.Equal(17, window.Length);
            Assert.Contains(window[0], starts); // a sentence always starts with "t" or "a"
        }

        var text = Tokenizer.Decode(windows[0]);
        Assert.Contains(corpus.Sentences[0], text); // a window that starts at sentence 0 holds that whole sentence
    }

    [Fact]
    public void Sampled_windows_are_seeded_and_come_from_the_corpus()
    {
        var corpus = CorpusData.FromSentences(ToyGrammar.Generate(42), Tokenizer);
        var all = corpus.Windows(17).Select(w => string.Join(',', w)).ToHashSet();

        var a = new DeterministicRandom(9);
        var b = new DeterministicRandom(9);
        for (var i = 0; i < 20; i++)
        {
            var window = corpus.SampleWindow(a, 17);
            Assert.Equal(window, corpus.SampleWindow(b, 17));
            Assert.Contains(string.Join(',', window), all);
        }
    }

    [Fact]
    public void A_corpus_too_small_for_one_window_is_rejected()
    {
        var corpus = CorpusData.FromSentences(["a cat ran."], Tokenizer);

        var e = Assert.Throws<InvalidDataException>(() => corpus.Windows(17));

        Assert.Contains("too small", e.Message);
    }

    [Fact]
    public void The_grammar_word_count_matches_the_lists()
    {
        Assert.Equal(
            ToyGrammar.Determiners.Count + ToyGrammar.Nouns.Count + ToyGrammar.Verbs.Count + ToyGrammar.Places.Count,
            ToyGrammar.Words.Count);
        Assert.Equal(ModelConfig.Default.VocabSize, Tokenizer.VocabSize);
    }
}
