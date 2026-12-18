using Llm.Core.Sampling;
using Llm.Core.Tokenization;

namespace Llm.Trainer.Corpus;

/// <summary>
/// The toy grammar the model is trained on. It is finite, so every sentence can be listed, and every sentence fits in
/// <see cref="MaxSentenceLength"/> characters so that a training window of 17 characters covers a whole sentence.
/// </summary>
public static class ToyGrammar
{
    public const int MaxSentenceLength = 17;

    public static readonly IReadOnlyList<string> Nouns = ["cat", "dog", "fox", "hen", "owl", "pig"];

    public static readonly IReadOnlyList<string> Verbs = ["ran", "sat", "hid", "ate", "dug"];

    public static readonly IReadOnlyList<string> Places = ["here", "home", "away"];

    public static readonly IReadOnlyList<string> Determiners = ["the", "a"];

    /// <summary>Every word the grammar can produce, without the period.</summary>
    public static IReadOnlyList<string> Words { get; } = [.. Determiners.Concat(Nouns).Concat(Verbs).Concat(Places)];

    /// <summary>
    /// All distinct sentences in a fixed order: determiner, noun, verb, then an optional place, ending with a period.
    /// Examples: <c>the cat ran.</c> and <c>a fox hid away.</c>.
    /// </summary>
    public static IReadOnlyList<string> EnumerateSentences()
    {
        var sentences = new List<string>();
        foreach (var determiner in Determiners)
        {
            foreach (var noun in Nouns)
            {
                foreach (var verb in Verbs)
                {
                    sentences.Add($"{determiner} {noun} {verb}.");
                    foreach (var place in Places)
                    {
                        sentences.Add($"{determiner} {noun} {verb} {place}.");
                    }
                }
            }
        }

        var tokenizer = new CharTokenizer();
        foreach (var sentence in sentences)
        {
            if (sentence.Length > MaxSentenceLength || tokenizer.FindUnsupported(sentence) >= 0)
            {
                throw new InvalidOperationException($"The grammar produced a sentence that does not fit the model: '{sentence}'.");
            }
        }

        return sentences;
    }

    private static readonly Lazy<HashSet<string>> AllSentences = new(() => [.. EnumerateSentences()]);

    /// <summary>True when the text is exactly one sentence of the grammar, including the final period.</summary>
    public static bool IsSentence(string text) => AllSentences.Value.Contains(text);

    /// <summary>
    /// Splits generated text at periods and counts the complete sentences that belong to the grammar. Text before the first
    /// period is trimmed of leading spaces. The unfinished tail after the last period is not counted.
    /// </summary>
    public static (int Valid, int Total) CountSentences(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        int valid = 0, total = 0, start = 0;
        for (var i = 0; i < text.Length; i++)
        {
            if (text[i] != '.')
            {
                continue;
            }

            total++;
            if (IsSentence(text[start..(i + 1)].Trim()))
            {
                valid++;
            }

            start = i + 1;
        }

        return (valid, total);
    }

    /// <summary>Every distinct sentence, in an order shuffled by the seed (Fisher-Yates with the deterministic generator).</summary>
    public static IReadOnlyList<string> Generate(long seed)
    {
        var sentences = EnumerateSentences().ToArray();
        var rng = new DeterministicRandom(seed);
        for (var i = sentences.Length - 1; i > 0; i--)
        {
            var j = (int)(rng.NextUInt64() % (ulong)(i + 1));
            (sentences[i], sentences[j]) = (sentences[j], sentences[i]);
        }

        return sentences;
    }
}
