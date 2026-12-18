namespace Llm.Core.Tokenization;

/// <summary>
/// Character-level tokenizer with 28 tokens: a-z (ids 0-25), space (26), period (27).
/// Input is lowercased. Any other character is unsupported.
/// </summary>
public sealed class CharTokenizer : ITokenizer
{
    public const string Vocabulary = "abcdefghijklmnopqrstuvwxyz .";

    public int VocabSize => Vocabulary.Length;

    public int FindUnsupported(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        for (var i = 0; i < text.Length; i++)
        {
            if (Vocabulary.IndexOf(char.ToLowerInvariant(text[i])) < 0)
            {
                return i;
            }
        }

        return -1;
    }

    public int[] Encode(string text)
    {
        var bad = FindUnsupported(text);
        if (bad >= 0)
        {
            throw new ArgumentException($"Character '{text[bad]}' at index {bad} is not in the vocabulary (a-z, space, period).", nameof(text));
        }

        var ids = new int[text.Length];
        for (var i = 0; i < text.Length; i++)
        {
            ids[i] = Vocabulary.IndexOf(char.ToLowerInvariant(text[i]));
        }

        return ids;
    }

    public string Decode(IReadOnlyList<int> tokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        var chars = new char[tokens.Count];
        for (var i = 0; i < chars.Length; i++)
        {
            chars[i] = Vocabulary[CheckToken(tokens[i])];
        }

        return new string(chars);
    }

    public string TokenText(int token) => Vocabulary[CheckToken(token)].ToString();

    private static int CheckToken(int token) =>
        token >= 0 && token < Vocabulary.Length
            ? token
            : throw new ArgumentOutOfRangeException(nameof(token), token, "Token id is outside the vocabulary.");
}
