namespace Llm.Core.Tokenization;

/// <summary>Turns text into token ids and back. The model only depends on this interface.</summary>
public interface ITokenizer
{
    int VocabSize { get; }

    /// <summary>Encodes text. Throws <see cref="ArgumentException"/> for a character that is not in the vocabulary.</summary>
    int[] Encode(string text);

    /// <summary>Returns the index of the first character that cannot be encoded, or -1 if all can.</summary>
    int FindUnsupported(string text);

    string Decode(IReadOnlyList<int> tokens);

    /// <summary>The text of a single token, for display.</summary>
    string TokenText(int token);
}
