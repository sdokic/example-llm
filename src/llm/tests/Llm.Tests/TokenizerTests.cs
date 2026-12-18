using Llm.Core.Tokenization;

namespace Llm.Tests;

public class TokenizerTests
{
    private readonly CharTokenizer _tok = new();

    [Fact]
    public void VocabularyHas28Tokens() => Assert.Equal(28, _tok.VocabSize);

    [Fact]
    public void SpecialTokensHaveFixedIds()
    {
        Assert.Equal([0, 25, 26, 27], _tok.Encode("az ."));
    }

    [Fact]
    public void EncodeDecodeRoundTrips()
    {
        const string text = "the cat sat. a dog ran.";
        Assert.Equal(text, _tok.Decode(_tok.Encode(text)));
    }

    [Fact]
    public void UppercaseIsLowercased() => Assert.Equal(_tok.Encode("abc"), _tok.Encode("AbC"));

    [Fact]
    public void UnsupportedCharacterThrowsAndNamesIt()
    {
        var e = Assert.Throws<ArgumentException>(() => _tok.Encode("ab1"));
        Assert.Contains("'1'", e.Message);
        Assert.Contains("index 2", e.Message);
    }

    [Fact]
    public void FindUnsupportedReportsIndexOrMinusOne()
    {
        Assert.Equal(-1, _tok.FindUnsupported("ok text."));
        Assert.Equal(3, _tok.FindUnsupported("abc,d"));
    }

    [Fact]
    public void DecodeRejectsTokenOutsideVocabulary() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => _tok.Decode([28]));
}
