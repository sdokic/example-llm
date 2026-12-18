using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

public class PieceSplitterTests
{
   [Theory]
   [InlineData("Hello world", new[] { "Hello", " world" })]
   [InlineData("Once upon a time.", new[] { "Once", " upon", " a", " time", "." })]
   [InlineData("Tom has 25 apples", new[] { "Tom", " has", " 25", " apples" })]
   [InlineData("x1y22", new[] { "x", "1", "y", "22" })]
   [InlineData("Wow!!! Nice?", new[] { "Wow", "!!!", " Nice", "?" })]
   [InlineData("said, \"Hi\"", new[] { "said", ",", " \"", "Hi", "\"" })]
   [InlineData("end.\n\nNext", new[] { "end", ".", "\n\n", "Next" })]
   [InlineData("a  b", new[] { "a", " ", " b" })]
   [InlineData("a \n b", new[] { "a", " \n", " b" })]
   [InlineData("trailing  ", new[] { "trailing", "  " })]
   [InlineData("  lead", new[] { " ", " lead" })]
   [InlineData("café naïve", new[] { "café", " naïve" })]
   [InlineData("hi 😀😀 ok", new[] { "hi", " 😀😀", " ok" })]
   [InlineData("one<|endoftext|>two", new[] { "one", "<|endoftext|>", "two" })]
   [InlineData("one <|endoftext|>\ntwo", new[] { "one", " ", "<|endoftext|>", "\n", "two" })]
   [InlineData("", new string[0])]
   [InlineData(" ", new[] { " " })]
   public void SplitsKnownStrings(string text, string[] expected)
   {
      Assert.Equal(expected, PieceSplitter.Split(text));
   }

   [Theory]
   [InlineData("")]
   [InlineData("Hello, world! 123\n\n\tTabs and   spaces  \r\nline")]
   [InlineData("Ünïcödé — “quotes” and 日本語 and 😀 mixed 1a2b")]
   [InlineData("<|endoftext|><|endoftext|> x <|endoftext")]
   [InlineData("é combining mark")]
   public void JoiningThePiecesGivesTheInput(string text)
   {
      var pieces = PieceSplitter.Split(text);
      Assert.Equal(text, string.Concat(pieces));
      Assert.DoesNotContain(pieces, string.IsNullOrEmpty);
   }

   [Fact]
   public void ASurrogatePairIsNeverSplit()
   {
      var text = "a😀b🙂🙂 😀";
      foreach (var piece in PieceSplitter.Split(text))
      {
         Assert.False(char.IsLowSurrogate(piece[0]), $"Piece '{piece}' starts inside a surrogate pair.");
         Assert.False(char.IsHighSurrogate(piece[^1]), $"Piece '{piece}' ends inside a surrogate pair.");
      }
   }

   [Fact]
   public void RangesCoverTheTextWithoutGaps()
   {
      const string text = "A  strange\n\n text, 42 times!";
      var position = 0;
      foreach (var (start, length) in PieceSplitter.SplitRanges(text))
      {
         Assert.Equal(position, start);
         position += length;
      }

      Assert.Equal(text.Length, position);
   }
}
