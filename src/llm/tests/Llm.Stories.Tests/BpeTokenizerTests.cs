using System.Text;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

public class BpeTokenizerTests
{
   private const string Training =
      "Once upon a time, there was a little girl named Lily. She loved to play with her dog, Spot.\n\n" +
      "One day, Spot ran away! \"Where is Spot?\" Lily said. She looked 3 times and found him at home.\n";

   private static readonly BpeTokenizer Tokenizer = BpeTrainer.Train(Enumerable.Repeat(Training, 20), 500);

   public static IEnumerable<object[]> Texts() =>
   [
      [""],
      ["Hello"],
      ["Once upon a time, there was a little girl named Lily."],
      ["CAPITALS and lower, MiXeD CaSe."],
      ["Punctuation: ... ?! -- (parens) [brackets] {braces} 'single' \"double\""],
      ["Blank lines\n\n\nand a tab\tand trailing spaces   \n"],
      ["Windows\r\nline endings\r\n"],
      ["Non-ASCII: café, naïve, Zürich, “curly quotes”, — dash, 日本語, Ελληνικά"],
      ["Emoji 😀🙂 and a flag 🇸🇷 and a family 👨‍👩‍👧"],
      ["Numbers 0 12 345 6789 and 3.14"],
      ["Text with the end token <|endoftext|> inside, and at the end<|endoftext|>"],
      ["<|endoftext|>"],
      [" "],
      ["\n"],
      [new string('a', 5000)],
      [string.Concat(Enumerable.Repeat("supercalifragilistic ", 300))],
   ];

   [Theory]
   [MemberData(nameof(Texts))]
   public void EncodePiecesConcatenatesToEncodeAndFollowsThePieceSplitter(string text)
   {
      var pieces = Tokenizer.EncodePieces(text);
      Assert.Equal(Tokenizer.Encode(text), pieces.SelectMany(p => p));
      Assert.Equal(PieceSplitter.Split(text).Count, pieces.Count);
      Assert.All(pieces, p => Assert.NotEmpty(p));
   }

   [Theory]
   [MemberData(nameof(Texts))]
   public void EncodeThenDecodeReturnsTheOriginal(string text)
   {
      var ids = Tokenizer.Encode(text);
      Assert.Equal(text, Tokenizer.Decode(ids));
      Assert.All(ids, id => Assert.InRange(id, 0, Tokenizer.VocabSize - 1));
   }

   [Fact]
   public void EmptyStringIsNoTokens()
   {
      Assert.Empty(Tokenizer.Encode(""));
      Assert.Equal("", Tokenizer.Decode([]));
   }

   [Fact]
   public void EndMarkerIsOneTokenWithTheEndId()
   {
      Assert.Equal([Tokenizer.EndId], Tokenizer.Encode("<|endoftext|>"));
      Assert.Equal(256, Tokenizer.EndId);
      Assert.Equal("<|endoftext|>", Tokenizer.Decode([256]));

      var ids = Tokenizer.Encode("a<|endoftext|>b");
      Assert.Equal(3, ids.Length);
      Assert.Equal(256, ids[1]);
   }

   [Fact]
   public void EncodingATextEqualsEncodingItsPiecesSeparately()
   {
      const string text = "Lily said, \"Where is Spot?\"\n\nShe looked 3 times.";
      var whole = Tokenizer.Encode(text);
      var parts = PieceSplitter.Split(text).SelectMany(Tokenizer.Encode).ToArray();
      Assert.Equal(whole, parts);
   }

   [Fact]
   public void TrainedWordsAreFewerTokensThanBytes()
   {
      var ids = Tokenizer.Encode("Once upon a time, there was a little girl named Lily.");
      Assert.True(ids.Length < 52 / 2, $"{ids.Length} tokens for 52 characters.");
   }

   [Fact]
   public void ByteIdsAreTheBytes()
   {
      // No merges: every byte is its own token.
      var plain = new BpeTokenizer([]);
      Assert.Equal(257, plain.VocabSize);
      Assert.Equal("Aé"u8.ToArray().Select(b => (int)b), plain.Encode("Aé"));
   }

   [Fact]
   public void IncrementalDecoderHoldsBackAnIncompleteCharacter()
   {
      var plain = new BpeTokenizer([]);
      var euro = Encoding.UTF8.GetBytes("€"); // three bytes: E2 82 AC
      var decoder = plain.CreateDecoder();

      Assert.Equal("", decoder.Append(euro[0]));
      Assert.Equal("", decoder.Append(euro[1]));
      Assert.Equal("€", decoder.Append(euro[2]));
      Assert.Equal("", decoder.Finish());
   }

   [Fact]
   public void IncrementalDecoderGivesTheSameTextAsDecode()
   {
      const string text = "Emoji 😀 and café, “quoted” — 日本語.\n";
      var ids = Tokenizer.Encode(text);
      var decoder = Tokenizer.CreateDecoder();
      var streamed = string.Concat(ids.Select(decoder.Append)) + decoder.Finish();
      Assert.Equal(text, streamed);
   }

   [Fact]
   public void IncompleteTrailingBytesBecomeTheReplacementCharacter()
   {
      var plain = new BpeTokenizer([]);
      var text = plain.Decode([0xE2, 0x82]);
      Assert.Equal("�", text);

      var decoder = plain.CreateDecoder();
      Assert.Equal("", decoder.Append(0xE2));
      Assert.Equal("�", decoder.Finish());
   }

   [Fact]
   public void InvalidBytesDoNotThrow()
   {
      var plain = new BpeTokenizer([]);
      Assert.Equal("a�b", plain.Decode(['a', 0xFF, 'b']));
   }

   [Fact]
   public void AnIdOutsideTheVocabularyIsRejected()
   {
      Assert.Throws<ArgumentOutOfRangeException>(() => Tokenizer.Decode([Tokenizer.VocabSize]));
      Assert.Throws<ArgumentOutOfRangeException>(() => Tokenizer.Decode([-1]));
   }

   [Fact]
   public void TokenTextShowsEscapesForUnprintableBytes()
   {
      var plain = new BpeTokenizer([]);
      Assert.Equal("a", plain.TokenText('a'));
      Assert.Equal("\\n", plain.TokenText('\n'));
      Assert.Equal("\\xE2", plain.TokenText(0xE2));
      Assert.Equal("<|endoftext|>", plain.TokenText(256));
   }

   [Fact]
   public void InvalidMergeListsAreRefused()
   {
      Assert.Throws<ArgumentException>(() => new BpeTokenizer([(257, 1)]));       // uses its own id
      Assert.Throws<ArgumentException>(() => new BpeTokenizer([(256, 1)]));       // merges the end token
      Assert.Throws<ArgumentException>(() => new BpeTokenizer([(1, 2), (1, 2)])); // repeated pair
   }

   [Fact]
   public void EncodingIsSafeFromSeveralThreads()
   {
      var texts = Enumerable.Range(0, 64).Select(i => $"Lily and Spot played {i} times. \"Yes!\" said Lily.").ToArray();
      var expected = texts.Select(t => Tokenizer.Encode(t)).ToArray();

      var actual = new int[texts.Length][];
      Parallel.For(0, texts.Length * 8, i => actual[i % texts.Length] = Tokenizer.Encode(texts[i % texts.Length]));

      for (var i = 0; i < texts.Length; i++)
         Assert.Equal(expected[i], actual[i]);
   }
}
