using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;

namespace Llm.Stories.Tests;

public class TokenFilesTests : IDisposable
{
   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-tokens-" + Guid.NewGuid().ToString("N"));

   private static readonly string[] Stories =
   [
      "Once upon a time, there was a little dog.\n",
      "The dog ran home. \"Yes!\" said Lily.\n",
      "A third story with emoji 😀 and café.\n",
   ];

   private static readonly BpeTokenizer Tokenizer = BpeTrainer.Train(Enumerable.Repeat(string.Concat(Stories), 20), 400);

   public TokenFilesTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   private string PathOf(string name) => Path.Combine(_dir, name);

   [Fact]
   public void WriteThenReadGivesTheSameIdsWithAnEndTokenAfterEveryStory()
   {
      var path = PathOf("a.tokens.bin");
      var info = TokenFiles.Write(path, Tokenizer, Stories);

      var expected = Stories.SelectMany(s => Tokenizer.Encode(s).Append(Tokenizer.EndId)).Select(i => (ushort)i).ToArray();
      var reader = TokenFileReader.Open(path, Tokenizer);

      Assert.Equal(expected, reader.Window(0, (int)reader.Length).ToArray());
      Assert.Equal(expected.Length, info.Tokens);
      Assert.Equal(3, info.Stories);
      Assert.Equal(3, reader.StoryCount);
      Assert.Equal(3, expected.Count(i => i == Tokenizer.EndId));
      Assert.Equal((ushort)Tokenizer.EndId, expected[^1]);
   }

   [Fact]
   public void TheFileIsLittleEndianSixteenBitIds()
   {
      var path = PathOf("b.tokens.bin");
      TokenFiles.Write(path, Tokenizer, ["Once upon a time."]);

      var bytes = File.ReadAllBytes(path);
      var ids = Tokenizer.Encode("Once upon a time.").Append(Tokenizer.EndId).ToArray();
      Assert.Equal(ids.Length * 2, bytes.Length);
      for (var i = 0; i < ids.Length; i++)
         Assert.Equal(ids[i], bytes[i * 2] | (bytes[i * 2 + 1] << 8));
   }

   [Fact]
   public void SideFileRecordsIdentityVocabularyAndStoryCount()
   {
      var path = PathOf("c.tokens.bin");
      TokenFiles.Write(path, Tokenizer, Stories);

      Assert.Equal(PathOf("c.tokens.json"), TokenFiles.SidePath(path));
      var info = TokenFiles.ReadInfo(path);
      Assert.Equal(Tokenizer.Identity, info.TokenizerIdentity);
      Assert.Equal(Tokenizer.VocabSize, info.VocabSize);
      Assert.Equal(3, info.Stories);
   }

   [Fact]
   public void ATokenFileMadeWithAnotherTokenizerIsRefused()
   {
      var path = PathOf("d.tokens.bin");
      TokenFiles.Write(path, Tokenizer, Stories);
      var other = BpeTrainer.Train(["a completely different text with other words. other words."], 300);

      var error = Assert.Throws<InvalidDataException>(() => TokenFileReader.Open(path, other));
      Assert.Contains(Tokenizer.Identity, error.Message);
      Assert.Contains(other.Identity, error.Message);
   }

   [Fact]
   public void WindowsAreSpansOverTheLoadedIdsAndAreBoundsChecked()
   {
      var path = PathOf("e.tokens.bin");
      TokenFiles.Write(path, Tokenizer, Stories);
      var reader = TokenFileReader.Open(path, Tokenizer);

      var all = reader.Window(0, (int)reader.Length).ToArray();
      Assert.Equal(all[3..11], reader.Window(3, 8).ToArray());
      Assert.Equal(0, reader.Window(reader.Length, 0).Length);

      Assert.Throws<ArgumentOutOfRangeException>(() => reader.Window(-1, 4));
      Assert.Throws<ArgumentOutOfRangeException>(() => reader.Window(reader.Length - 2, 4));
      Assert.Throws<ArgumentOutOfRangeException>(() => reader.Window(0, -1));
   }

   [Fact]
   public void AVocabularyAbove65535IsRejected()
   {
      var big = new FakeTokenizer(65_536);
      var error = Assert.Throws<ArgumentException>(() => TokenFiles.Write(PathOf("f.tokens.bin"), big, Stories));
      Assert.Contains("16 bits", error.Message);
      Assert.False(File.Exists(PathOf("f.tokens.bin")));
   }

   [Fact]
   public void ADamagedTokenFileIsRefused()
   {
      var path = PathOf("g.tokens.bin");
      TokenFiles.Write(path, Tokenizer, Stories);

      File.WriteAllBytes(path, [.. File.ReadAllBytes(path), 0x01]);
      Assert.Throws<InvalidDataException>(() => TokenFileReader.Open(path, Tokenizer));

      TokenFiles.Write(path, Tokenizer, Stories);
      var truncated = File.ReadAllBytes(path)[..^4];
      File.WriteAllBytes(path, truncated);
      Assert.Throws<InvalidDataException>(() => TokenFileReader.Open(path, Tokenizer));

      TokenFiles.Write(path, Tokenizer, Stories);
      var bytes = File.ReadAllBytes(path);
      bytes[0] = 0xFF;
      bytes[1] = 0xFF; // id 65535 is outside the vocabulary
      File.WriteAllBytes(path, bytes);
      Assert.Throws<InvalidDataException>(() => TokenFileReader.Open(path, Tokenizer));
   }

   [Fact]
   public void AMissingSideFileIsAnError()
   {
      var path = PathOf("h.tokens.bin");
      TokenFiles.Write(path, Tokenizer, Stories);
      File.Delete(TokenFiles.SidePath(path));
      Assert.Throws<FileNotFoundException>(() => TokenFileReader.Open(path, Tokenizer));
   }

   [Fact]
   public void EncodeCommandWritesTokensAndReportsCompression()
   {
      var slice = PathOf("slice.txt");
      File.WriteAllText(slice, string.Concat(Stories.Select(s => s + "<|endoftext|>\n")));
      var tokenizerPath = PathOf("tokenizer.json");
      TokenizerFile.Save(Tokenizer, tokenizerPath);
      var outPath = PathOf("cli.tokens.bin");

      var (code, output, error) = ScaffoldTests.Run("encode", "--tokenizer", tokenizerPath, "--input", slice, "--out", outPath);

      Assert.True(code == 0, error);
      Assert.Contains("stories: 3", output);
      Assert.Contains("characters per token", output);
      Assert.Contains(Tokenizer.Identity, output);

      var reader = TokenFileReader.Open(outPath, Tokenizer);
      Assert.Equal(3, reader.StoryCount);
   }

   [Fact]
   public void EncodeCommandRefusesBadInput()
   {
      var slice = PathOf("slice.txt");
      File.WriteAllText(slice, "story\n<|endoftext|>\n");
      var tokenizerPath = PathOf("tokenizer.json");
      TokenizerFile.Save(Tokenizer, tokenizerPath);

      Assert.NotEqual(0, ScaffoldTests.Run("encode", "--input", slice).Code);                                  // no --out
      Assert.NotEqual(0, ScaffoldTests.Run("encode", "--tokenizer", PathOf("none.json"), "--input", slice, "--out", PathOf("x.bin")).Code);
      Assert.NotEqual(0, ScaffoldTests.Run("encode", "--tokenizer", tokenizerPath, "--input", PathOf("none.txt"), "--out", PathOf("x.bin")).Code);

      File.WriteAllText(PathOf("empty.txt"), "");
      Assert.NotEqual(0, ScaffoldTests.Run("encode", "--tokenizer", tokenizerPath, "--input", PathOf("empty.txt"), "--out", PathOf("x.bin")).Code);

      // A tokenizer file whose merges were edited is refused by its identity.
      File.WriteAllText(PathOf("edited.json"), File.ReadAllText(tokenizerPath).Replace("\"endId\": 256", "\"endId\": 255", StringComparison.Ordinal));
      var (code, _, error) = ScaffoldTests.Run("encode", "--tokenizer", PathOf("edited.json"), "--input", slice, "--out", PathOf("x.bin"));
      Assert.NotEqual(0, code);
      Assert.Contains("end id", error);
   }

   [Fact]
   public void TrainTokenizerCommandWritesAFileThatLoadsAndIsRepeatable()
   {
      var slice = PathOf("slice.txt");
      File.WriteAllText(slice, string.Concat(Enumerable.Repeat(string.Concat(Stories.Select(s => s + "<|endoftext|>\n")), 10)));
      var one = PathOf("t1.json");
      var two = PathOf("t2.json");

      var (code, output, error) = ScaffoldTests.Run("train-tokenizer", "--input", slice, "--vocab", "320", "--out", one);
      Assert.True(code == 0, error);
      Assert.Contains("identity:", output);
      Assert.Equal(0, ScaffoldTests.Run("train-tokenizer", "--input", slice, "--vocab", "320", "--out", two).Code);

      Assert.Equal(File.ReadAllText(one), File.ReadAllText(two));
      Assert.Equal(320, TokenizerFile.Load(one).VocabSize);
   }

   [Theory]
   [InlineData("--vocab", "257")]
   [InlineData("--vocab", "65536")]
   [InlineData("--vocab", "abc")]
   [InlineData("--input", "no-such-slice.txt")]
   public void TrainTokenizerBadArgumentsReturnNonZero(string name, string value)
   {
      var (code, _, error) = ScaffoldTests.Run("train-tokenizer", name, value, "--out", PathOf("never.json"));
      Assert.NotEqual(0, code);
      Assert.False(string.IsNullOrWhiteSpace(error));
   }

   [Fact]
   public void TrainTokenizerRefusesAnEmptySlice()
   {
      var empty = PathOf("empty.txt");
      File.WriteAllText(empty, "");
      Assert.NotEqual(0, ScaffoldTests.Run("train-tokenizer", "--input", empty, "--out", PathOf("never.json")).Code);
      Assert.False(File.Exists(PathOf("never.json")));
   }

   private sealed class FakeTokenizer(int vocabSize) : IStoryTokenizer
   {
      public int VocabSize => vocabSize;

      public int EndId => 256;

      public string Identity => "fake";

      public int[] Encode(string text) => [];

      public string Decode(IReadOnlyList<int> ids) => "";

      public StoryDecoder CreateDecoder() => throw new NotSupportedException();

      public string TokenText(int id) => "";
   }
}
