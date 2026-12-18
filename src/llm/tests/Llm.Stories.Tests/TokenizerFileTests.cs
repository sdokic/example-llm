using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

public class TokenizerFileTests : IDisposable
{
   private readonly string _directory = Path.Combine(Path.GetTempPath(), "llm-stories-" + Guid.NewGuid().ToString("N"));

   private static readonly BpeTokenizer Tokenizer =
      BpeTrainer.Train(Enumerable.Repeat("The little dog ran home. The little cat sat. \"Yes,\" said the dog.\n", 30), 350);

   public TokenizerFileTests() => Directory.CreateDirectory(_directory);

   public void Dispose() => Directory.Delete(_directory, recursive: true);

   [Fact]
   public void SaveThenLoadIsIdentical()
   {
      var path = Path.Combine(_directory, "tokenizer.json");
      TokenizerFile.Save(Tokenizer, path);
      var loaded = TokenizerFile.Load(path);

      Assert.Equal(Tokenizer.Merges, loaded.Merges);
      Assert.Equal(Tokenizer.Identity, loaded.Identity);
      Assert.Equal(Tokenizer.VocabSize, loaded.VocabSize);
      Assert.Equal(Tokenizer.Encode("The little dog ran."), loaded.Encode("The little dog ran."));
   }

   [Fact]
   public void ChangedMergeIsRefused()
   {
      var json = TokenizerFile.ToJson(Tokenizer);
      var first = Tokenizer.Merges[0];
      var edited = json.Replace($"[{first.Left}, {first.Right}]", $"[{first.Left}, {(first.Right + 1) % 256}]", StringComparison.Ordinal);
      Assert.NotEqual(json, edited);

      var error = Assert.Throws<InvalidDataException>(() => TokenizerFile.FromJson(edited));
      Assert.Contains("identity", error.Message);
   }

   [Fact]
   public void IdentityDoesNotDependOnJsonFormatting()
   {
      var json = TokenizerFile.ToJson(Tokenizer);
      var compact = json.Replace("\n", "", StringComparison.Ordinal).Replace("  ", "", StringComparison.Ordinal);
      Assert.NotEqual(json, compact);

      var loaded = TokenizerFile.FromJson(compact);
      Assert.Equal(Tokenizer.Identity, loaded.Identity);
   }

   [Fact]
   public void IdentityIsLowercaseHexSha256()
   {
      Assert.Matches("^[0-9a-f]{64}$", Tokenizer.Identity);
      Assert.Equal(BpeTokenizer.ComputeIdentity(256, Tokenizer.Merges), Tokenizer.Identity);
      Assert.NotEqual(Tokenizer.Identity, new BpeTokenizer([]).Identity);
   }

   [Theory]
   [InlineData("not json")]
   [InlineData("{}")]
   [InlineData("{\"format\": 2, \"vocabSize\": 257, \"endId\": 256, \"identity\": \"x\", \"merges\": []}")]
   [InlineData("{\"format\": 1, \"vocabSize\": 300, \"endId\": 256, \"identity\": \"x\", \"merges\": []}")]
   [InlineData("{\"format\": 1, \"vocabSize\": 257, \"endId\": 255, \"identity\": \"x\", \"merges\": []}")]
   [InlineData("{\"format\": 1, \"vocabSize\": 258, \"endId\": 256, \"identity\": \"x\", \"merges\": [[1]]}")]
   [InlineData("{\"format\": 1, \"vocabSize\": 258, \"endId\": 256, \"identity\": \"x\", \"merges\": [[1, 999]]}")]
   public void MalformedFilesAreRefusedWithAClearError(string json)
   {
      Assert.Throws<InvalidDataException>(() => TokenizerFile.FromJson(json));
   }

   [Fact]
   public void ATokenizerWithNoMergesRoundTrips()
   {
      var plain = new BpeTokenizer([]);
      var loaded = TokenizerFile.FromJson(TokenizerFile.ToJson(plain));
      Assert.Equal(plain.Identity, loaded.Identity);
      Assert.Equal(257, loaded.VocabSize);
   }
}
