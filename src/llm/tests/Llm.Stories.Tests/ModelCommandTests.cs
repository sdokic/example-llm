using System.Globalization;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Tests;

public class ModelCommandTests : IDisposable
{
   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-modelcmd-" + Guid.NewGuid().ToString("N"));

   public ModelCommandTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   [Fact]
   public void ParamsPrintsEveryTensorAndTheComputedTotal()
   {
      var (code, output, error) = ScaffoldTests.Run("params", "--blocks", "2", "--d-model", "8", "--heads", "2", "--ff", "16", "--context", "6", "--vocab", "20");

      Assert.True(code == 0, error);
      var spec = new StoriesSpec(StoriesTestSupport.TinyConfig);
      foreach (var tensor in spec.Tensors)
         Assert.Contains(tensor.Name, output);
      Assert.Contains("total", output);
      Assert.Contains(spec.Total.ToString("N0", CultureInfo.InvariantCulture), output);
   }

   [Fact]
   public void ParamsChangesWithTheConfig()
   {
      var one = ScaffoldTests.Run("params", "--blocks", "1").Output;
      var four = ScaffoldTests.Run("params").Output;
      Assert.NotEqual(one, four);
      Assert.DoesNotContain("block1.", one);
      Assert.Contains("block3.", four);
   }

   [Fact]
   public void ParamsCanPrintMemory()
   {
      var (code, output, _) = ScaffoldTests.Run("params", "--batch", "16");
      Assert.Equal(0, code);
      Assert.Contains("activations kept for the backward pass", output);
      Assert.Contains("Adam state", output);
   }

   [Theory]
   [InlineData("--d-model", "130")]       // not divisible by 8 heads
   [InlineData("--blocks", "0")]
   [InlineData("--vocab", "abc")]
   [InlineData("--bogus", "1")]
   public void ParamsBadConfigReturnsNonZeroNamingTheProblem(string name, string value)
   {
      var (code, _, error) = ScaffoldTests.Run("params", name, value);
      Assert.NotEqual(0, code);
      Assert.False(string.IsNullOrWhiteSpace(error));
   }

   [Fact]
   public void ParamsRejectsPositionsAboveTheContext()
   {
      Assert.NotEqual(0, ScaffoldTests.Run("params", "--batch", "2", "--positions", "999").Code);
   }

   [Fact]
   public void InitWeightsWritesAFileThatLoadsAndIsDeterministic()
   {
      var a = Path.Combine(_dir, "a.bin");
      var b = Path.Combine(_dir, "b.bin");
      string[] config = ["--blocks", "1", "--d-model", "16", "--heads", "2", "--ff", "32", "--context", "8", "--vocab", "30"];

      var (code, output, error) = ScaffoldTests.Run(["init-weights", .. config, "--seed", "7", "--out", a, "--tokenizer-identity", "abc"]);
      Assert.True(code == 0, error);
      Assert.Contains("untrained", output);
      Assert.Equal(0, ScaffoldTests.Run(["init-weights", .. config, "--seed", "7", "--out", b, "--tokenizer-identity", "abc"]).Code);

      Assert.Equal(File.ReadAllBytes(a), File.ReadAllBytes(b));
      var loaded = StoriesWeights.Load(a, "abc");
      Assert.Equal(new StoriesConfig(1, 16, 2, 32, 8, 30), loaded.Config);
      Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(a, "other"));
   }

   [Fact]
   public void InitWeightsCanTakeTheIdentityFromATokenizerFile()
   {
      var tokenizer = BpeTrainer.Train(["abc abc abc abc"], 300);
      var tokenizerPath = Path.Combine(_dir, "tok.json");
      TokenizerFile.Save(tokenizer, tokenizerPath);
      var outPath = Path.Combine(_dir, "w.bin");

      var (code, _, error) = ScaffoldTests.Run("init-weights", "--blocks", "1", "--d-model", "8", "--heads", "2", "--ff", "16", "--context", "4",
         "--tokenizer", tokenizerPath, "--out", outPath);

      Assert.True(code == 0, error);
      var header = StoriesWeights.ReadHeader(outPath);
      Assert.Equal(tokenizer.Identity, header.TokenizerIdentity);
      Assert.Equal(tokenizer.VocabSize, header.Config.Vocab);   // the vocabulary comes from the tokenizer
   }

   [Fact]
   public void InitWeightsRefusesAMissingTokenizerAndAMismatchedVocabulary()
   {
      var outPath = Path.Combine(_dir, "w.bin");
      Assert.NotEqual(0, ScaffoldTests.Run("init-weights", "--tokenizer", Path.Combine(_dir, "none.json"), "--out", outPath).Code);
      Assert.False(File.Exists(outPath));

      var tokenizerPath = Path.Combine(_dir, "tok.json");
      TokenizerFile.Save(BpeTrainer.Train(["abc abc abc abc"], 300), tokenizerPath);
      var (code, _, error) = ScaffoldTests.Run("init-weights", "--tokenizer", tokenizerPath, "--vocab", "999", "--blocks", "1", "--d-model", "8", "--heads", "2",
         "--ff", "16", "--context", "4", "--out", outPath);
      Assert.NotEqual(0, code);
      Assert.Contains("ids", error);
   }
}
