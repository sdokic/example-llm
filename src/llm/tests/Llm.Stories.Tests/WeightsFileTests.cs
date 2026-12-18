using System.Runtime.InteropServices;
using System.Text;
using Llm.Stories.Core.Model;

namespace Llm.Stories.Tests;

public class WeightsFileTests : IDisposable
{
   private const string Identity = "97a43231f06fd6c41de92d33a6f386713cc21504733282332dc4e878c0a29530";

   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-weights-" + Guid.NewGuid().ToString("N"));

   public WeightsFileTests() => Directory.CreateDirectory(_dir);

   public void Dispose() => Directory.Delete(_dir, recursive: true);

   private string PathOf(string name) => Path.Combine(_dir, name);

   private string SaveTiny(string name = "w.bin", long seed = 5)
   {
      var path = PathOf(name);
      StoriesWeights.CreateRandom(StoriesTestSupport.TinyConfig, seed).Save(path, Identity);
      return path;
   }

   [Fact]
   public void SaveThenLoadIsBitIdentical()
   {
      // Random weights with every kind of value, including negative zero and tiny values.
      var weights = StoriesTestSupport.RandomWeights(StoriesTestSupport.TinyConfig, 3);
      weights.Data[0] = -0f;
      weights.Data[1] = float.Epsilon;
      weights.Data[2] = float.MaxValue;
      var path = PathOf("a.bin");
      weights.Save(path, Identity);

      var loaded = StoriesWeights.Load(path, Identity);

      Assert.Equal(weights.Config, loaded.Config);
      Assert.True(MemoryMarshal.AsBytes(weights.Data.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(loaded.Data.AsSpan())));
   }

   [Fact]
   public void TheFileHasTheDocumentedLayout()
   {
      var path = SaveTiny();
      var bytes = File.ReadAllBytes(path);
      var total = new StoriesSpec(StoriesTestSupport.TinyConfig).Total;

      Assert.Equal("STRY", Encoding.ASCII.GetString(bytes, 0, 4));
      Assert.Equal(1, BitConverter.ToInt32(bytes, 4));
      var headerLength = BitConverter.ToInt32(bytes, 8);
      Assert.Equal(12 + headerLength + (4 * total), bytes.Length);

      var header = Encoding.UTF8.GetString(bytes, 12, headerLength);
      Assert.Contains("\"tokenizerIdentity\":\"" + Identity + "\"", header);
      Assert.Contains("\"name\":\"block1.ffn.w2\",\"shape\":[16,8]", header);
      Assert.Contains("\"blocks\":2", header);
   }

   [Fact]
   public void ReadHeaderReturnsConfigAndIdentityWithoutLoadingTheValues()
   {
      var header = StoriesWeights.ReadHeader(SaveTiny());
      Assert.Equal(StoriesTestSupport.TinyConfig, header.Config);
      Assert.Equal(Identity, header.TokenizerIdentity);
   }

   [Fact]
   public void TheSameSeedGivesIdenticalWeightsAndAnotherSeedDoesNot()
   {
      var a = StoriesWeights.CreateRandom(StoriesTestSupport.TinyConfig, 7);
      var b = StoriesWeights.CreateRandom(StoriesTestSupport.TinyConfig, 7);
      var c = StoriesWeights.CreateRandom(StoriesTestSupport.TinyConfig, 8);

      Assert.Equal(a.Data, b.Data);
      Assert.NotEqual(a.Data, c.Data);
   }

   [Fact]
   public void RandomInitializationFollowsTheRecipe()
   {
      var config = new StoriesConfig(Blocks: 4, DModel: 32, Heads: 4, FeedForward: 64, Context: 16, Vocab: 200);
      var weights = StoriesWeights.CreateRandom(config, 42);

      foreach (var tensor in weights.Spec.Tensors)
      {
         var isGain = tensor.Name.EndsWith(".gain", StringComparison.Ordinal);
         var isBias = tensor.Name.EndsWith(".bias", StringComparison.Ordinal) || tensor.Name.EndsWith(".b1", StringComparison.Ordinal) || tensor.Name.EndsWith(".b2", StringComparison.Ordinal);
         if (isGain)
            Assert.All(weights.Get(tensor).ToArray(), v => Assert.Equal(1f, v));
         else if (isBias)
            Assert.All(weights.Get(tensor).ToArray(), v => Assert.Equal(0f, v));
      }

      static double Std(ReadOnlySpan<float> values)
      {
         var mean = 0.0;
         foreach (var v in values)
            mean += v;
         mean /= values.Length;
         var variance = 0.0;
         foreach (var v in values)
            variance += (v - mean) * (v - mean);
         return Math.Sqrt(variance / values.Length);
      }

      Assert.InRange(Std(weights.Get("tok_emb")), 0.018, 0.022);
      Assert.InRange(Std(weights.Get("block1.attn.wq")), 0.017, 0.023);
      // The two projections that write into the residual stream are scaled by 1 / sqrt(2 x blocks).
      var scaled = 0.02 / Math.Sqrt(2 * 4);
      Assert.InRange(Std(weights.Get("block2.attn.wo")), scaled * 0.85, scaled * 1.15);
      Assert.InRange(Std(weights.Get("block3.ffn.w2")), scaled * 0.9, scaled * 1.1);
   }

   [Fact]
   public void ALoadedFileOfAnotherTokenizerIsRefused()
   {
      var path = SaveTiny();
      var error = Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, "ffff"));
      Assert.Contains(Identity, error.Message);
      Assert.Contains("ffff", error.Message);
      Assert.Contains("tokenizer", error.Message);
   }

   [Fact]
   public void AWrongMagicIsRefused()
   {
      var path = SaveTiny();
      var bytes = File.ReadAllBytes(path);
      bytes[0] = (byte)'X';
      File.WriteAllBytes(path, bytes);
      Assert.Contains("magic", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);
   }

   [Fact]
   public void AnotherFormatVersionIsRefused()
   {
      var path = SaveTiny();
      var bytes = File.ReadAllBytes(path);
      bytes[4] = 2;
      File.WriteAllBytes(path, bytes);
      Assert.Contains("version", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);
   }

   [Fact]
   public void ATruncatedFileIsRefused()
   {
      var path = SaveTiny();
      var bytes = File.ReadAllBytes(path);
      File.WriteAllBytes(path, bytes[..^8]);
      Assert.Contains("truncated", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);

      File.WriteAllBytes(path, bytes[..7]);
      Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity));
   }

   [Fact]
   public void ExtraTrailingBytesAreRefused()
   {
      var path = SaveTiny();
      File.WriteAllBytes(path, [.. File.ReadAllBytes(path), 0, 0, 0, 0]);
      Assert.Contains("extra", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);
   }

   [Fact]
   public void AConfigThatDoesNotMatchTheTensorsIsRefused()
   {
      // Change d_model in the header: the tensor shapes listed no longer fit the config.
      var path = SaveTiny();
      RewriteHeader(path, h => h.Replace("\"dModel\":8", "\"dModel\":16", StringComparison.Ordinal));
      var error = Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity));
      Assert.Contains("shape", error.Message);
   }

   [Fact]
   public void AnInvalidConfigInTheHeaderIsRefused()
   {
      var path = SaveTiny();
      RewriteHeader(path, h => h.Replace("\"heads\":2", "\"heads\":3", StringComparison.Ordinal));
      var error = Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity));
      Assert.Contains("Heads", error.Message);
   }

   [Fact]
   public void ARenamedOrMissingTensorIsRefused()
   {
      var path = SaveTiny();
      RewriteHeader(path, h => h.Replace("block0.attn.wq", "block0.attn.wx", StringComparison.Ordinal));
      Assert.Contains("block0.attn.wq", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);
   }

   [Fact]
   public void AHeaderThatIsNotJsonIsRefused()
   {
      var path = SaveTiny();
      RewriteHeader(path, _ => "this is not json");
      Assert.Contains("JSON", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);
   }

   [Fact]
   public void AnAbsurdHeaderLengthIsRefused()
   {
      var path = SaveTiny();
      var bytes = File.ReadAllBytes(path);
      BitConverter.GetBytes(int.MaxValue).CopyTo(bytes, 8);
      File.WriteAllBytes(path, bytes);
      Assert.Contains("header length", Assert.Throws<InvalidDataException>(() => StoriesWeights.Load(path, Identity)).Message);
   }

   [Fact]
   public void ACopyIsIndependent()
   {
      var original = StoriesWeights.CreateRandom(StoriesTestSupport.TinyConfig, 1);
      var copy = original.Clone();
      copy.Data[0] += 1;
      Assert.NotEqual(original.Data[0], copy.Data[0]);
   }

   private static void RewriteHeader(string path, Func<string, string> change)
   {
      var bytes = File.ReadAllBytes(path);
      var length = BitConverter.ToInt32(bytes, 8);
      var header = change(Encoding.UTF8.GetString(bytes, 12, length));
      var headerBytes = Encoding.UTF8.GetBytes(header);

      using var stream = new MemoryStream();
      stream.Write(bytes, 0, 8);
      stream.Write(BitConverter.GetBytes(headerBytes.Length));
      stream.Write(headerBytes);
      stream.Write(bytes, 12 + length, bytes.Length - 12 - length);
      File.WriteAllBytes(path, stream.ToArray());
   }
}
