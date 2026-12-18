using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;
using Llm.Stories.Core.Tokenization;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.Logging;

namespace Llm.Stories.Api.Tests;

/// <summary>What the factory puts in its temporary folder.</summary>
public enum Fixture
{
   /// <summary>A tokenizer and weights made for it. The end token is made impossible, so only the token limit ends a story.</summary>
   Valid,

   /// <summary>Like <see cref="Valid"/> but the end token is overwhelmingly likely, so every story ends at once.</summary>
   EndHeavy,

   NoFiles,
   OnlyTokenizer,
   WeightsOfAnotherTokenizer,
   BrokenTokenizer,
   TruncatedWeights,
}

/// <summary>Hosts the stories API in memory on a tiny fixture model written to a temporary folder, so the tests
/// never depend on the trained 1.3M-parameter weights.</summary>
public sealed class StoriesApiFactory : WebApplicationFactory<Program>
{
   public static readonly StoriesConfig TinyConfig = new(Blocks: 1, DModel: 16, Heads: 2, FeedForward: 32, Context: 16, Vocab: 0);

   private readonly string _directory = Path.Combine(Path.GetTempPath(), "llm-stories-api-" + Guid.NewGuid().ToString("N"));

   public StoriesApiFactory()
      : this(Fixture.Valid)
   {
   }

   internal StoriesApiFactory(Fixture fixture)
   {
      Directory.CreateDirectory(_directory);
      TokenizerPath = Path.Combine(_directory, "tokenizer.json");
      WeightsPath = Path.Combine(_directory, "weights.bin");

      Tokenizer = BpeTrainer.Train(Enumerable.Repeat("Once upon a time, a little dog named Max ran to the park. The dog was happy.\n", 40), 320);
      if (fixture is not Fixture.NoFiles)
         TokenizerFile.Save(Tokenizer, TokenizerPath);

      if (fixture is Fixture.BrokenTokenizer)
         File.WriteAllText(TokenizerPath, "{ not a tokenizer");

      var config = TinyConfig with { Vocab = Tokenizer.VocabSize };
      Weights = MakeWeights(config, endHeavy: fixture is Fixture.EndHeavy);

      switch (fixture)
      {
         case Fixture.Valid or Fixture.EndHeavy or Fixture.BrokenTokenizer:
            Weights.Save(WeightsPath, Tokenizer.Identity);
            break;
         case Fixture.WeightsOfAnotherTokenizer:
            Weights.Save(WeightsPath, "0000000000000000000000000000000000000000000000000000000000000000");
            break;
         case Fixture.TruncatedWeights:
            Weights.Save(WeightsPath, Tokenizer.Identity);
            File.WriteAllBytes(WeightsPath, File.ReadAllBytes(WeightsPath)[..^100]);
            break;
      }
   }

   public string TokenizerPath { get; }

   /// <summary>Paths of the training run files and the slice. The files do not exist until a test writes them.</summary>
   public string TrainLogPath => Path.Combine(_directory, "train-log.csv");

   public string CheckpointPath => Path.Combine(_directory, "checkpoint.ckpt");

   public string TrainTokensInfoPath => Path.Combine(_directory, "train.tokens.json");

   public string ValidTokensInfoPath => Path.Combine(_directory, "valid.tokens.json");

   public string SlicePath => Path.Combine(_directory, "train-slice.txt");

   public string WeightsPath { get; }

   public BpeTokenizer Tokenizer { get; }

   /// <summary>The same weights the API loads, for comparing API output with a direct run.</summary>
   public StoriesWeights Weights { get; }

   public Llm.Stories.Api.Model.StoriesModelService Service =>
      (Llm.Stories.Api.Model.StoriesModelService)Services.GetService(typeof(Llm.Stories.Api.Model.StoriesModelService))!;

   private static StoriesWeights MakeWeights(StoriesConfig config, bool endHeavy)
   {
      var weights = new StoriesWeights(config);
      var random = new DeterministicRandom(5);
      foreach (var tensor in weights.Spec.Tensors)
      {
         var values = weights.Get(tensor);
         var gain = tensor.Name.EndsWith(".gain", StringComparison.Ordinal);
         for (var i = 0; i < values.Length; i++)
            values[i] = (float)(gain ? 1 + (0.1 * random.NextGaussian()) : 0.5 * random.NextGaussian());
      }

      // Final LayerNorm bias of 1 and a very large or very small end embedding: the end token is then
      // always or never the most likely, whatever the text is.
      weights.Get(StoriesNames.LnFBias).Fill(1f);
      weights.Get(StoriesNames.TokEmb).Slice(BpeTokenizer.EndTokenId * config.DModel, config.DModel).Fill(endHeavy ? 50f : -50f);
      return weights;
   }

   protected override void ConfigureWebHost(IWebHostBuilder builder)
   {
      builder.ConfigureLogging(logging =>
      {
         logging.ClearProviders();
         logging.AddConsole();
      });
      builder.ConfigureAppConfiguration((_, c) =>
         c.AddInMemoryCollection(new Dictionary<string, string?>
         {
            ["Stories:TokenizerPath"] = TokenizerPath,
            ["Stories:WeightsPath"] = WeightsPath,
            ["Stories:ManagedMultiply"] = "true",
            ["Stories:TrainLogPath"] = TrainLogPath,
            ["Stories:CheckpointPath"] = CheckpointPath,
            ["Stories:TrainTokensInfoPath"] = TrainTokensInfoPath,
            ["Stories:ValidTokensInfoPath"] = ValidTokensInfoPath,
            ["Stories:SlicePath"] = SlicePath,
         }));
   }

   protected override void Dispose(bool disposing)
   {
      base.Dispose(disposing);
      if (disposing && Directory.Exists(_directory))
         Directory.Delete(_directory, recursive: true);
   }
}
