using Llm.Stories.Core.Training;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

/// <summary>Skips, with a stated reason, when the real token files and tokenizer are not in <c>data/stories/</c>.</summary>
public sealed class RealTokensFactAttribute : FactAttribute
{
   public RealTokensFactAttribute()
   {
      if (RealTokens.Directory() is null)
         Skip = "data/stories/tokenizer.json, train.tokens.bin and valid.tokens.bin not found; make them with train-tokenizer and encode (see data/stories/README.md).";
   }
}

internal static class RealTokens
{
   public static string? Directory()
   {
      for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
      {
         var stories = Path.Combine(dir.FullName, "data", "stories");
         if (File.Exists(Path.Combine(stories, "tokenizer.json")) && File.Exists(Path.Combine(stories, "train.tokens.bin")) && File.Exists(Path.Combine(stories, "valid.tokens.bin")))
            return stories;
      }

      return null;
   }
}

[Trait("Category", "RealData")]
public class RealTrainingSmokeTests : IDisposable
{
   private readonly string _dir = Path.Combine(Path.GetTempPath(), "llm-realsmoke-" + Guid.NewGuid().ToString("N"));

   public RealTrainingSmokeTests() => System.IO.Directory.CreateDirectory(_dir);

   public void Dispose() => System.IO.Directory.Delete(_dir, recursive: true);

   [RealTokensFact]
   public void TwentyStepsOnTheRealTokenFilesRunAndTheLossFalls()
   {
      var stories = RealTokens.Directory()!;
      var tokenizer = TokenizerFile.Load(Path.Combine(stories, "tokenizer.json"));
      var config = StoriesConfig.Default with { Vocab = tokenizer.VocabSize };
      var run = new TrainRun
      {
         Config = config,
         TokenizerIdentity = tokenizer.Identity,
         Train = TokenFileReader.Open(Path.Combine(stories, "train.tokens.bin"), tokenizer),
         Valid = TokenFileReader.Open(Path.Combine(stories, "valid.tokens.bin"), tokenizer),
         Options = new TrainOptions { Steps = 20, Batch = 4, LearningRate = 3e-3, WarmupSteps = 3, EvalEvery = 20, EvalWindows = 8, LogEvery = 20 },
         MatMul = MatMulFactory.Create(),
         CheckpointPath = Path.Combine(_dir, "smoke.ckpt"),
         WeightsPath = Path.Combine(_dir, "smoke.bin"),
      };

      var result = new StoriesTrainer().Run(run);

      Assert.Equal(TrainStatus.Completed, result.Status);
      Assert.True(double.IsFinite(result.FinalValidationLoss));
      Assert.True(result.FinalValidationLoss < result.InitialValidationLoss, "20 steps are enough to leave the uniform guess");
      Assert.True(File.Exists(run.WeightsPath));
   }
}
