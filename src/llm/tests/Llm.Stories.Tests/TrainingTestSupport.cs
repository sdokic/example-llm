using Llm.Stories.Core.Training;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Tests;

/// <summary>A tiny model and a small synthetic token set with a learnable pattern (a repeated sentence),
/// made once per test class in a temporary folder.</summary>
internal sealed class TrainingFixture : IDisposable
{
   public static readonly StoriesConfig Config = new(Blocks: 1, DModel: 16, Heads: 2, FeedForward: 32, Context: 8, Vocab: 257);

   private const string Sentence = "the cat sat on the mat. ";

   public TrainingFixture()
   {
      Directory = Path.Combine(Path.GetTempPath(), "llm-train-" + Guid.NewGuid().ToString("N"));
      System.IO.Directory.CreateDirectory(Directory);

      // No merges: ids are bytes, so the vocabulary is 257 and any text is covered.
      Tokenizer = new BpeTokenizer([]);
      TrainPath = Path.Combine(Directory, "train.tokens.bin");
      ValidPath = Path.Combine(Directory, "valid.tokens.bin");
      TokenFiles.Write(TrainPath, Tokenizer, Stories(60, rotationSeed: 1));
      TokenFiles.Write(ValidPath, Tokenizer, Stories(12, rotationSeed: 2));
      Train = TokenFileReader.Open(TrainPath, Tokenizer);
      Valid = TokenFileReader.Open(ValidPath, Tokenizer);
   }

   public string Directory { get; }

   public BpeTokenizer Tokenizer { get; }

   public string TrainPath { get; }

   public string ValidPath { get; }

   public TokenFileReader Train { get; }

   public TokenFileReader Valid { get; }

   public string Path_(string name) => Path.Combine(Directory, name);

   public void Dispose() => System.IO.Directory.Delete(Directory, recursive: true);

   /// <summary>Stories that are the same sentence repeated from different starting points, so the next
   /// character depends only on the previous ones and the model can learn it.</summary>
   private static IEnumerable<string> Stories(int count, int rotationSeed)
   {
      var random = new Random(rotationSeed);
      for (var i = 0; i < count; i++)
      {
         var rotation = random.Next(Sentence.Length);
         var text = string.Concat(Enumerable.Repeat(Sentence, 6));
         yield return text[rotation..(rotation + 100)];
      }
   }

   public TrainOptions Options(int steps = 40) => new()
   {
      Seed = 11,
      Steps = steps,
      Batch = 4,
      LearningRate = 1e-2,
      WarmupSteps = 3,
      LogEvery = 5,
      EvalEvery = 10,
      EvalWindows = 8,
      CheckpointMinutes = 1000,
   };

   public TrainRun Run(string name, TrainOptions options, bool resume = false, int threads = 1, Action<string>? log = null,
      Action<StepInfo>? onStep = null, Func<int, double, double>? lossFilter = null, bool csv = false) => new()
   {
      Config = Config,
      TokenizerIdentity = Tokenizer.Identity,
      Train = Train,
      Valid = Valid,
      Options = options,
      MatMul = new ManagedMatMul(threads),
      Threads = threads,
      CheckpointPath = Path_(name + ".ckpt"),
      WeightsPath = Path_(name + ".bin"),
      LogCsvPath = csv ? Path_(name + ".csv") : null,
      Resume = resume,
      Log = log,
      OnStep = onStep,
      LossFilter = lossFilter,
   };
}
