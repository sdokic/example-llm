using Llm.Stories.Api.Contracts;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Tokenization;

namespace Llm.Stories.Api.Model;

/// <summary>The loaded tokenizer and weights, shared read-only by every request.</summary>
public sealed record LoadedModel(BpeTokenizer Tokenizer, StoriesWeights Weights, StoriesSpec Spec, long WeightsBytes, long TokenizerBytes);

/// <summary>Loads the stories tokenizer and weights once. It never throws: a missing, unreadable or mismatched
/// file becomes a problem with a code, and the model endpoints answer 503 with the same problems until the app
/// is restarted with working files.</summary>
public sealed class StoriesModelService
{
   public const string TrainerCommand = "dotnet run -c Release --project src/llm/stories/Llm.Stories.Trainer -- ";

   private static readonly string[] TokenizerFix =
   [
      TrainerCommand + "make-slices",
      TrainerCommand + "train-tokenizer",
   ];

   private static readonly string[] WeightsFix =
   [
      TrainerCommand + "encode --input data/tinystories/train-20mb.txt --out data/stories/train.tokens.bin",
      TrainerCommand + "encode --input data/tinystories/valid-2mb.txt --out data/stories/valid.tokens.bin",
      TrainerCommand + "train --steps 12000 --lr 0.002 --seed 42 --managed",
   ];

   private string[]? _display;

   public StoriesModelService(string tokenizerPath, string weightsPath, bool managedMultiply)
   {
      TokenizerPath = tokenizerPath;
      WeightsPath = weightsPath;
      MatMul = MatMulFactory.Create(allowNative: !managedMultiply);
      Gate = new SemaphoreSlim(RequestLimits.MaxConcurrentGenerations, RequestLimits.MaxConcurrentGenerations);

      var problems = new List<ProblemDto>();
      Loaded = Load(problems);
      Problems = problems;
   }

   public string TokenizerPath { get; }

   public string WeightsPath { get; }

   /// <summary>The loaded model, or null when <see cref="Problems"/> is not empty.</summary>
   public LoadedModel? Loaded { get; }

   public IReadOnlyList<ProblemDto> Problems { get; }

   public bool Available => Loaded is not null;

   public IMatMul MatMul { get; }

   /// <summary>Limits the number of generations running at once.</summary>
   public SemaphoreSlim Gate { get; }

   /// <summary>The commands that would produce what is missing.</summary>
   public IReadOnlyList<string> HowToFix
   {
      get
      {
         var fix = new List<string>();
         if (Problems.Any(p => p.Code.StartsWith("tokenizer", StringComparison.Ordinal) || p.Code == "identity-mismatch"))
            fix.AddRange(TokenizerFix);
         if (Problems.Any(p => p.Code.StartsWith("weights", StringComparison.Ordinal) || p.Code == "identity-mismatch"))
            fix.AddRange(WeightsFix);
         return fix;
      }
   }

   /// <summary>The displayable text of every token, built once.</summary>
   public string[] Display
   {
      get
      {
         var tokenizer = Loaded?.Tokenizer ?? throw new InvalidOperationException("The model is not loaded.");
         return _display ??= Enumerable.Range(0, tokenizer.VocabSize).Select(tokenizer.TokenText).ToArray();
      }
   }

   public StatusResponse Status() => new(
      Available,
      Problems,
      HowToFix,
      Loaded is null ? null : new StatusModelDto(Loaded.Tokenizer.Identity, Loaded.Spec.Total, Loaded.WeightsBytes, Loaded.TokenizerBytes));

   /// <summary>Uses the configured path if set, otherwise finds <c>data/stories/&lt;fileName&gt;</c> in a parent folder
   /// of the app, as <c>Llm.Api</c> does for its weights.</summary>
   public static string ResolvePath(string? configured, string contentRoot, string fileName)
   {
      if (!string.IsNullOrWhiteSpace(configured))
         return Path.GetFullPath(configured, contentRoot);

      for (var dir = new DirectoryInfo(contentRoot); dir is not null; dir = dir.Parent)
      {
         var candidate = Path.Combine(dir.FullName, "data", "stories", fileName);
         if (File.Exists(candidate))
            return candidate;
      }

      return Path.Combine(contentRoot, "data", "stories", fileName);
   }

   private LoadedModel? Load(List<ProblemDto> problems)
   {
      BpeTokenizer? tokenizer = null;
      if (!File.Exists(TokenizerPath))
      {
         problems.Add(new ProblemDto("tokenizer-missing", $"Tokenizer file not found at '{TokenizerPath}'."));
      }
      else
      {
         try
         {
            tokenizer = TokenizerFile.Load(TokenizerPath);
         }
         catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException)
         {
            problems.Add(new ProblemDto("tokenizer-invalid", $"Tokenizer file '{TokenizerPath}' cannot be used: {e.Message}"));
         }
      }

      if (!File.Exists(WeightsPath))
      {
         problems.Add(new ProblemDto("weights-missing", $"Weights file not found at '{WeightsPath}'."));
         return null;
      }

      if (tokenizer is null)
         return null; // without a tokenizer the identity of the weights cannot be checked

      try
      {
         var header = StoriesWeights.ReadHeader(WeightsPath);
         if (!string.Equals(header.TokenizerIdentity, tokenizer.Identity, StringComparison.Ordinal))
         {
            problems.Add(new ProblemDto("identity-mismatch",
               $"The weights were made for tokenizer {header.TokenizerIdentity}, but the tokenizer file is {tokenizer.Identity}."));
            return null;
         }

         if (header.Config.Vocab != tokenizer.VocabSize)
         {
            problems.Add(new ProblemDto("weights-invalid",
               $"The weights have a vocabulary of {header.Config.Vocab}, the tokenizer has {tokenizer.VocabSize}."));
            return null;
         }

         var weights = StoriesWeights.Load(WeightsPath, tokenizer.Identity);
         return new LoadedModel(tokenizer, weights, weights.Spec, new FileInfo(WeightsPath).Length, new FileInfo(TokenizerPath).Length);
      }
      catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException)
      {
         problems.Add(new ProblemDto("weights-invalid", $"Weights file '{WeightsPath}' cannot be used: {e.Message}"));
         return null;
      }
   }
}
