using Llm.Stories.Core.Training;
using Llm.Stories.Core.Analysis;
using System.Globalization;
using Llm.Stories.Core.Linear;
using Llm.Stories.Core.Model;
using Llm.Stories.Core.Sampling;
using Llm.Stories.Core.Tokenization;
using Llm.Stories.Trainer.Data;
using Llm.Stories.Trainer.Training;

namespace Llm.Stories.Trainer;

/// <summary>The commands that train and use the stories model: <c>train</c>, <c>generate</c> and
/// <c>copy-check</c>. Every failure prints a message and returns a non-zero exit code; every invalid
/// argument is named, all together.</summary>
public static class TrainCommands
{
   private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

   public const string DefaultTrainTokens = "data/stories/train.tokens.bin";
   public const string DefaultValidTokens = "data/stories/valid.tokens.bin";
   public const string DefaultWeights = "data/stories/weights.bin";
   public const string DefaultCheckpoint = "data/stories/checkpoint.ckpt";
   public const string DefaultLog = "data/stories/train-log.csv";

   private static readonly string[] TrainValues =
   [
      "--tokenizer", "--train-tokens", "--valid-tokens", "--out", "--checkpoint", "--log-csv",
      "--blocks", "--d-model", "--heads", "--ff", "--context", "--vocab",
      "--seed", "--steps", "--batch", "--lr", "--warmup-steps", "--min-lr-fraction", "--beta1", "--beta2", "--epsilon", "--clip",
      "--log-every", "--eval-every", "--eval-windows", "--checkpoint-minutes", "--max-minutes", "--threads",
   ];

   private static readonly string[] TrainFlags = ["--resume", "--managed"];

   public static int Train(string[] args, TextWriter output, TextWriter error, CancellationToken cancellation)
   {
      if (!Parse(args, TrainValues, TrainFlags, error, out var o, out var flags))
         return 1;

      var problems = new List<string>();
      var d = StoriesConfig.Default;
      var options = new TrainOptions
      {
         Seed = Long(o, "--seed", 42, problems),
         Steps = Int(o, "--steps", new TrainOptions().Steps, problems),
         Batch = Int(o, "--batch", 16, problems),
         LearningRate = Double(o, "--lr", 3e-3, problems),
         WarmupSteps = o.ContainsKey("--warmup-steps") ? Int(o, "--warmup-steps", 0, problems) : null,
         MinLearningRateFraction = Double(o, "--min-lr-fraction", 0.1, problems),
         Beta1 = Double(o, "--beta1", 0.9, problems),
         Beta2 = Double(o, "--beta2", 0.999, problems),
         Epsilon = Double(o, "--epsilon", 1e-8, problems),
         ClipNorm = Double(o, "--clip", 1.0, problems),
         LogEvery = Int(o, "--log-every", 50, problems),
         EvalEvery = Int(o, "--eval-every", 250, problems),
         EvalWindows = Int(o, "--eval-windows", 64, problems),
         CheckpointMinutes = Double(o, "--checkpoint-minutes", 5, problems),
         MaxMinutes = o.ContainsKey("--max-minutes") ? Double(o, "--max-minutes", 0, problems) : null,
      };

      var blocks = Int(o, "--blocks", d.Blocks, problems);
      var dModel = Int(o, "--d-model", d.DModel, problems);
      var heads = Int(o, "--heads", d.Heads, problems);
      var ff = Int(o, "--ff", d.FeedForward, problems);
      var context = Int(o, "--context", d.Context, problems);
      var threads = Int(o, "--threads", Environment.ProcessorCount, problems);
      if (threads < 1)
         problems.Add($"--threads must be at least 1 (was {threads}).");

      problems.AddRange(options.Problems());
      problems.AddRange(new StoriesConfig(blocks, dModel, heads, ff, context, 1).Problems());

      var tokenizerPath = o.GetValueOrDefault("--tokenizer", DataCommands.DefaultTokenizerPath);
      var trainPath = o.GetValueOrDefault("--train-tokens", DefaultTrainTokens);
      var validPath = o.GetValueOrDefault("--valid-tokens", DefaultValidTokens);
      var weightsPath = o.GetValueOrDefault("--out", DefaultWeights);
      var checkpointPath = o.GetValueOrDefault("--checkpoint", DefaultCheckpoint);
      var logPath = o.GetValueOrDefault("--log-csv", DefaultLog);

      foreach (var (name, path) in new[] { ("--tokenizer", tokenizerPath), ("--train-tokens", trainPath), ("--valid-tokens", validPath) })
         if (!File.Exists(path))
            problems.Add($"{name}: file not found: {path}" + (name == "--tokenizer" ? " (run train-tokenizer first)" : " (run encode first)"));

      if (problems.Count > 0)
         return Fail(error, problems);

      BpeTokenizer tokenizer;
      TokenFileReader train, valid;
      try
      {
         tokenizer = TokenizerFile.Load(tokenizerPath);
         train = TokenFileReader.Open(trainPath, tokenizer);
         valid = TokenFileReader.Open(validPath, tokenizer);
      }
      catch (Exception e) when (e is InvalidDataException or IOException)
      {
         error.WriteLine($"train failed: {e.Message}");
         return 1;
      }

      var vocab = Int(o, "--vocab", tokenizer.VocabSize, problems);
      var config = new StoriesConfig(blocks, dModel, heads, ff, context, vocab);
      if (vocab != tokenizer.VocabSize)
         problems.Add($"--vocab ({vocab}) must equal the tokenizer's vocabulary ({tokenizer.VocabSize}).");
      if (problems.Count > 0)
         return Fail(error, problems);

      var run = new TrainRun
      {
         Config = config,
         TokenizerIdentity = tokenizer.Identity,
         Train = train,
         Valid = valid,
         Options = options,
         MatMul = MatMulFactory.Create(threads, allowNative: !flags.Contains("--managed")),
         Threads = threads,
         CheckpointPath = checkpointPath,
         WeightsPath = weightsPath,
         LogCsvPath = logPath,
         Resume = flags.Contains("--resume"),
         Log = output.WriteLine,
      };

      output.WriteLine(string.Create(Inv, $"model: {config.Blocks} blocks, d_model {config.DModel}, {config.Heads} heads, feed-forward {config.FeedForward}, context {config.Context}, vocabulary {config.Vocab}, {new StoriesSpec(config).Total:N0} parameters"));
      output.WriteLine(string.Create(Inv, $"tokenizer {tokenizer.Identity}"));
      output.WriteLine(string.Create(Inv, $"data: {train.Length:N0} training tokens, {valid.Length:N0} validation tokens; multiply: {run.MatMul.Name}, {threads} threads"));
      output.WriteLine(string.Create(Inv, $"run: seed {options.Seed}, {options.Steps} steps of {options.Batch} x {config.Context} tokens ({(long)options.Steps * options.Batch * config.Context:N0} tokens), peak lr {options.LearningRate}, warm-up {options.ResolvedWarmupSteps}, min lr {options.MinLearningRateFraction} x peak, clip {options.ClipNorm}, Adam {options.Beta1}/{options.Beta2}/{options.Epsilon}"));

      TrainResult result;
      try
      {
         result = new StoriesTrainer().Run(run, cancellation);
      }
      catch (Exception e) when (e is IOException or InvalidDataException or ArgumentException or UnauthorizedAccessException)
      {
         error.WriteLine($"train failed: {e.Message}");
         return 1;
      }

      output.WriteLine(string.Create(Inv, $"elapsed {TimeSpan.FromSeconds(result.ElapsedSeconds):hh\\:mm\\:ss}, {result.TokensPerSecond:N0} tokens/s this session, peak working set {result.PeakWorkingSetBytes / 1024.0 / 1024.0:N0} MiB"));
      switch (result.Status)
      {
         case TrainStatus.Completed:
            return 0;
         case TrainStatus.Diverged:
            error.WriteLine($"train failed: {result.Message}");
            return 1;
         default:
            output.WriteLine($"stopped at step {result.Step} ({result.Message}); run the same command with --resume to continue");
            return result.Status == TrainStatus.Cancelled ? 130 : 0;
      }
   }

   public static int Generate(string[] args, TextWriter output, TextWriter error, CancellationToken cancellation)
   {
      if (!Parse(args, ["--weights", "--tokenizer", "--prompt", "--seed", "--temperature", "--top-k", "--max-tokens", "--threads"], ["--managed"], error, out var o, out var flags))
         return 1;

      var problems = new List<string>();
      var options = new GenerationOptions(
         (float)Double(o, "--temperature", 0.8, problems),
         Int(o, "--top-k", 40, problems),
         Long(o, "--seed", 42, problems),
         Int(o, "--max-tokens", 200, problems));
      var threads = Int(o, "--threads", Environment.ProcessorCount, problems);
      if (threads < 1)
         problems.Add($"--threads must be at least 1 (was {threads}).");
      if (!o.TryGetValue("--prompt", out var prompt))
         problems.Add("--prompt is required, for example --prompt \"Once upon a time, a little dog\".");
      problems.AddRange(options.Problems());

      var weightsPath = o.GetValueOrDefault("--weights", DefaultWeights);
      var tokenizerPath = o.GetValueOrDefault("--tokenizer", DataCommands.DefaultTokenizerPath);
      if (!File.Exists(weightsPath))
         problems.Add($"--weights: file not found: {weightsPath} (run train first)");
      if (!File.Exists(tokenizerPath))
         problems.Add($"--tokenizer: file not found: {tokenizerPath}");
      if (problems.Count > 0)
         return Fail(error, problems);

      try
      {
         var tokenizer = TokenizerFile.Load(tokenizerPath);
         var weights = StoriesWeights.Load(weightsPath, tokenizer.Identity);
         var matMul = MatMulFactory.Create(threads, allowNative: !flags.Contains("--managed"));
         var sampler = new StoriesSampler(new StoriesTransformer(matMul, threads), tokenizer);

         var result = sampler.Generate(weights, prompt!, options, cancellation);
         output.WriteLine(prompt + result.Text);
         output.WriteLine(string.Create(Inv, $"[{result.Ids.Count} tokens; stopped by {(result.Finish == FinishReason.EndOfStory ? "the end-of-story token" : "the token limit")}; seed {options.Seed}, temperature {options.Temperature}, top-k {options.TopK}]"));
         return 0;
      }
      catch (OperationCanceledException)
      {
         error.WriteLine("generate cancelled.");
         return 130;
      }
      catch (Exception e) when (e is IOException or InvalidDataException or ArgumentException)
      {
         error.WriteLine($"generate failed: {e.Message}");
         return 1;
      }
   }

   public static int CopyCheckCommand(string[] args, TextWriter output, TextWriter error)
   {
      if (!Parse(args, ["--text", "--text-file", "--slice", "--window"], [], error, out var o, out _))
         return 1;

      var problems = new List<string>();
      var window = Int(o, "--window", CopyCheck.DefaultWindowChars, problems);
      if (window < 1)
         problems.Add($"--window must be at least 1 (was {window}).");
      if (!o.ContainsKey("--text") && !o.ContainsKey("--text-file"))
         problems.Add("give --text <string> or --text-file <file>.");
      if (o.ContainsKey("--text") && o.ContainsKey("--text-file"))
         problems.Add("give only one of --text and --text-file.");

      var slicePath = o.GetValueOrDefault("--slice", Path.Combine(DataCommands.DefaultSliceDir, SliceMaker.TrainFileName(SliceMaker.DefaultTrainBytes)));
      if (!File.Exists(slicePath))
         problems.Add($"--slice: file not found: {slicePath}");
      if (o.TryGetValue("--text-file", out var textFile) && !File.Exists(textFile))
         problems.Add($"--text-file: file not found: {textFile}");
      if (problems.Count > 0)
         return Fail(error, problems);

      var text = o.TryGetValue("--text", out var given) ? given : File.ReadAllText(textFile!);
      var result = CopyCheck.Run(text, File.ReadAllText(slicePath), window);
      output.WriteLine(string.Create(Inv, $"text: {text.Length} characters, {result.Windows} windows of {window} characters"));
      output.WriteLine(string.Create(Inv, $"windows found in the slice: {result.MatchingWindows} of {result.Windows}"));
      output.WriteLine(string.Create(Inv, $"longest copied passage: {result.LongestPassage} characters"));
      if (result.LongestPassage > 0)
         output.WriteLine($"  \"{result.LongestPassageText.ReplaceLineEndings(" ")}\"");
      return 0;
   }

   private static int Fail(TextWriter error, IEnumerable<string> problems)
   {
      foreach (var problem in problems)
         error.WriteLine(problem);
      return 1;
   }

   private static int Int(Dictionary<string, string> o, string name, int fallback, List<string> problems)
   {
      if (!o.TryGetValue(name, out var text))
         return fallback;
      if (int.TryParse(text, NumberStyles.AllowLeadingSign, Inv, out var value))
         return value;
      problems.Add($"{name} must be a whole number (was '{text}').");
      return fallback;
   }

   private static long Long(Dictionary<string, string> o, string name, long fallback, List<string> problems)
   {
      if (!o.TryGetValue(name, out var text))
         return fallback;
      if (long.TryParse(text, NumberStyles.AllowLeadingSign, Inv, out var value))
         return value;
      problems.Add($"{name} must be a whole number (was '{text}').");
      return fallback;
   }

   private static double Double(Dictionary<string, string> o, string name, double fallback, List<string> problems)
   {
      if (!o.TryGetValue(name, out var text))
         return fallback;
      if (double.TryParse(text, NumberStyles.Float, Inv, out var value) && double.IsFinite(value))
         return value;
      problems.Add($"{name} must be a number (was '{text}').");
      return fallback;
   }

   /// <summary>Reads <c>--name value</c> pairs and bare <c>--flag</c>s. Unknown names, a missing value or a
   /// repeated name fail.</summary>
   private static bool Parse(string[] args, string[] values, string[] flagNames, TextWriter error, out Dictionary<string, string> options, out HashSet<string> flags)
   {
      options = [];
      flags = [];
      for (var i = 1; i < args.Length; i++)
      {
         var name = args[i];
         if (flagNames.Contains(name))
         {
            flags.Add(name);
            continue;
         }

         if (!values.Contains(name))
         {
            error.WriteLine($"Unknown option '{name}' for {args[0]}. Allowed: {string.Join(", ", values.Concat(flagNames))}.");
            return false;
         }

         if (i + 1 >= args.Length)
         {
            error.WriteLine($"{name} needs a value.");
            return false;
         }

         if (!options.TryAdd(name, args[++i]))
         {
            error.WriteLine($"{name} was given twice.");
            return false;
         }
      }

      return true;
   }
}
